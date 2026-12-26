import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import joblib
import numpy as np
import onnxruntime  # noqa: F401
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.download_and_prepare import prepare_data
from src.data.features import build_application_features, combine_text_fields
from src.data.preprocess import chronological_split, load_and_clean_loans
from src.fairness.metrics import audit_fairness
from src.fairness.plots import save_calibration_plot, save_pareto_plot
from src.fairness.postprocess import GroupThresholdPostProcessor
from src.router.cost_optimizer import apply_cascade_routing, compute_business_loss_per_1k, optimize_router_thresholds
from src.tier1.calibration import compute_ece, fit_isotonic_calibrator
from src.tier1.train_lgbm_onnx import score_onnx, train_and_export_tier1
from src.tier3.deberta_baseline import DebertaTextBaseline
from src.tier3.fusion_head import LogisticFusionHead
from src.tier3.train_qlora import QLoRATier3Scorer


def measure_variant_latencies_ms(
    session,
    calibrator,
    x_test: np.ndarray,
    texts_test: list[str],
    escalated_mask: np.ndarray,
    text_scorer=None,
    fusion_head=None,
    max_samples: int = 300,
) -> tuple[float, float]:
    n = min(max_samples, len(x_test))
    times = []
    for i in range(n):
        t0 = perf_counter()
        if fusion_head is not None or text_scorer is None:
            p1 = calibrator.predict(score_onnx(session, x_test[i : i + 1]))
        if escalated_mask[i] and text_scorer is not None:
            t3_logit = text_scorer.predict_logits([texts_test[i]])
            if fusion_head is not None:
                fusion_head.predict_proba(p1, t3_logit)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        times.append(elapsed_ms)
    arr = np.asarray(times, dtype=np.float64)
    return round(float(np.percentile(arr, 50)), 2), round(float(np.percentile(arr, 99)), 2)


def run_full_pipeline(root: Path = Path(".")) -> dict:
    prepare_data(root)
    df = load_and_clean_loans(root)
    train_df, val_df, test_df = chronological_split(df)

    x_train_df = build_application_features(train_df)
    feature_cols = list(x_train_df.columns)
    x_val_df = build_application_features(val_df, reference_columns=feature_cols)
    x_test_df = build_application_features(test_df, reference_columns=feature_cols)

    x_train = x_train_df.to_numpy("float32")
    x_val = x_val_df.to_numpy("float32")
    x_test = x_test_df.to_numpy("float32")

    y_train = train_df["target_default"].to_numpy()
    y_val = val_df["target_default"].to_numpy()
    y_test = test_df["target_default"].to_numpy()

    g_val = val_df["low_income_zip"].to_numpy()
    g_test = test_df["low_income_zip"].to_numpy()

    artifacts_dir = root / "artifacts"
    onnx_path = artifacts_dir / "tier1_lgbm.onnx"
    native, session = train_and_export_tier1(x_train, y_train, onnx_path)

    raw_val = score_onnx(session, x_val)
    raw_test = score_onnx(session, x_test)

    export_error = float(np.max(np.abs(raw_test-native.predict_proba(x_test)[:,1])))
    if export_error > 1e-4:
        raise ValueError(f"Holdout ONNX prediction mismatch: {export_error}")
    mid = len(val_df) // 2
    calibrator = fit_isotonic_calibrator(raw_val[:mid], y_val[:mid])
    p1_val = calibrator.predict(raw_val)
    p1_test = calibrator.predict(raw_test)

    train_texts = combine_text_fields(train_df)
    val_texts = combine_text_fields(val_df)
    test_texts = combine_text_fields(test_df)

    deberta = DebertaTextBaseline().fit(train_texts, y_train)
    qlora = QLoRATier3Scorer().fit(train_texts, y_train)

    deb_val_logits = deberta.predict_logits(val_texts)
    deb_test_logits = deberta.predict_logits(test_texts)

    qlora_val_logits = qlora.predict_logits(val_texts)
    qlora_test_logits = qlora.predict_logits(test_texts)

    deb_fusion = LogisticFusionHead().fit(p1_val[:mid], deb_val_logits[:mid], y_val[:mid])
    qlora_fusion = LogisticFusionHead().fit(p1_val[:mid], qlora_val_logits[:mid], y_val[:mid])

    pfused_deb_val = deb_fusion.predict_proba(p1_val, deb_val_logits)
    pfused_deb_test = deb_fusion.predict_proba(p1_test, deb_test_logits)

    pfused_qlora_val = qlora_fusion.predict_proba(p1_val, qlora_val_logits)
    pfused_qlora_test = qlora_fusion.predict_proba(p1_test, qlora_test_logits)

    router_params = optimize_router_thresholds(
        y_val[mid:],
        p1_val[mid:],
        pfused_qlora_val[mid:],
        target_escalation_max=0.22,
    )
    tau_low = router_params["tau_low"]
    tau_high = router_params["tau_high"]
    tau_dec = router_params["tau_decision"]
    delta_abs = max(0.015, router_params["delta_abstain"])
    router_params["delta_abstain"] = delta_abs

    val_routed = apply_cascade_routing(p1_val[mid:], pfused_qlora_val[mid:], tau_low, tau_high, tau_dec, 0.0)
    postproc = GroupThresholdPostProcessor(base_threshold=tau_dec).fit(
        val_routed["final_prob"],
        y_val[mid:],
        g_val[mid:],
    )

    joblib.dump(
        {
            "feature_columns": feature_cols,
            "calibrator": calibrator,
            "qlora_scorer": qlora,
            "fusion_head": qlora_fusion,
            "router_params": router_params,
            "fairness_postprocessor": postproc,
        },
        artifacts_dir / "cascade_bundle.pkl",
    )

    zeros_bool = np.zeros(len(y_test), dtype=bool)
    ones_bool = np.ones(len(y_test), dtype=bool)

    deb_probs_only = deberta.predict_proba(test_texts)

    cas_deb = apply_cascade_routing(p1_test, pfused_deb_test, tau_low, tau_high, tau_dec, 0.0)
    cas_qlora = apply_cascade_routing(p1_test, pfused_qlora_test, tau_low, tau_high, tau_dec, 0.0)

    fair_decline, fair_abstain_all = postproc.predict(cas_qlora["final_prob"], g_test, delta_abstain=delta_abs)
    fair_abstain = cas_qlora["escalated"] & fair_abstain_all

    configs = [
        (
            "1. Tier 1 Only (LightGBM ONNX)",
            p1_test,
            (p1_test >= tau_dec).astype(int),
            zeros_bool,
            zeros_bool,
            None,
            None,
            0.0,
            0.0,
        ),
        (
            "TF-IDF logistic regression",
            deb_probs_only,
            (deb_probs_only >= tau_dec).astype(int),
            ones_bool,
            zeros_bool,
            deberta,
            None,
            0.005,
            0.0,
        ),
        (
            "TF-IDF fusion",
            cas_deb["final_prob"],
            cas_deb["decline"],
            cas_deb["escalated"],
            zeros_bool,
            deberta,
            deb_fusion,
            0.005,
            0.0,
        ),
        (
            "Rule-augmented text fusion",
            cas_qlora["final_prob"],
            cas_qlora["decline"],
            cas_qlora["escalated"],
            zeros_bool,
            qlora,
            qlora_fusion,
            0.005,
            0.0,
        ),
        (
            "Group thresholds and abstention",
            cas_qlora["final_prob"],
            fair_decline,
            cas_qlora["escalated"],
            fair_abstain,
            qlora,
            qlora_fusion,
            0.005,
            0.0,
        ),
    ]

    predictions = pd.DataFrame(dict(loan_id=test_df.loan_id, actual=y_test, group=g_test))
    ablation = {}
    for name, probs, dec, used_t3, abst, scorer, f_head, c_t3, overhead in configs:
        predictions[name+"_prob"] = probs
        predictions[name+"_decline"] = dec
        predictions[name+"_routed"] = used_t3
        predictions[name+"_review"] = abst
        roc = float(roc_auc_score(y_test, probs))
        pr = float(average_precision_score(y_test, probs))
        ece = compute_ece(probs, y_test, num_bins=15)
        loss = compute_business_loss_per_1k(y_test, dec, used_t3, abst, c_tier3=c_t3)
        fair = audit_fairness(probs, y_test, dec, g_test)
        p50, p99 = measure_variant_latencies_ms(
            session,
            calibrator,
            x_test,
            test_texts,
            used_t3,
            text_scorer=scorer,
            fusion_head=f_head,
        )
        ablation[name] = {
            "roc_auc": round(roc, 4),
            "pr_auc": round(pr, 4),
            "ece": round(ece, 4),
            "exp_loss_per_1k_usd": round(loss, 2),
            "eod": fair["eod"],
            "dpd": fair["dpd"],
            "subgroup_ece_gap": fair["subgroup_ece_gap"],
            "escalation_rate": round(float(np.mean(used_t3)), 4),
            "abstain_rate": round(float(np.mean(abst)), 4),
            "p50_ms": p50,
            "p99_ms": p99,
        }

    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    predictions.to_csv(results_dir/"holdout_predictions.csv",index=False)
    save_calibration_plot(
        y_test,
        {
            "Uncalibrated Tier 1": raw_test,
            "Calibrated Tier 1": p1_test,
            "Rule-augmented text fusion": cas_qlora["final_prob"],
        },
        results_dir / "calibration_curve.png",
    )
    base_loss = ablation["1. Tier 1 Only (LightGBM ONNX)"]["exp_loss_per_1k_usd"]
    save_pareto_plot(ablation, base_loss, results_dir / "pareto_frontier.png")

    failures = []
    for idx in range(len(test_df)):
        if len(failures) >= 3:
            break
        if not fair_abstain[idx] and fair_decline[idx] != y_test[idx]:
            row = test_df.iloc[idx]
            failures.append(
                {
                    "loan_id": str(row["loan_id"]),
                    "actual_default": int(y_test[idx]),
                    "predicted_decline": int(fair_decline[idx]),
                    "tier1_prob": round(float(p1_test[idx]), 4),
                    "fused_prob": round(float(cas_qlora["final_prob"][idx]), 4),
                    "sub_grade": str(row["sub_grade"]),
                    "dti": float(row["dti"]),
                    "fico_range_low": int(row["fico_range_low"]),
                    "desc": str(row["desc"]),
                }
            )

    payload = {
        "onnx_max_abs_holdout_error": export_error,
        "split_counts": [len(train_df),len(val_df),len(test_df)],
        "source": "local loan data; generated fixtures by default",
        "uncalibrated_tier1_ece": round(compute_ece(raw_test, y_test, num_bins=15), 4),
        "router_thresholds": router_params,
        "fairness_thresholds": {
            "group_0_high_income_zip": round(postproc.threshold_a0, 4),
            "group_1_low_income_zip": round(postproc.threshold_a1, 4),
        },
        "ablation_table": ablation,
        "failure_samples": failures,
    }
    (results_dir / "ablation_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[2]
    report = run_full_pipeline(root_dir)
    print(json.dumps(report["ablation_table"], indent=2))
