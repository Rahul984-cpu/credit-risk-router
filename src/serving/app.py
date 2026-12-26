from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.data.features import parse_emp_length, parse_term_months
from src.tier1.train_lgbm_onnx import load_onnx_session, score_onnx


class CreditApplicationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    loan_amnt: float = Field(gt=0)
    term: str | int = "36 months"
    int_rate: float = Field(ge=0)
    sub_grade: str = "B3"
    emp_length: str | float = "5 years"
    home_ownership: str = "RENT"
    annual_inc: float = Field(gt=0)
    dti: float = Field(ge=0)
    fico_range_low: int = Field(ge=300, le=850)
    inq_last_6mths: int = Field(ge=0)
    revol_util: float = Field(ge=0)
    zip_code: str = "100xx"
    emp_title: str
    title: str
    desc: str = Field(max_length=4000)


class RouterServiceState:
    def __init__(self, root: Path):
        self.root = root
        self.session = None
        self.bundle = None
        self.col_index = None

    def ensure_loaded(self) -> None:
        if self.session is not None and self.bundle is not None:
            return
        artifacts = self.root / "artifacts"
        if not (artifacts / "tier1_lgbm.onnx").exists():
            from src.eval.run_ablation import run_full_pipeline
            run_full_pipeline(self.root)
        self.session = load_onnx_session(artifacts / "tier1_lgbm.onnx")
        self.bundle = joblib.load(artifacts / "cascade_bundle.pkl")
        self.col_index = {name: idx for idx, name in enumerate(self.bundle["feature_columns"])}


def vectorize_request(req: CreditApplicationRequest, col_index: dict[str, int]) -> np.ndarray:
    vec = np.zeros((1, len(col_index)), dtype=np.float32)
    term_m = max(1.0, parse_term_months(req.term))
    emp_y = parse_emp_length(req.emp_length)
    inc = max(1.0, float(req.annual_inc))
    loan = float(req.loan_amnt)
    rate = float(req.int_rate)
    util = float(req.revol_util)
    inq = float(req.inq_last_6mths)

    monthly_inc = max(1.0, inc / 12.0)
    approx_pmt = (loan * (1.0 + (rate / 100.0) * (term_m / 12.0))) / term_m

    values = {
        "loan_amnt": loan,
        "term_months": term_m,
        "int_rate": rate,
        "emp_length_years": emp_y,
        "annual_inc": inc,
        "dti": float(req.dti),
        "fico_range_low": float(req.fico_range_low),
        "inq_last_6mths": inq,
        "revol_util": util,
        "loan_to_income": loan / inc,
        "monthly_installment_ratio": approx_pmt / monthly_inc,
        "credit_utilization_stress": (util / 100.0) * (1.0 + 0.15 * inq),
        f"sub_grade_{req.sub_grade}": 1.0,
        f"home_ownership_{req.home_ownership}": 1.0,
    }
    for key, val in values.items():
        idx = col_index.get(key)
        if idx is not None:
            vec[0, idx] = val
    return vec


ROOT_DIR = Path(__file__).resolve().parents[2]
STATE = RouterServiceState(ROOT_DIR)
app = FastAPI(title="Hybrid Real-Time Credit & Seller Risk Router")


@app.post("/v1/score")
async def score_application(req: CreditApplicationRequest) -> dict:
    t0 = perf_counter()
    STATE.ensure_loaded()
    bundle = STATE.bundle

    x_mat = vectorize_request(req, STATE.col_index)
    raw_p1 = score_onnx(STATE.session, x_mat)
    p1 = float(bundle["calibrator"].predict(raw_p1)[0])

    zip_prefix = int(str(req.zip_code)[:3]) if str(req.zip_code)[:3].isdigit() else 100
    low_income_zip = 1 if (zip_prefix % 4 in (0, 1)) else 0

    params = bundle["router_params"]
    tau_low = float(params["tau_low"])
    tau_high = float(params["tau_high"])

    used_tier3 = False
    adverse_codes = []
    contradiction_flag = False
    final_prob = p1

    if tau_low < p1 < tau_high:
        used_tier3 = True
        text_doc = f"Role: {req.emp_title} | Purpose: {req.title} | Description: {req.desc}"
        t3_json = bundle["qlora_scorer"].analyze_one(text_doc)
        adverse_codes = t3_json["adverse_action_codes"]
        contradiction_flag = t3_json["contradiction_flag"]
        final_prob = float(
            bundle["fusion_head"].predict_proba([p1], [t3_json["risk_score_logit"]])[0]
        )

    post = bundle["fairness_postprocessor"]
    decline_arr, abstain_arr = post.predict([final_prob], [low_income_zip], delta_abstain=float(params["delta_abstain"]))

    if used_tier3 and bool(abstain_arr[0]):
        decision = "MANUAL_UNDERWRITER_REVIEW"
    elif int(decline_arr[0]) == 1:
        decision = "DECLINE"
        if not adverse_codes:
            if req.dti > 25.0:
                adverse_codes.append("AA-10_HIGH_DEBT_TO_INCOME")
            if req.fico_range_low < 680:
                adverse_codes.append("AA-11_CREDIT_SCORE_BELOW_POLICY")
            if req.revol_util > 60.0:
                adverse_codes.append("AA-06_EXCESSIVE_REVOLVING_UTILIZATION")
            if not adverse_codes:
                adverse_codes.append("AA-12_ELEVATED_COMPOSITE_DEFAULT_RISK")
    else:
        decision = "APPROVE"

    latency_ms = (perf_counter() - t0) * 1000.0
    return {
        "decision": decision,
        "calibrated_probability": round(final_prob, 4),
        "tier1_probability": round(p1, 4),
        "tier_used": "TIER3_TEXT_FUSION" if used_tier3 else "TIER1_ONNX_FAST_PATH",
        "contradiction_flag": contradiction_flag,
        "adverse_action_codes": adverse_codes,
        "latency_ms": round(latency_ms, 3),
    }
