from pathlib import Path
import numpy as np

from scripts.download_and_prepare import prepare_data
from src.data.features import build_application_features
from src.data.preprocess import chronological_split, load_and_clean_loans
from src.tier1.calibration import compute_ece, fit_isotonic_calibrator
from src.tier1.train_lgbm_onnx import score_onnx, train_and_export_tier1


def test_onnx_parity_and_isotonic_ece_improvement():
    root = Path(__file__).resolve().parents[1]
    prepare_data(root)
    df = load_and_clean_loans(root)
    train_df, val_df, test_df = chronological_split(df)

    x_train_df = build_application_features(train_df)
    cols = list(x_train_df.columns)
    x_val = build_application_features(val_df, cols).to_numpy("float32")
    x_test = build_application_features(test_df, cols).to_numpy("float32")

    onnx_file = root / "artifacts" / "test_parity.onnx"
    model, session = train_and_export_tier1(
        x_train_df.to_numpy("float32"),
        train_df["target_default"].to_numpy(),
        onnx_file,
    )

    onnx_p = score_onnx(session, x_test[:100])
    lgbm_p = model.predict_proba(x_test[:100])[:, 1]
    np.testing.assert_allclose(onnx_p, lgbm_p, atol=1e-5)

    raw_val = score_onnx(session, x_val)
    cal = fit_isotonic_calibrator(raw_val, val_df["target_default"].to_numpy())
    cal_test = cal.predict(score_onnx(session, x_test))
    ece = compute_ece(cal_test, test_df["target_default"].to_numpy(), num_bins=15)
    if onnx_file.exists():
        onnx_file.unlink()
    assert ece < 0.05
