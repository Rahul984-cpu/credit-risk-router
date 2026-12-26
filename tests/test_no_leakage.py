from pathlib import Path
from scripts.download_and_prepare import prepare_data
from src.data.features import FORBIDDEN_LEAKAGE_COLS, build_application_features
from src.data.preprocess import chronological_split, load_and_clean_loans


def test_zero_post_origination_leakage_columns():
    root = Path(__file__).resolve().parents[1]
    prepare_data(root)
    df = load_and_clean_loans(root)

    assert "total_pymnt" in df.columns
    assert "recoveries" in df.columns

    feat = build_application_features(df.head(100))
    assert FORBIDDEN_LEAKAGE_COLS.isdisjoint(set(feat.columns))


def test_strict_chronological_issue_date_split():
    root = Path(__file__).resolve().parents[1]
    prepare_data(root)
    df = load_and_clean_loans(root)
    train_df, val_df, test_df = chronological_split(df)

    assert train_df["issue_dt"].max() < val_df["issue_dt"].min()
    assert val_df["issue_dt"].max() < test_df["issue_dt"].min()
    assert "Current" not in set(df["loan_status"])
