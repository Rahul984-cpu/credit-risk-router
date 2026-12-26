from pathlib import Path
import pandas as pd


RESOLVED_OUTCOMES = {
    "Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1,
}


def load_and_clean_loans(root: Path = Path(".")) -> pd.DataFrame:
    raw_lc = root / "data" / "raw" / "accepted_2007_to_2018Q4.csv"
    processed_lc = root / "data" / "processed" / "lending_applications.csv"
    census_path = root / "data" / "processed" / "census_zip3_income.csv"

    source_path = raw_lc if raw_lc.exists() else processed_lc
    df = pd.read_csv(source_path, low_memory=False)

    df = df[df["loan_status"].isin(RESOLVED_OUTCOMES.keys())].copy()
    df["target_default"] = df["loan_status"].map(RESOLVED_OUTCOMES).astype(int)

    for text_col in ("emp_title", "title", "desc"):
        df = df[df[text_col].notna() & (df[text_col].astype(str).str.strip() != "")]

    df["issue_dt"] = pd.to_datetime(df["issue_d"])
    df["zip3"] = df["zip_code"].astype(str).str.slice(0, 3)

    census = pd.read_csv(census_path, dtype={"zip3": str})
    df = df.merge(census[["zip3", "income_quartile", "low_income_zip"]], on="zip3", how="left")
    df["low_income_zip"] = df["low_income_zip"].fillna(0).astype(int)

    df = df.sort_values(["issue_dt", "loan_id"], kind="stable").reset_index(drop=True)
    return df


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values("issue_dt", kind="stable").reset_index(drop=True)
    n = len(ordered)
    i_train = int(n * train_ratio)
    i_val = int(n * (train_ratio + val_ratio))

    t_train = ordered["issue_dt"].iloc[i_train]
    t_val = ordered["issue_dt"].iloc[i_val]

    train_df = ordered[ordered["issue_dt"] < t_train].copy()
    val_df = ordered[(ordered["issue_dt"] >= t_train) & (ordered["issue_dt"] < t_val)].copy()
    test_df = ordered[ordered["issue_dt"] >= t_val].copy()
    return train_df, val_df, test_df
