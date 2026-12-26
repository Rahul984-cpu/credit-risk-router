import re
import pandas as pd

APPLICATION_NUMERIC_COLS = [
    "loan_amnt",
    "term_months",
    "int_rate",
    "emp_length_years",
    "annual_inc",
    "dti",
    "fico_range_low",
    "inq_last_6mths",
    "revol_util",
    "loan_to_income",
    "monthly_installment_ratio",
    "credit_utilization_stress",
]

APPLICATION_CATEGORICAL_COLS = [
    "sub_grade",
    "home_ownership",
]

FORBIDDEN_LEAKAGE_COLS = {
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "out_prncp",
    "out_prncp_inv",
    "loan_status",
    "target_default",
}

TEXT_COLS = ["emp_title", "title", "desc"]


def parse_term_months(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    match = re.search(r"(\d+)", str(val))
    return float(match.group(1)) if match else 36.0


def parse_emp_length(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip().lower()
    if "<" in text:
        return 0.5
    match = re.search(r"(\d+)", text)
    return float(match.group(1)) if match else 0.0


def build_application_features(df: pd.DataFrame, reference_columns: list[str] | None = None) -> pd.DataFrame:
    feat = pd.DataFrame(index=df.index)
    feat["loan_amnt"] = pd.to_numeric(df["loan_amnt"], errors="coerce").fillna(0.0)
    feat["term_months"] = df["term"].map(parse_term_months)
    feat["int_rate"] = pd.to_numeric(df["int_rate"], errors="coerce").fillna(0.0)
    feat["emp_length_years"] = df["emp_length"].map(parse_emp_length)
    feat["annual_inc"] = pd.to_numeric(df["annual_inc"], errors="coerce").fillna(1.0).clip(lower=1.0)
    feat["dti"] = pd.to_numeric(df["dti"], errors="coerce").fillna(0.0)
    feat["fico_range_low"] = pd.to_numeric(df["fico_range_low"], errors="coerce").fillna(680.0)
    feat["inq_last_6mths"] = pd.to_numeric(df["inq_last_6mths"], errors="coerce").fillna(0.0)
    feat["revol_util"] = pd.to_numeric(df["revol_util"], errors="coerce").fillna(0.0)

    feat["loan_to_income"] = feat["loan_amnt"] / feat["annual_inc"]
    monthly_inc = feat["annual_inc"] / 12.0
    approx_monthly_pmt = (feat["loan_amnt"] * (1.0 + (feat["int_rate"] / 100.0) * (feat["term_months"] / 12.0))) / feat["term_months"].clip(lower=1.0)
    feat["monthly_installment_ratio"] = approx_monthly_pmt / monthly_inc.clip(lower=1.0)
    feat["credit_utilization_stress"] = (feat["revol_util"] / 100.0) * (1.0 + 0.15 * feat["inq_last_6mths"])

    dummies = pd.get_dummies(
        df[APPLICATION_CATEGORICAL_COLS].astype(str),
        prefix=APPLICATION_CATEGORICAL_COLS,
        dtype=float,
    )
    combined = pd.concat([feat, dummies], axis=1)

    leaked = FORBIDDEN_LEAKAGE_COLS.intersection(set(combined.columns))
    if leaked:
        raise ValueError(f"Post-origination leakage columns detected: {sorted(leaked)}")

    if reference_columns is not None:
        combined = combined.reindex(columns=reference_columns, fill_value=0.0)

    return combined.astype("float32")


def combine_text_fields(df: pd.DataFrame) -> list[str]:
    texts = []
    for emp, title, desc in zip(df["emp_title"], df["title"], df["desc"]):
        texts.append(f"Role: {emp} | Purpose: {title} | Description: {desc}")
    return texts
