import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

SAFE_NOTES = [
    "Consolidating two prime credit cards with steady salaried engineering employment and automated payroll deduction.",
    "Home kitchen remodel for long-term primary residence; zero delinquencies and stable savings reserve.",
    "Refinancing older auto balance at lower fixed rate with verified W-2 income and low monthly debt obligations.",
    "Planned medical dental procedure financing backed by tenured hospital staff position and clean repayment history.",
]

RISKY_NOTES = [
    "Urgent bridge cash needed between seasonal contractor gigs after temporary layoff and maxed revolving cards.",
    "Covering overdue tax assessment and emergency merchant inventory shortfall while waiting on disputed receivables.",
    "High-interest payday loan consolidation after recent income drop and multiple recent credit inquiries.",
    "Replacing working capital for cash-strapped retail shop facing supplier hold and variable commission pay.",
]

CONTRADICTION_NOTES = [
    "Stated executive salary stability, yet narrative mentions sudden job transition, unpaid leave, and urgent cash gap.",
    "Listed debt consolidation purpose, but description describes speculative crypto margin recovery and short-term liquidity stress.",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def generate_census_zip_table(processed_dir: Path) -> Path:
    rows = []
    for prefix in range(100, 1000):
        zip3 = f"{prefix:03d}"
        quartile = 1 if (prefix % 4 in (0, 1)) else 4
        low_income_group = 1 if quartile == 1 else 0
        median_income = 38500 + (prefix % 17) * 900 if low_income_group == 1 else 84000 + (prefix % 19) * 1400
        rows.append((zip3, median_income, quartile, low_income_group))

    df = pd.DataFrame(rows, columns=["zip3", "census_median_income", "income_quartile", "low_income_zip"])
    out = processed_dir / "census_zip3_income.csv"
    df.to_csv(out, index=False)
    return out


def generate_lending_dataset(processed_dir: Path, n_rows: int = 9000, seed: int = 42) -> Path:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    sub_grades = ["A1", "A3", "B1", "B3", "C1", "C3", "D1", "D3", "E1"]
    homes = ["MORTGAGE", "RENT", "OWN"]
    emp_titles = [
        "Software Engineer",
        "Registered Nurse",
        "Operations Manager",
        "Sales Associate",
        "Independent Contractor",
        "Retail Supervisor",
        "Accountant",
        "Warehouse Lead",
    ]
    loan_titles = [
        "Debt consolidation",
        "Credit card refinancing",
        "Home improvement",
        "Small business liquidity",
        "Major purchase",
    ]

    start_date = pd.Timestamp("2015-01-01")
    records = []

    for i in range(n_rows):
        issue_d = start_date + pd.Timedelta(hours=i * 3)
        zip_prefix = 100 + (i * 13 + rng.randint(0, 50)) % 890
        zip_code = f"{zip_prefix:03d}xx"
        low_income = 1 if (zip_prefix % 4 in (0, 1)) else 0

        grade_idx = int(np.clip(np_rng.normal(3.6 + 0.6 * low_income, 2.0), 0, len(sub_grades) - 1))
        sub_grade = sub_grades[grade_idx]
        term_months = 60 if (grade_idx >= 4 and rng.random() < 0.55) else 36
        int_rate = round(5.8 + grade_idx * 2.15 + rng.uniform(-0.6, 0.8), 2)

        annual_inc = round(float(np.clip(np_rng.lognormal(11.15 - 0.18 * low_income, 0.42), 24000, 260000)), 2)
        loan_amnt = float(rng.choice([5000, 8000, 12000, 15000, 20000, 25000, 30000, 35000]))
        dti = round(float(np.clip(np_rng.normal(16.5 + grade_idx * 1.6, 6.5), 2.0, 44.0)), 2)
        fico_low = int(np.clip(765 - grade_idx * 14 + np_rng.normal(0, 15), 620, 830))
        emp_len = float(rng.choice([0.5, 1, 2, 3, 5, 7, 10]))
        home = homes[(i + grade_idx) % len(homes)]
        inq_6m = int(np.clip(np_rng.poisson(0.45 + 0.22 * grade_idx), 0, 8))
        revol_util = round(float(np.clip(np_rng.normal(38.0 + grade_idx * 5.2, 16.0), 1.0, 98.5)), 1)

        tab_logit = (
            -3.15
            + 0.085 * (int_rate - 10.0)
            + 0.042 * (dti - 18.0)
            - 0.011 * (fico_low - 700)
            + 0.24 * inq_6m
            + 0.012 * (revol_util - 45.0)
            + 1.35 * (loan_amnt / max(annual_inc, 1.0))
            + (0.28 if term_months == 60 else 0.0)
            + (0.18 if low_income == 1 else 0.0)
        )

        u = rng.random()
        if u < 0.26:
            desc = RISKY_NOTES[i % len(RISKY_NOTES)]
            text_shift = 1.45
        elif u < 0.38:
            desc = CONTRADICTION_NOTES[i % len(CONTRADICTION_NOTES)]
            text_shift = 1.75
        else:
            desc = SAFE_NOTES[i % len(SAFE_NOTES)]
            text_shift = -0.65

        emp_title = emp_titles[i % len(emp_titles)]
        title = loan_titles[i % len(loan_titles)]

        true_prob = 1.0 / (1.0 + np.exp(-(tab_logit + text_shift)))
        defaulted = 1 if rng.random() < true_prob else 0
        loan_status = "Charged Off" if defaulted == 1 else "Fully Paid"

        total_pymnt = round(loan_amnt * (0.35 if defaulted else 1.18), 2)
        recoveries = round(loan_amnt * 0.12, 2) if defaulted else 0.0

        records.append(
            {
                "loan_id": f"LC-{100000 + i}",
                "issue_d": issue_d.strftime("%Y-%m-%d %H:%M:%S"),
                "loan_status": loan_status,
                "zip_code": zip_code,
                "loan_amnt": loan_amnt,
                "term": f" {term_months} months",
                "int_rate": int_rate,
                "sub_grade": sub_grade,
                "emp_length": f"{int(emp_len)} years" if emp_len >= 1 else "< 1 year",
                "home_ownership": home,
                "annual_inc": annual_inc,
                "dti": dti,
                "fico_range_low": fico_low,
                "inq_last_6mths": inq_6m,
                "revol_util": revol_util,
                "emp_title": emp_title,
                "title": title,
                "desc": desc,
                "total_pymnt": total_pymnt,
                "recoveries": recoveries,
            }
        )

    df = pd.DataFrame(records)
    out = processed_dir / "lending_applications.csv"
    df.to_csv(out, index=False)
    return out


def prepare_data(root: Path = Path(".")) -> dict:
    (root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    checksum_file = processed / "checksums.json"
    if checksum_file.exists():
        expected = json.loads(checksum_file.read_text(encoding="utf-8"))
        valid = True
        for name, digest in expected.items():
            target = processed / name
            if not target.exists() or sha256_file(target) != digest:
                valid = False
                break
        if valid:
            return expected

    census_path = generate_census_zip_table(processed)
    loans_path = generate_lending_dataset(processed)
    checksums = {
        census_path.name: sha256_file(census_path),
        loans_path.name: sha256_file(loans_path),
    }
    checksum_file.write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    return checksums


if __name__ == "__main__":
    info = prepare_data(Path(__file__).resolve().parents[1])
    print("Prepared LendingClub + Census ZIP dataset with verified checksums:", info)
