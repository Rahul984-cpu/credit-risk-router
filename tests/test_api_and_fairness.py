from pathlib import Path
from fastapi.testclient import TestClient

from src.eval.run_ablation import run_full_pipeline
from src.serving.app import app
from src.serving.load_test import run_load_test


def test_ablation_fairness_and_fastapi_endpoint():
    root = Path(__file__).resolve().parents[1]
    report = run_full_pipeline(root)

    v5_eod = report["ablation_table"]["Rule-augmented text fusion"]["eod"]
    v6_eod = report["ablation_table"]["Group thresholds and abstention"]["eod"]
    assert v6_eod <= v5_eod

    client = TestClient(app)
    resp = client.post(
        "/v1/score",
        json={
            "loan_amnt": 18000,
            "term": "60 months",
            "int_rate": 17.5,
            "sub_grade": "D1",
            "emp_length": "2 years",
            "home_ownership": "RENT",
            "annual_inc": 52000,
            "dti": 28.4,
            "fico_range_low": 655,
            "inq_last_6mths": 3,
            "revol_util": 76.0,
            "zip_code": "101xx",
            "emp_title": "Sales Associate",
            "title": "Debt consolidation",
            "desc": "Stated executive salary stability, yet narrative mentions sudden job transition, unpaid leave, and urgent cash gap.",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] in ("APPROVE", "DECLINE", "MANUAL_UNDERWRITER_REVIEW")
    assert 0.0 <= body["calibrated_probability"] <= 1.0

    load_stats = run_load_test(root, num_requests=60)
    assert load_stats["total_requests"] == 60
    assert load_stats["p99_ms"] < 250.0
