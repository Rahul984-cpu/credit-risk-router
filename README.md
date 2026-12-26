# Credit risk router

Public credit-default benchmark: 30,000 UCI clients, five-fold out-of-fold LightGBM ROC-AUC 0.782 and average precision 0.554. The full LendingClub cascade is pending.

## Reproduce

```powershell
python -m pip install -r requirements.txt
python public_credit.py
python -m src.eval.run_ablation
python http_benchmark.py
python -m pytest -q
python -m uvicorn src.serving.app:app
```

Open http://127.0.0.1:8000/docs for the scoring endpoint. The public benchmark downloads the original UCI archive and validates its SHA-256. results/uci_predictions.csv.gz contains the fold and probabilities. results/holdout_predictions.csv contains the synthetic cascade outputs and decisions. results/ablation_metrics.json includes calibration, fairness and routing measurements.

Real LendingClub/Census cascade validation, actual DeBERTa and QLoRA training, and commercial-model comparisons remain outstanding. The default reports use the names of the executed methods.
