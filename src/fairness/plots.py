from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve


def save_calibration_plot(y_true: np.ndarray, curves: dict[str, np.ndarray], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    for label, probs in curves.items():
        frac_pos, mean_pred = calibration_curve(y_true, np.clip(probs, 0.0, 1.0), n_bins=15)
        ax.plot(mean_pred, frac_pos, marker="o", markersize=4, label=label)
    ax.set_title("15-Bin Reliability Diagram (Test Split)")
    ax.set_xlabel("Mean Predicted Default Probability")
    ax.set_ylabel("Observed Default Frequency")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_pareto_plot(ablation_rows: dict[str, dict], baseline_loss: float, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    for name, row in ablation_rows.items():
        savings = baseline_loss - float(row["exp_loss_per_1k_usd"])
        eod = float(row["eod"])
        p99 = float(row["p99_ms"])
        ax.scatter(savings, eod, p99, s=65, label=name)

    ax.set_title("Accuracy-Latency-Fairness 3D Pareto Frontier")
    ax.set_xlabel("Dollar Savings / 1k ($)")
    ax.set_ylabel("Equalized Odds Diff (EOD)")
    ax.set_zlabel("p99 Latency (ms)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
