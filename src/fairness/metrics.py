import numpy as np
from src.tier1.calibration import compute_ece


def demographic_parity_difference(y_pred: np.ndarray, group_a: np.ndarray) -> float:
    pred = np.asarray(y_pred, dtype=int)
    grp = np.asarray(group_a, dtype=int)

    approve_a1 = float(np.mean(pred[grp == 1] == 0)) if np.any(grp == 1) else 0.0
    approve_a0 = float(np.mean(pred[grp == 0] == 0)) if np.any(grp == 0) else 0.0
    return abs(approve_a1 - approve_a0)


def equalized_odds_difference(y_true: np.ndarray, y_pred: np.ndarray, group_a: np.ndarray) -> float:
    true = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    grp = np.asarray(group_a, dtype=int)

    def rates(mask: np.ndarray) -> tuple[float, float]:
        pos = mask & (true == 1)
        neg = mask & (true == 0)
        tpr = float(np.mean(pred[pos] == 1)) if np.any(pos) else 0.0
        fpr = float(np.mean(pred[neg] == 1)) if np.any(neg) else 0.0
        return tpr, fpr

    tpr1, fpr1 = rates(grp == 1)
    tpr0, fpr0 = rates(grp == 0)
    return max(abs(tpr1 - tpr0), abs(fpr1 - fpr0))


def subgroup_calibration_gap(probs: np.ndarray, y_true: np.ndarray, group_a: np.ndarray, num_bins: int = 15) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    grp = np.asarray(group_a, dtype=int)

    ece1 = compute_ece(p[grp == 1], y[grp == 1], num_bins=num_bins) if np.any(grp == 1) else 0.0
    ece0 = compute_ece(p[grp == 0], y[grp == 0], num_bins=num_bins) if np.any(grp == 0) else 0.0
    return abs(ece1 - ece0)


def audit_fairness(probs: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, group_a: np.ndarray) -> dict:
    return {
        "dpd": round(demographic_parity_difference(y_pred, group_a), 4),
        "eod": round(equalized_odds_difference(y_true, y_pred, group_a), 4),
        "subgroup_ece_gap": round(subgroup_calibration_gap(probs, y_true, group_a), 4),
    }
