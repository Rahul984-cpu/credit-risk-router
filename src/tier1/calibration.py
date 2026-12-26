import numpy as np
from sklearn.isotonic import IsotonicRegression


def fit_isotonic_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> IsotonicRegression:
    calibrator = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
    calibrator.fit(raw_probs, y_true)
    return calibrator


def compute_ece(probs: np.ndarray, y_true: np.ndarray, num_bins: int = 15) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    n_total = len(y_true)
    if n_total == 0:
        return 0.0

    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for idx in range(num_bins):
        low, high = bins[idx], bins[idx + 1]
        if idx == num_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(probs[mask]))
        ece += (count / n_total) * abs(acc - conf)
    return float(ece)
