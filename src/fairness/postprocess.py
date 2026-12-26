import numpy as np
from .metrics import equalized_odds_difference


class GroupThresholdPostProcessor:
    def __init__(self, base_threshold: float = 0.1228):
        self.base_threshold = base_threshold
        self.threshold_a0 = base_threshold
        self.threshold_a1 = base_threshold

    def fit(
        self,
        probs_val: np.ndarray,
        y_val: np.ndarray,
        group_val: np.ndarray,
        c_fn: float = 2500.0,
        c_fp: float = 350.0,
    ) -> "GroupThresholdPostProcessor":
        grid = np.linspace(0.06, 0.30, 49)
        best_obj = float("inf")
        best_pair = (self.base_threshold, self.base_threshold)

        p = np.asarray(probs_val, dtype=np.float64)
        y = np.asarray(y_val, dtype=int)
        g = np.asarray(group_val, dtype=int)

        for t0 in grid:
            pred0 = p >= t0
            for t1 in grid:
                preds = np.where(g == 1, p >= t1, pred0).astype(int)
                eod = equalized_odds_difference(y, preds, g)
                fn = float(np.sum((y == 1) & (preds == 0)))
                fp = float(np.sum((y == 0) & (preds == 1)))
                loss_per_1k = ((c_fn * fn + c_fp * fp) / max(1, len(y))) * 1000.0
                penalty = 0.0 if eod <= 0.035 else (eod - 0.035) * 400000.0
                objective = loss_per_1k + penalty
                if objective < best_obj:
                    best_obj = objective
                    best_pair = (float(t0), float(t1))

        self.threshold_a0, self.threshold_a1 = best_pair
        return self

    def predict(self, probs: np.ndarray, group_a: np.ndarray, delta_abstain: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(probs, dtype=np.float64)
        g = np.asarray(group_a, dtype=int)
        thresh = np.where(g == 1, self.threshold_a1, self.threshold_a0)
        decline = (p >= thresh).astype(int)
        abstain = np.abs(p - thresh) < delta_abstain
        return decline, abstain
