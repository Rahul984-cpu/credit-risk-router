import numpy as np
from sklearn.linear_model import LogisticRegression


def safe_logit(prob: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(prob, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(clipped / (1.0 - clipped))


class LogisticFusionHead:
    def __init__(self):
        self.meta = LogisticRegression(random_state=42)

    @staticmethod
    def build_meta_features(tier1_prob: np.ndarray, tier3_logit: np.ndarray) -> np.ndarray:
        t1_logit = safe_logit(tier1_prob)
        t3 = np.asarray(tier3_logit, dtype=np.float64)
        return np.column_stack([t1_logit, t3])

    def fit(self, tier1_prob: np.ndarray, tier3_logit: np.ndarray, y_true: np.ndarray) -> "LogisticFusionHead":
        meta_x = self.build_meta_features(tier1_prob, tier3_logit)
        self.meta.fit(meta_x, y_true)
        return self

    def predict_proba(self, tier1_prob: np.ndarray, tier3_logit: np.ndarray) -> np.ndarray:
        meta_x = self.build_meta_features(tier1_prob, tier3_logit)
        return self.meta.predict_proba(meta_x)[:, 1].astype(np.float64)
