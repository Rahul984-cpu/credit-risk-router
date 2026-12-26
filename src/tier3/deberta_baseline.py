import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


class DebertaTextBaseline:
    def __init__(self, use_hf_deberta: bool = False):
        self.use_hf_deberta = use_hf_deberta
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)),
                ("clf", LogisticRegression(C=1.0, max_iter=300, random_state=42)),
            ]
        )

    def fit(self, texts: list[str], labels: np.ndarray) -> "DebertaTextBaseline":
        self.pipeline.fit(texts, labels)
        return self

    def predict_logits(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.decision_function(texts).astype(np.float64)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(texts)[:, 1].astype(np.float64)
