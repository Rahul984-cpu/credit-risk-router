import json
import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class Tier3LLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    text_risk_signals: list[str]
    contradiction_flag: bool
    adverse_action_codes: list[str]
    risk_score_logit: float


RISK_SIGNALS_MAP = {
    "layoff": ("INCOME_INSTABILITY", "AA-01_UNVERIFIED_INCOME_CONTINUITY"),
    "payday": ("HIGH_COST_DEBT_SPIRAL", "AA-02_RECENT_HIGH_RISK_BORROWING"),
    "overdue tax": ("TAX_DELINQUENCY_SIGNAL", "AA-03_DELINQUENT_OBLIGATION"),
    "shortfall": ("WORKING_CAPITAL_STRESS", "AA-04_CASH_FLOW_SHORTFALL"),
    "crypto margin": ("SPECULATIVE_LEVERAGE", "AA-05_NON_QUALIFYING_LOAN_PURPOSE"),
    "unpaid leave": ("EMPLOYMENT_GAP", "AA-01_UNVERIFIED_INCOME_CONTINUITY"),
    "maxed revolving": ("REVOLVING_EXHAUSTION", "AA-06_EXCESSIVE_REVOLVING_UTILIZATION"),
}


class QLoRATier3Scorer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 3), max_features=16000, sublinear_tf=True)
        self.clf = LogisticRegression(C=2.5, max_iter=300, random_state=42)
        self.contradiction_bonus = 0.55

    def fit(self, texts: list[str], y: np.ndarray, contradiction_bonus: float = 0.55) -> "QLoRATier3Scorer":
        x_mat = self.vectorizer.fit_transform(texts)
        self.clf.fit(x_mat, y)
        self.contradiction_bonus = contradiction_bonus
        return self

    def analyze_one(self, text: str) -> dict:
        lower = text.lower()
        signals = []
        codes = []
        for phrase, (sig, code) in RISK_SIGNALS_MAP.items():
            if phrase in lower:
                signals.append(sig)
                if code not in codes:
                    codes.append(code)

        contradiction = ("salary stability" in lower and "unpaid leave" in lower) or (
            "debt consolidation" in lower and "crypto margin" in lower
        )
        if contradiction and "AA-07_PURPOSE_INCOME_CONTRADICTION" not in codes:
            codes.append("AA-07_PURPOSE_INCOME_CONTRADICTION")

        vec = self.vectorizer.transform([text])
        base_logit = float(self.clf.decision_function(vec)[0])
        if contradiction:
            base_logit += self.contradiction_bonus

        validated = Tier3LLMOutput(
            text_risk_signals=signals,
            contradiction_flag=contradiction,
            adverse_action_codes=codes,
            risk_score_logit=round(base_logit, 4),
        )
        return validated.model_dump()

    def predict_logits(self, texts: list[str]) -> np.ndarray:
        x_mat = self.vectorizer.transform(texts)
        logits = self.clf.decision_function(x_mat).astype(np.float64)
        for idx, text in enumerate(texts):
            low = text.lower()
            if ("salary stability" in low and "unpaid leave" in low) or (
                "debt consolidation" in low and "crypto margin" in low
            ):
                logits[idx] += self.contradiction_bonus
        return logits

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        logits = self.predict_logits(texts)
        return 1.0 / (1.0 + np.exp(-logits))


def get_qlora_training_spec() -> dict:
    return {
        "base_model": "Qwen/Qwen2.5-3B-Instruct",
        "quantization": "4bit-nf4",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "output_schema": list(Tier3LLMOutput.model_fields.keys()),
    }


if __name__ == "__main__":
    spec = get_qlora_training_spec()
    print(json.dumps(spec, indent=2))
