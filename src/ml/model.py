"""
ML Inference Wrapper

Loads the trained classifier (see train_model.py) and exposes a simple
`predict_proba` interface consumed by the authenticity scoring engine.
"""

import os

import joblib
import numpy as np


class CounterfeitClassifier:
    def __init__(self, model_path: str, feature_names_path: str):
        self.model = None
        self.feature_names = None
        if os.path.exists(model_path) and os.path.exists(feature_names_path):
            self.model = joblib.load(model_path)
            self.feature_names = joblib.load(feature_names_path)

    @property
    def is_available(self) -> bool:
        return self.model is not None

    def predict_counterfeit_probability(self, sub_scores: dict) -> float:
        """
        Args:
            sub_scores: dict of the 8 engineered features (0-1 each).
        Returns:
            Probability (0-1) that the item is counterfeit, per the model.
        """
        if not self.is_available:
            return None
        import pandas as pd
        x = pd.DataFrame([[sub_scores.get(f, 0.0) for f in self.feature_names]], columns=self.feature_names)
        proba = self.model.predict_proba(x)[0]
        # class 1 == counterfeit (see train_model.py label convention)
        return float(proba[1])
