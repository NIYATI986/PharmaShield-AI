r"""
Explainable AI Layer

Theory
A raw probability or score is not actionable for a pharmacist or regulator
-- they need to know *why*. This module provides two complementary
explanation mechanisms:

1. SHAP (SHapley Additive exPlanations): a game-theoretic method that
   attributes a model's prediction to each input feature by computing that
   feature's average marginal contribution across all possible feature
   subsets ("coalitions"), based on the Shapley value from cooperative game
   theory:

        phi_i = sum_{S subseteq F\{i}} [ |S|!(|F|-|S|-1)! / |F|! ]
                * ( f(S union {i}) - f(S) )

   where F is the full feature set, S ranges over subsets not containing
   feature i, and f(S) is the model's expected output using only features
   in S. This satisfies fairness properties (efficiency, symmetry,
   dummy, additivity) that make it the gold-standard for tabular-model
   explainability. For tree ensembles (Random Forest / XGBoost) we use the
   efficient TreeSHAP algorithm (polynomial time instead of exponential).

2. Rule-based natural-language explanation: converts the lowest-scoring
   sub-scores + the `issues` list collected during verification into a
   plain-English explanation ("Why was this flagged?") -- this is what gets
   shown to a non-technical pharmacist, with SHAP values available as a
   supporting technical chart for a regulator/auditor who wants the
   quantitative breakdown.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Explanation:
    top_contributing_factors: list  # [(feature, contribution_0_1), ...]
    plain_language_summary: str
    shap_values: dict = field(default_factory=dict)


HUMAN_READABLE = {
    "text_match_score": "Extracted text does not closely match official registry records",
    "batch_validity": "Batch number is missing, malformed, or doesn't match the manufacturer's known series",
    "expiry_validity": "Expiry date is missing, illegible, expired, or implausibly far in the future",
    "manufacturer_trust": "Manufacturer name on packaging doesn't confidently match official records",
    "image_quality_score": "Uploaded image quality is too low for a fully confident analysis",
    "packaging_similarity": "Packaging color scheme differs from the officially registered design",
    "logo_seal_integrity": "Logo/seal shows signs of low print quality or possible tampering",
    "barcode_qr_validity": "Barcode/QR code is missing or fails structural validation",
}


class Explainer:
    def __init__(self, shap_explainer=None):
        self.shap_explainer = shap_explainer  # optional shap.TreeExplainer

    def explain(self, sub_scores: dict, issues: list) -> Explanation:
        # Rank sub-scores ascending (lowest score = biggest red flag)
        ranked = sorted(sub_scores.items(), key=lambda kv: kv[1])
        top_factors = [(k, round(1 - v, 3)) for k, v in ranked[:4] if v < 0.75]

        if not top_factors:
            summary = "All verification signals are strong. No significant red flags detected."
        else:
            reasons = [HUMAN_READABLE.get(k, k) for k, _ in top_factors]
            summary = "Flagged primarily because: " + "; ".join(reasons) + "."

        if issues:
            summary += " Additional issues detected: " + " | ".join(issues[:5])

        return Explanation(
            top_contributing_factors=top_factors,
            plain_language_summary=summary,
        )

    def shap_breakdown(self, model, feature_names: list, sub_scores: dict) -> dict:
        """Computes SHAP values for a single prediction using TreeExplainer
        (fast, exact for tree ensembles) or fallback KernelExplainer for
        linear/other models."""
        try:
            import shap
            x = np.array([[sub_scores.get(f, 0.0) for f in feature_names]])

            model_type = type(model).__name__
            if "XGB" in model_type or "RandomForest" in model_type or "GradientBoosting" in model_type:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(x)
                values = shap_values[0] if isinstance(shap_values, list) else shap_values[0]
            else:
                explainer = shap.LinearExplainer(model, np.zeros((1, len(feature_names))))
                values = explainer.shap_values(x)[0]

            return {feature_names[i]: round(float(values[i]), 4) for i in range(len(feature_names))}
        except Exception:
            return {}
