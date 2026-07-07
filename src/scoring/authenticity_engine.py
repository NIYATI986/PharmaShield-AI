"""
Authenticity Scoring Engine

Mathematical Formulation
Rather than a binary Fake/Real label, PharmaShield produces a continuous
Authenticity Score S in [0, 100], which is far more useful operationally
(a pharmacist can triage "suspicious" items for manual review rather than
only seeing a hard binary flag).

The score is a weighted linear combination of eight normalized (0-1)
sub-scores x_i, each representing one verification signal:

    S = 100 * sum_i ( w_i * x_i )      where sum_i w_i = 1

    x_1 = text_match_score          (OCR/NLP vs registry fuzzy match)
    x_2 = batch_validity             (batch number structural + prefix check)
    x_3 = expiry_validity             (date parses, not expired, not re-dated)
    x_4 = manufacturer_trust_score    (manufacturer name fuzzy match)
    x_5 = image_quality_score         (photo sharpness/brightness/contrast)
    x_6 = packaging_color_similarity  (dominant color match vs registry)
    x_7 = logo_seal_integrity         (ORB logo similarity + tamper score)
    x_8 = barcode_qr_validity         (GTIN/QR structural + presence check)

Weights w_i (config/config.yaml) are chosen by domain judgement here (text
verification signals weighted highest since they are the most direct
counterfeit indicators), but in a production system they would be *learned*
by fitting a logistic-regression / gradient-boosted model on labelled
genuine/counterfeit examples and using the model's feature importances or
calibrated coefficients as the weights (see src/ml/train_model.py -- the
ML classifier's `predict_proba` output is blended with this rule-based score
below for the final probability).

Calibration: the raw weighted sum is passed through a mild sigmoid-style
squashing around the "suspicious" boundary (50) so that scores don't cluster
unrealistically near the extremes -- this mirrors Platt scaling used to
calibrate ML classifier outputs into well-behaved probabilities.

Score interpretation bands (config.yaml `thresholds`):
    85-100  -> Genuine
    70-84   -> Probably Genuine
    50-69   -> Suspicious
    30-49   -> High Risk
    0-29    -> Counterfeit
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AuthenticityReport:
    authenticity_score: float
    verdict: str
    confidence: float
    sub_scores: dict
    ml_counterfeit_probability: float = None
    issues: list = field(default_factory=list)


class AuthenticityScoringEngine:
    def __init__(self, weights: dict, thresholds: dict):
        self.weights = weights
        self.thresholds = thresholds
        # sanity check weights sum close to 1.0
        total = sum(weights.values())
        if abs(total - 1.0) > 0.02:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total}")

    def _calibrate(self, raw_score_0_100: float) -> float:
        """
        Mild logistic recentering around 50 to avoid overconfident scores
        clustering at 0 or 100 purely from linear combination artifacts.
        Equivalent to Platt scaling: sigma(x) = 1 / (1 + e^{-k(x - x0)})
        """
        x = raw_score_0_100
        k = 0.045   # steepness
        x0 = 50.0   # midpoint
        squashed = 1 / (1 + np.exp(-k * (x - x0)))
        return float(np.clip(squashed * 100, 0, 100))

    def compute(self, sub_scores: dict, ml_counterfeit_probability: float = None,
                issues: list = None) -> AuthenticityReport:
        """
        Args:
            sub_scores: dict with keys matching self.weights, each a float 0-1.
            ml_counterfeit_probability: optional output from the trained
                ML classifier (0-1, probability the item is counterfeit).
                Blended 50/50 with the rule-based score when available.
            issues: list of human-readable flags collected upstream
                (from registry_matcher, barcode_qr, entity extraction, etc.)
        """
        raw = sum(self.weights[k] * sub_scores.get(k, 0.0) for k in self.weights) * 100
        rule_based_score = self._calibrate(raw)

        if ml_counterfeit_probability is not None:
            ml_score = (1 - ml_counterfeit_probability) * 100
            final_score = 0.5 * rule_based_score + 0.5 * ml_score
        else:
            final_score = rule_based_score

        verdict = self._verdict(final_score)
        confidence = self._confidence(sub_scores, issues or [])

        return AuthenticityReport(
            authenticity_score=round(final_score, 2),
            verdict=verdict,
            confidence=round(confidence, 2),
            sub_scores=sub_scores,
            ml_counterfeit_probability=ml_counterfeit_probability,
            issues=issues or [],
        )

    def _verdict(self, score: float) -> str:
        t = self.thresholds
        if score >= t["genuine"]:
            return "Genuine"
        elif score >= t["probably_genuine"]:
            return "Probably Genuine"
        elif score >= t["suspicious"]:
            return "Suspicious"
        elif score >= t["high_risk"]:
            return "High Risk"
        return "Counterfeit"

    def _confidence(self, sub_scores: dict, issues: list) -> float:
        """
        Confidence is distinct from the authenticity score itself: it
        reflects how *reliable* the verdict is, based on data completeness.
        E.g. if image quality is poor, we may still compute a score but
        should flag lower confidence in that score's accuracy.
        """
        image_quality = sub_scores.get("image_quality_score", 0.5)
        completeness_penalty = min(len(issues) * 0.03, 0.3)
        base_confidence = 0.6 + 0.4 * image_quality
        return float(np.clip((base_confidence - completeness_penalty) * 100, 30, 99))
