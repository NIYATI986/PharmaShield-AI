import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from src.scoring.authenticity_engine import AuthenticityScoringEngine

WEIGHTS = {
    "text_match_score": 0.22, "batch_validity": 0.13, "expiry_validity": 0.10,
    "manufacturer_trust": 0.15, "image_quality_score": 0.08, "packaging_similarity": 0.12,
    "logo_seal_integrity": 0.10, "barcode_qr_validity": 0.10,
}
THRESHOLDS = {"genuine": 85, "probably_genuine": 70, "suspicious": 50, "high_risk": 30}


def make_engine():
    return AuthenticityScoringEngine(weights=WEIGHTS, thresholds=THRESHOLDS)


def test_weights_must_sum_to_one():
    bad_weights = dict(WEIGHTS)
    bad_weights["text_match_score"] = 0.99
    with pytest.raises(ValueError):
        AuthenticityScoringEngine(weights=bad_weights, thresholds=THRESHOLDS)


def test_all_high_scores_yield_genuine_verdict():
    engine = make_engine()
    sub_scores = {k: 0.97 for k in WEIGHTS}
    report = engine.compute(sub_scores)
    assert report.verdict in ("Genuine", "Probably Genuine")
    assert report.authenticity_score > 70


def test_all_low_scores_yield_counterfeit_verdict():
    engine = make_engine()
    sub_scores = {k: 0.05 for k in WEIGHTS}
    report = engine.compute(sub_scores)
    assert report.verdict in ("Counterfeit", "High Risk")
    assert report.authenticity_score < 50


def test_ml_probability_blends_into_final_score():
    engine = make_engine()
    sub_scores = {k: 0.9 for k in WEIGHTS}
    report_no_ml = engine.compute(sub_scores)
    report_with_bad_ml = engine.compute(sub_scores, ml_counterfeit_probability=0.95)
    # A high ML counterfeit probability should pull the blended score down
    assert report_with_bad_ml.authenticity_score < report_no_ml.authenticity_score


def test_confidence_bounded_between_30_and_99():
    engine = make_engine()
    sub_scores = {k: 0.5 for k in WEIGHTS}
    report = engine.compute(sub_scores, issues=["a", "b", "c"])
    assert 30 <= report.confidence <= 99
