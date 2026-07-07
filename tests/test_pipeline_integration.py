import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import pytest

from src.pipeline import PharmaShieldPipeline

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "static", "sample_images")


@pytest.fixture(scope="module")
def pipeline():
    return PharmaShieldPipeline()


def test_pipeline_runs_end_to_end_on_genuine_sample(pipeline):
    img = cv2.imread(os.path.join(SAMPLE_DIR, "sample_genuine.png"))
    assert img is not None, "Sample image missing -- run scripts/make_test_image.py first"
    result = pipeline.analyze(img)
    assert "authenticity_score" in result
    assert 0 <= result["authenticity_score"] <= 100
    assert result["verdict"] in ("Genuine", "Probably Genuine", "Suspicious", "High Risk", "Counterfeit")


def test_pipeline_scores_counterfeit_lower_than_genuine(pipeline):
    genuine_img = cv2.imread(os.path.join(SAMPLE_DIR, "sample_genuine.png"))
    fake_img = cv2.imread(os.path.join(SAMPLE_DIR, "sample_counterfeit.png"))

    genuine_result = pipeline.analyze(genuine_img)
    fake_result = pipeline.analyze(fake_img)

    assert genuine_result["authenticity_score"] > fake_result["authenticity_score"]


def test_pipeline_returns_explanation_and_issues(pipeline):
    img = cv2.imread(os.path.join(SAMPLE_DIR, "sample_counterfeit.png"))
    result = pipeline.analyze(img)
    assert isinstance(result["explanation"], str) and len(result["explanation"]) > 0
    assert isinstance(result["issues"], list)
