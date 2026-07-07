import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.nlp.entity_extractor import EntityExtractor


def test_batch_number_extraction():
    extractor = EntityExtractor()
    text = "Paracetamol 500mg B.No: GSK4521 MFG: 03/2025 EXP: 02/2028"
    entities = extractor.extract(text)
    assert entities.batch_number == "GSK4521"


def test_expiry_extraction():
    extractor = EntityExtractor()
    text = "EXP: 02/2028"
    entities = extractor.extract(text)
    assert entities.expiry_date == "02/2028"


def test_expired_product_detected():
    extractor = EntityExtractor()
    result = extractor.validate_expiry("01/2020")
    assert result["valid_format"] is True
    assert result["expired"] is True


def test_far_future_expiry_flagged_suspicious():
    extractor = EntityExtractor()
    result = extractor.validate_expiry("01/2045")
    assert result["suspicious_far_future"] is True


def test_fuzzy_match_handles_ocr_noise():
    extractor = EntityExtractor()
    score = extractor.fuzzy_match_score("Paracetmol", "Paracetamol")
    assert score > 0.8


def test_batch_prefix_validation():
    extractor = EntityExtractor()
    result = extractor.validate_batch("GSK4521", ["GSK", "CAL"])
    assert result["prefix_valid"] is True

    result_invalid = extractor.validate_batch("XZZ0001", ["GSK", "CAL"])
    assert result_invalid["prefix_valid"] is False
