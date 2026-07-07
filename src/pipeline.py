"""
PharmaShield AI -- Main Pipeline Orchestrator

Wires together every stage: preprocessing -> OCR -> NLP/registry
verification -> CV features -> barcode/QR -> feature vector assembly ->
ML classifier -> authenticity scoring -> explainability -> report data.

This is the single entry point used by both the FastAPI backend and the
Streamlit frontend, so business logic lives in exactly one place.
"""

import numpy as np

from src.cv.image_features import VisionFeatureExtractor
from src.explainability.explainer import Explainer
from src.ml.model import CounterfeitClassifier
from src.ocr.ocr_engine import OCREngine
from src.preprocessing.image_processor import ImageProcessor
from src.scoring.authenticity_engine import AuthenticityScoringEngine
from src.utils.config_loader import load_config, resolve_path
from src.utils.logger import get_logger
from src.verification.barcode_qr import BarcodeQRVerifier
from src.verification.registry_matcher import RegistryMatcher

logger = get_logger(__name__)


class PharmaShieldPipeline:
    def __init__(self):
        self.config = load_config()

        self.image_processor = ImageProcessor()
        self.vision_extractor = VisionFeatureExtractor()
        self.ocr_engine = OCREngine(
            lang=self.config["ocr"]["language"],
            min_confidence=self.config["ocr"]["min_confidence"],
        )
        self.registry_matcher = RegistryMatcher(resolve_path(self.config["paths"]["drug_registry"]))
        self.barcode_verifier = BarcodeQRVerifier()
        self.scoring_engine = AuthenticityScoringEngine(
            weights=self.config["scoring"]["weights"],
            thresholds=self.config["scoring"]["thresholds"],
        )
        self.classifier = CounterfeitClassifier(
            model_path=resolve_path(self.config["paths"]["model_file"]),
            feature_names_path=resolve_path(self.config["paths"]["model_file"]).replace(
                "counterfeit_classifier.pkl", "feature_names.pkl"
            ),
        )
        self.explainer = Explainer()
        logger.info("PharmaShieldPipeline initialized. ML classifier available: %s", self.classifier.is_available)

    def analyze(self, packaging_image: np.ndarray, pill_image: np.ndarray = None) -> dict:
        """
        Full analysis of a medicine packaging image (and optionally a pill
        image) end to end. Returns a dict ready to feed the UI and the PDF
        report generator.
        """
        logger.info("Starting analysis pipeline...")

        #  1. Preprocessing 
        clean_image = self.image_processor.preprocess(packaging_image)
        ocr_ready_image = self.image_processor.preprocess_for_ocr(packaging_image)
        quality_report = self.image_processor.assess_quality(packaging_image)

        #  2. OCR 
        ocr_result = self.ocr_engine.extract(ocr_ready_image)
        low_conf_words = self.ocr_engine.low_confidence_words(ocr_result)

        #  3. NLP + Registry Verification 
        verification = self.registry_matcher.verify(ocr_result.full_text)
        record = verification.best_match

        #  4. Computer Vision features 
        expected_colors = record.get("packaging_colors", []) if record else []
        vision_features = self.vision_extractor.extract_all(clean_image, expected_colors=expected_colors)

        #  5. Barcode / QR 
        barcode_result = self.barcode_verifier.analyze(packaging_image)

        #  6. Assemble feature vector for scoring + ML 
        batch_field = verification.field_matches.get("batch", {})
        expiry_field = verification.field_matches.get("expiry", {})

        batch_validity = 1.0 if batch_field.get("prefix_valid") and batch_field.get("structurally_valid") else (
            0.4 if batch_field.get("present") else 0.05
        )
        if expiry_field.get("valid_format") is False:
            expiry_validity = 0.1
        elif expiry_field.get("expired"):
            expiry_validity = 0.05
        elif expiry_field.get("suspicious_far_future"):
            expiry_validity = 0.3
        else:
            expiry_validity = 0.95

        sub_scores = {
            "text_match_score": verification.match_confidence,
            "batch_validity": batch_validity,
            "expiry_validity": expiry_validity,
            "manufacturer_trust": verification.manufacturer_trust_score,
            "image_quality_score": quality_report.quality_score_0_100 / 100.0,
            "packaging_similarity": vision_features.color_similarity,
            "logo_seal_integrity": (vision_features.logo_similarity + (1 - vision_features.tamper_suspicion)) / 2,
            "barcode_qr_validity": barcode_result.barcode_qr_validity_score,
        }

        #    7. ML classifier 
        ml_prob = self.classifier.predict_counterfeit_probability(sub_scores) if self.classifier.is_available else None

        #    8. Collect issues 
        issues = list(verification.issues)
        if low_conf_words:
            issues.append(f"{len(low_conf_words)} word(s) had low OCR confidence and may be misread.")
        if barcode_result.codes_found == 0:
            issues.append("No scannable barcode/QR code detected on packaging.")
        if quality_report.quality_score_0_100 < 40:
            issues.append("Uploaded image quality is low -- consider re-uploading a clearer photo.")

        #  9. Authenticity scoring 
        auth_report = self.scoring_engine.compute(sub_scores, ml_counterfeit_probability=ml_prob, issues=issues)

        #  10. Explainability 
        explanation = self.explainer.explain(sub_scores, issues)
        shap_values = {}
        if self.classifier.is_available:
            shap_values = self.explainer.shap_breakdown(
                self.classifier.model, self.classifier.feature_names, sub_scores
            )

        return {
            "medicine_name": record["medicine_name"] if record else None,
            "brand_name": record["brand_name"] if record else None,
            "manufacturer": record["manufacturer"] if record else None,
            "authenticity_score": auth_report.authenticity_score,
            "verdict": auth_report.verdict,
            "confidence": auth_report.confidence,
            "sub_scores": sub_scores,
            "ml_counterfeit_probability": ml_prob,
            "issues": auth_report.issues,
            "explanation": explanation.plain_language_summary,
            "top_contributing_factors": explanation.top_contributing_factors,
            "shap_values": shap_values,
            "extracted_text": ocr_result.full_text,
            "ocr_confidence": ocr_result.mean_confidence,
            "image_quality": quality_report.__dict__,
            "vision_features": vision_features.__dict__,
            "barcode_result": barcode_result.__dict__,
            "batch_number": verification.field_matches.get("extracted_entities", {}).get("batch_number"),
            "expiry_date": verification.field_matches.get("extracted_entities", {}).get("expiry_date"),
            "manufacturing_date": verification.field_matches.get("extracted_entities", {}).get("manufacturing_date"),
            "license_number": verification.field_matches.get("extracted_entities", {}).get("license_number"),
        }
