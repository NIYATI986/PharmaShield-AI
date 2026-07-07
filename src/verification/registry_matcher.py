"""
Registry Matcher
================

Compares extracted OCR/NLP entities against the official drug registry
(data/drug_registry.json -- a stand-in for a real CDSCO/WHO/OpenFDA
integration) and produces per-field verification results plus a single
`text_match_score` that feeds the authenticity scoring engine.
"""

import json
from dataclasses import dataclass, field

from src.nlp.entity_extractor import EntityExtractor


@dataclass
class VerificationResult:
    best_match: dict = None
    match_confidence: float = 0.0
    manufacturer_match: bool = False
    manufacturer_trust_score: float = 0.0
    composition_match_score: float = 0.0
    field_matches: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)


class RegistryMatcher:
    def __init__(self, registry_path: str):
        with open(registry_path, "r") as f:
            self.registry = json.load(f)["records"]
        self.extractor = EntityExtractor()

    def find_best_match(self, candidate_names: list) -> dict:
        """Fuzzy-matches candidate name strings from OCR against every
        registry record's brand_name and medicine_name, returning the
        highest-scoring record."""
        best_record, best_score = None, 0.0
        for record in self.registry:
            for candidate in candidate_names:
                score_brand = self.extractor.fuzzy_match_score(candidate, record["brand_name"])
                score_generic = self.extractor.fuzzy_match_score(candidate, record["medicine_name"])
                score = max(score_brand, score_generic)
                if score > best_score:
                    best_score, best_record = score, record
        return best_record, best_score

    def verify(self, ocr_text: str, extracted_manufacturer: str = None) -> VerificationResult:
        entities = self.extractor.extract(ocr_text)
        result = VerificationResult()

        record, score = self.find_best_match(entities.possible_medicine_names)
        result.best_match = record
        result.match_confidence = round(score, 3)

        if record is None or score < 0.4:
            result.issues.append("No confident match found in the official drug registry.")
            return result

        # Manufacturer check
        manufacturer_candidates = entities.possible_medicine_names + ([extracted_manufacturer] if extracted_manufacturer else [])
        best_mfg_score = max(
            (self.extractor.fuzzy_match_score(c, record["manufacturer"]) for c in manufacturer_candidates),
            default=0.0,
        )
        result.manufacturer_match = best_mfg_score > 0.55
        result.manufacturer_trust_score = round(best_mfg_score, 3)
        if not result.manufacturer_match:
            result.issues.append(
                f"Manufacturer text on packaging does not confidently match registered manufacturer "
                f"'{record['manufacturer']}'."
            )

        # Composition/dosage rough presence check
        comp_score = self.extractor.fuzzy_match_score(ocr_text, record["composition"])
        result.composition_match_score = round(comp_score, 3)
        if comp_score < 0.3:
            result.issues.append("Composition/dosage text could not be confidently verified.")

        # Batch validation
        batch_check = self.extractor.validate_batch(entities.batch_number, record.get("valid_batch_prefixes", []))
        result.field_matches["batch"] = batch_check
        if entities.batch_number and not batch_check.get("prefix_valid"):
            result.issues.append(f"Batch number '{entities.batch_number}' prefix does not match manufacturer's known series.")
        if not entities.batch_number:
            result.issues.append("Batch number could not be read/extracted from packaging.")

        # Expiry validation
        expiry_check = self.extractor.validate_expiry(entities.expiry_date)
        result.field_matches["expiry"] = expiry_check
        if expiry_check.get("valid_format") is False:
            result.issues.append("Expiry date could not be parsed -- illegible or non-standard format.")
        elif expiry_check.get("expired"):
            result.issues.append("Product expiry date has already passed.")
        elif expiry_check.get("suspicious_far_future"):
            result.issues.append("Expiry date is implausibly far in the future (possible re-dating fraud).")

        result.field_matches["license_number"] = {
            "extracted": entities.license_number,
            "expected": record["license_number"],
            "match": self.extractor.fuzzy_match_score(entities.license_number or "", record["license_number"]) > 0.8,
        }
        if entities.license_number and not result.field_matches["license_number"]["match"]:
            result.issues.append("Manufacturing license number does not match official records.")

        result.field_matches["extracted_entities"] = entities.__dict__

        return result
