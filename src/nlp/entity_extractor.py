"""
NLP Entity Extraction & Text Verification

Theory
Once OCR produces raw noisy text, we need to pull out *structured* fields:
medicine name, manufacturer, batch number, mfg/expiry dates, composition,
license number. Two complementary techniques are used:

1. Rule-based NER via regular expressions. Batch numbers, dates, and license
   numbers follow fairly regular lexical patterns in Indian pharma packaging
   (e.g. "B.No: ABC1234", "MFG: 03/2024", "EXP: 02/2026", "Lic No: MH-..."),
   so hand-written regex patterns give high precision with zero training
   data required. This is what Phase 9 calls "rule-based NER" -- a
   perfectly valid production technique for highly structured text, and
   much cheaper than a transformer for this sub-task.

2. Fuzzy string matching (Levenshtein-distance based) via `fuzzywuzzy` to
   compare extracted medicine/manufacturer names against the official
   registry, which tolerates OCR noise and spelling variations
   ("Paracetmol" vs "Paracetamol").

   Levenshtein distance L(a,b) is the minimum number of single-character
   insertions, deletions, or substitutions needed to transform string a into
   string b. Similarity ratio = 1 - L(a,b) / max(len(a), len(b)), scaled to
   0-100 by fuzzywuzzy.

Production upgrade path: replace/augment the regex layer with a fine-tuned
BERT/DistilBERT token-classification head (standard BIO-tagging NER) trained
on a few hundred manually labelled packaging OCR transcripts once available,
and use Sentence-Transformers (e.g. all-MiniLM-L6-v2) embeddings + cosine
similarity for semantic (not just lexical) name matching -- this would catch
brand aliases that fuzzy string matching alone would miss.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime

from fuzzywuzzy import fuzz


@dataclass
class ExtractedEntities:
    batch_number: str = None
    manufacturing_date: str = None
    expiry_date: str = None
    license_number: str = None
    mrp: str = None
    possible_medicine_names: list = field(default_factory=list)
    raw_text: str = ""


class EntityExtractor:
    # Regex patterns tuned to common Indian pharma packaging conventions.
    PATTERNS = {
        "batch_number": r"(?:B\.?\s*No\.?|Batch\s*No\.?|Batch)[:\s]*([A-Z0-9\-]{3,15})",
        "manufacturing_date": r"(?:MFG|Mfg\.?\s*Date|Manufactured)[:\s]*([0-1]?[0-9][/\-.][0-9]{2,4})",
        "expiry_date": r"(?:EXP|Exp\.?\s*Date|Expiry)[:\s]*([0-1]?[0-9][/\-.][0-9]{2,4})",
        "license_number": r"(?:Lic\.?\s*No\.?|License\s*No\.?)[:\s]*([A-Z0-9\-]{5,20})",
        "mrp": r"(?:MRP)[:\s.]*(?:Rs\.?|₹)?\s*([0-9]+(?:\.[0-9]{1,2})?)",
    }

    def extract(self, text: str) -> ExtractedEntities:
        entities = ExtractedEntities(raw_text=text)
        for field_name, pattern in self.PATTERNS.items():
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                setattr(entities, field_name, match.group(1).strip())

        entities.possible_medicine_names = self._candidate_names(text)
        return entities

    @staticmethod
    def _candidate_names(text: str) -> list:
        """Extract capitalized word sequences of length 1-3 as medicine-name
        candidates (a simple, explainable stand-in for a trained NER
        model's MEDICINE entity span)."""
        candidates = re.findall(r"\b([A-Z][a-zA-Z]{2,}(?:\s[A-Z][a-zA-Z]{2,}){0,2})\b", text)
        # Dedup while preserving order
        seen = set()
        out = []
        for c in candidates:
            if c.lower() not in seen:
                seen.add(c.lower())
                out.append(c)
        return out[:10]

    @staticmethod
    def fuzzy_match_score(extracted: str, official: str) -> float:
        """Returns a 0-1 normalized fuzzy match ratio between two strings."""
        if not extracted or not official:
            return 0.0
        return fuzz.token_sort_ratio(extracted.lower(), official.lower()) / 100.0

    @staticmethod
    def parse_date(date_str: str):
        """Attempts several common date formats found on packaging."""
        if not date_str:
            return None
        formats = ["%m/%Y", "%m-%Y", "%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%m/%y", "%m-%y"]
        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        return None

    def validate_expiry(self, expiry_str: str, reference_date: datetime = None) -> dict:
        """
        Checks:
          - Is the expiry date parseable?
          - Is it in the future (i.e. product not expired)?
          - Is it implausibly far in the future (>10 years), which is a
            common counterfeit red flag (fraudulent re-dating)?
        """
        reference_date = reference_date or datetime.now()
        parsed = self.parse_date(expiry_str)
        if parsed is None:
            return {"valid_format": False, "expired": None, "suspicious_far_future": None}

        years_ahead = (parsed - reference_date).days / 365.25
        return {
            "valid_format": True,
            "expired": parsed < reference_date,
            "suspicious_far_future": years_ahead > 10,
            "parsed_date": parsed.strftime("%Y-%m-%d"),
        }

    def validate_batch(self, batch_number: str, valid_prefixes: list) -> dict:
        """Checks whether the batch number's alphabetic prefix matches one
        of the manufacturer's known valid prefixes in the registry."""
        if not batch_number:
            return {"present": False, "prefix_valid": False}
        prefix_match = any(batch_number.upper().startswith(p.upper()) for p in (valid_prefixes or []))
        # Structural sanity check: real batch numbers are typically 5-12
        # alphanumeric characters with at least one letter and one digit.
        structurally_valid = bool(re.match(r"^[A-Z]{2,4}[0-9]{2,8}$", batch_number.upper()))
        return {"present": True, "prefix_valid": prefix_match, "structurally_valid": structurally_valid}
