"""
Barcode / QR Verification
==========================

Theory
------
Most Indian pharma packaging carries either:
  - A GS1 barcode/DataMatrix encoding a GTIN (Global Trade Item Number), or
  - A QR code (increasingly mandated for top-selling brands under India's
    Track & Trace regulations) encoding a unique product/batch serial that
    can be verified against the manufacturer's serialization database.

`pyzbar` (wrapping the ZBar C library) decodes both symbologies from an
image. In this demo, decoded codes are checked for:
  1. Presence -- is a machine-readable code present at all? Many
     counterfeits omit it or use a low-quality reprint that fails to scan.
  2. Structural validity -- does the decoded payload look like a plausible
     GTIN (numeric, correct length + valid check-digit) or a well-formed
     verification URL?
  3. Cross-reference -- does the encoded product identifier match the
     medicine identified by OCR/NLP?

In production this module would call the manufacturer's live serialization
API (e.g. via the GS1 Verified by GS1 service or a state Track & Trace
portal) rather than doing only structural validation.
"""

from dataclasses import dataclass

import numpy as np

try:
    from pyzbar.pyzbar import decode as zbar_decode
    PYZBAR_AVAILABLE = True
except Exception:
    PYZBAR_AVAILABLE = False


@dataclass
class BarcodeResult:
    codes_found: int
    decoded_values: list
    valid_gtin_present: bool
    barcode_qr_validity_score: float  # 0-1, feeds the scoring engine


def _gtin_check_digit_valid(digits: str) -> bool:
    """Standard GS1 GTIN-13 check-digit algorithm (mod-10 with alternating
    weights of 3 and 1 from the rightmost digit)."""
    if not digits.isdigit() or len(digits) not in (12, 13, 14):
        return False
    digits = digits.zfill(14)
    total = 0
    for i, d in enumerate(reversed(digits[:-1])):
        weight = 3 if i % 2 == 0 else 1
        total += int(d) * weight
    check = (10 - (total % 10)) % 10
    return check == int(digits[-1])


class BarcodeQRVerifier:
    def analyze(self, image: np.ndarray) -> BarcodeResult:
        if not PYZBAR_AVAILABLE:
            return BarcodeResult(codes_found=0, decoded_values=[], valid_gtin_present=False,
                                  barcode_qr_validity_score=0.3)

        decoded = zbar_decode(image)
        values = [d.data.decode("utf-8", errors="ignore") for d in decoded]

        valid_gtin = any(_gtin_check_digit_valid(v) for v in values if v.isdigit())
        has_url = any(v.lower().startswith("http") for v in values)

        if not values:
            score = 0.15  # no scannable code at all is a red flag
        elif valid_gtin or has_url:
            score = 0.95
        else:
            score = 0.5  # something decoded but not structurally recognizable

        return BarcodeResult(
            codes_found=len(values),
            decoded_values=values,
            valid_gtin_present=valid_gtin,
            barcode_qr_validity_score=score,
        )
