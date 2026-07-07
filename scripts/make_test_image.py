"""
Realistic Synthetic Medicine Packaging Generator

Produces demo packaging images (used since real product photography can't
be redistributed here):

  1. sample_genuine.png     : all fields correct, real scannable Code128
                               barcode + QR code, sharp/clear photo.
  2. sample_mistake.png     : visually just as clear/sharp, but with ONE
                               deliberate factual error (manufacturer name
                               misspelled) so the OCR+NLP+registry pipeline
                               can demonstrate catching a real mismatch.
  3. sample_counterfeit.png : multiple red flags + degraded print quality.

Both use PIL for crisp text rendering plus real `python-barcode` (Code128)
and `qrcode` outputs pasted onto the packaging, so pyzbar can genuinely
decode them -- this is not just a visual mockup.
"""

import io
import os

import barcode
from barcode.writer import ImageWriter
import qrcode
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
FONT_BOLD = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")
FONT_REG = os.path.join(FONT_DIR, "DejaVuSans.ttf")

W, H = 1000, 620


def _font(path, size):
    return ImageFont.truetype(path, size)


def _make_barcode(gtin: str) -> Image.Image:
    code128 = barcode.get("code128", gtin, writer=ImageWriter())
    buf = io.BytesIO()
    code128.write(buf, options={"module_height": 10.0, "font_size": 8, "text_distance": 3, "quiet_zone": 2})
    return Image.open(buf).convert("RGB")


def _make_qr(payload: str) -> Image.Image:
    qr = qrcode.QRCode(box_size=6, border=2)
    qr.add_data(payload)
    qr.make(fit=True)
    return qr.make_image(fill_color="black", back_color="white").convert("RGB")


def build_packaging(
    out_path: str,
    brand_name: str = "Calpol",
    generic_name: str = "Paracetamol 500mg Tablets",
    manufacturer: str = "GlaxoSmithKline Pharmaceuticals Ltd",
    batch_number: str = "GSK4521",
    mfg_date: str = "03/2025",
    exp_date: str = "02/2028",
    license_number: str = "MH-MZ-2019-000123",
    mrp: str = "32.00",
    gtin: str = "8901030875021",
    qr_payload: str = "https://verify.pharmashield.ai/check?batch=GSK4521",
    header_color=(24, 74, 148),
    accent_color=(210, 40, 40),
    degrade_quality: bool = False,
):
    img = Image.new("RGB", (W, H), (250, 250, 248))
    draw = ImageDraw.Draw(img)

    # Header band
    draw.rectangle([0, 0, W, 130], fill=header_color)
    draw.text((40, 20), brand_name, font=_font(FONT_BOLD, 56), fill="white")
    draw.text((40, 88), generic_name, font=_font(FONT_REG, 26), fill=(230, 236, 250))

    # Accent strip
    draw.rectangle([0, 130, W, 142], fill=accent_color)

    # Body text block
    y = 175
    line_gap = 38
    fields = [
        ("Manufactured by:", manufacturer),
        ("Batch No:", batch_number),
        ("Mfg. Date:", mfg_date),
        ("Exp. Date:", exp_date),
        ("Lic. No:", license_number),
        ("MRP:", f"Rs. {mrp} (incl. of all taxes)"),
        ("Storage:", "Store below 25C. Protect from light & moisture."),
    ]
    label_font = _font(FONT_BOLD, 22)
    value_font = _font(FONT_REG, 22)
    for label, value in fields:
        draw.text((40, y), label, font=label_font, fill=(30, 30, 30))
        draw.text((260, y), value, font=value_font, fill=(20, 20, 20))
        y += line_gap

    draw.text((40, y + 6), "Each tablet contains: Paracetamol IP 500mg. Excipients q.s.",
              font=_font(FONT_REG, 18), fill=(70, 70, 70))

    # Barcode (bottom-left) + QR (bottom-right) -- both genuinely scannable
    bc_img = _make_barcode(gtin)
    bc_img = bc_img.resize((300, 110))
    img.paste(bc_img, (40, H - 130))

    qr_img = _make_qr(qr_payload)
    qr_size = 110
    qr_img = qr_img.resize((qr_size, qr_size))
    img.paste(qr_img, (W - qr_size - 40, H - 130))
    draw.text((W - qr_size - 40, H - 18), "Scan to verify", font=_font(FONT_REG, 14), fill=(60, 60, 60))

    # Border
    draw.rectangle([0, 0, W - 1, H - 1], outline=(180, 180, 180), width=2)

    if degrade_quality:
        import numpy as np
        import cv2
        arr = np.array(img)
        arr = cv2.GaussianBlur(arr, (3, 3), 0.6)
        noise = np.random.normal(0, 4, arr.shape).astype(np.int16)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype("uint8")
        img = Image.fromarray(arr)

    img.save(out_path, quality=95)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    os.makedirs("static/sample_images", exist_ok=True)

    # 1. GENUINE -- every field correct, real scannable barcode + QR
    build_packaging(
        "static/sample_images/sample_genuine.png",
        manufacturer="GlaxoSmithKline Pharmaceuticals Ltd",
        batch_number="GSK4521",
        mfg_date="03/2025",
        exp_date="02/2028",
        license_number="MH-MZ-2019-000123",
        gtin="8901030875021",
        qr_payload="https://verify.pharmashield.ai/check?batch=GSK4521",
        degrade_quality=False,
    )

    # 2. MISTAKE VERSION : clear/sharp photo, correct manufacturer name,
    #    correct dates, valid-looking barcode/QR , but the batch number's
    #    prefix ("ABC") does not match GSK's known batch series ("GSK"/
    #    "CAL"), a realistic single-field discrepancy the registry-matcher
    #    should catch cleanly (unlike a 1-letter manufacturer typo, which
    #    fuzzy matching may reasonably still accept).
    build_packaging(
        "static/sample_images/sample_mistake.png",
        manufacturer="GlaxoSmithKline Pharmaceuticals Ltd",
        batch_number="ABC4521",   # <-- deliberate mistake: wrong batch prefix
        mfg_date="03/2025",
        exp_date="02/2028",
        license_number="MH-MZ-2019-000123",
        gtin="8901030875021",
        qr_payload="https://verify.pharmashield.ai/check?batch=GSK4521",
        degrade_quality=False,
    )

    # 3. Multi-red-flag counterfeit sample (invalid GTIN, bad batch,
    #    implausible expiry, degraded print quality)
    build_packaging(
        "static/sample_images/sample_counterfeit.png",
        manufacturer="Glaxo Smit Kline Pharma",
        batch_number="XZZ0001",
        mfg_date="03/2025",
        exp_date="02/2045",
        license_number="XX-00-0000-000000",
        gtin="1234567890123",  # invalid GTIN check digit
        qr_payload="not-a-verification-url",
        header_color=(150, 150, 60),
        degrade_quality=True,
    )
