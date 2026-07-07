"""
Authenticity Report Generator

Generates a professional PDF report using ReportLab's Platypus layer
(flowable document model), containing: medicine details, authenticity
score, verdict, extracted text, detected issues, confidence, barcode/QR
status, and the plain-language explanation -- suitable for handing to a
pharmacist, hospital procurement officer, or customs/regulatory inspector
as documented evidence.
"""

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                 TableStyle)

VERDICT_COLORS = {
    "Genuine": colors.HexColor("#0F9D58"),
    "Probably Genuine": colors.HexColor("#4CAF50"),
    "Suspicious": colors.HexColor("#F9A825"),
    "High Risk": colors.HexColor("#EF6C00"),
    "Counterfeit": colors.HexColor("#C62828"),
}


def generate_report(report_data: dict) -> bytes:
    """
    Args:
        report_data: dict with keys:
            medicine_name, manufacturer, authenticity_score, verdict,
            confidence, extracted_text, sub_scores (dict), issues (list),
            explanation (str), barcode_status (str), qr_status (str),
            batch_number, expiry_date
    Returns:
        PDF file bytes.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], textColor=colors.HexColor("#1A237E"))
    heading_style = ParagraphStyle("HeadingCustom", parent=styles["Heading2"], textColor=colors.HexColor("#283593"),
                                    spaceBefore=14, spaceAfter=6)
    normal = styles["Normal"]

    story = []
    story.append(Paragraph("PharmaShield AI &mdash; Drug Authenticity Report", title_style))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", normal))
    story.append(Spacer(1, 12))

    verdict = report_data.get("verdict", "Unknown")
    verdict_color = VERDICT_COLORS.get(verdict, colors.grey)

    score_table_data = [
        ["Authenticity Score", f"{report_data.get('authenticity_score', 0)} / 100"],
        ["Verdict", verdict],
        ["Confidence", f"{report_data.get('confidence', 0)}%"],
        ["Medicine Name (best match)", report_data.get("medicine_name", "Not confidently identified")],
        ["Manufacturer", report_data.get("manufacturer", "Not confidently identified")],
        ["Batch Number", report_data.get("batch_number") or "Not detected"],
        ["Expiry Date", report_data.get("expiry_date") or "Not detected"],
        ["Barcode/QR Status", report_data.get("barcode_status", "Not analyzed")],
    ]
    t = Table(score_table_data, colWidths=[6.5 * cm, 9 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EAF6")),
        ("BACKGROUND", (1, 1), (1, 1), verdict_color),
        ("TEXTCOLOR", (1, 1), (1, 1), colors.white),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Verification Signal Breakdown", heading_style))
    sub_scores = report_data.get("sub_scores", {})
    sub_rows = [["Signal", "Score (0-1)"]]
    for k, v in sub_scores.items():
        sub_rows.append([k.replace("_", " ").title(), f"{v:.2f}"])
    sub_table = Table(sub_rows, colWidths=[9 * cm, 6.5 * cm])
    sub_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3949AB")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F5F5")]),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
    ]))
    story.append(sub_table)
    story.append(Spacer(1, 14))

    story.append(Paragraph("AI Explanation", heading_style))
    story.append(Paragraph(report_data.get("explanation", "No explanation available."), normal))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Detected Issues", heading_style))
    issues = report_data.get("issues", [])
    if issues:
        for issue in issues:
            story.append(Paragraph(f"&bull; {issue}", normal))
    else:
        story.append(Paragraph("No issues detected.", normal))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Extracted OCR Text", heading_style))
    extracted = report_data.get("extracted_text", "")[:1500] or "No text extracted."
    story.append(Paragraph(extracted, ParagraphStyle("mono", parent=normal, fontName="Courier", fontSize=8)))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Suggested Action", heading_style))
    suggestions = {
        "Genuine": "No action required. Product verified against official registry records.",
        "Probably Genuine": "Low risk. Routine acceptance recommended; retain this report for records.",
        "Suspicious": "Manual review recommended. Cross-check with manufacturer before dispensing/selling.",
        "High Risk": "Quarantine product. Do not dispense. Escalate to procurement/quality team for investigation.",
        "Counterfeit": "Do NOT dispense or sell. Quarantine immediately and report to the drug regulatory authority.",
    }
    story.append(Paragraph(suggestions.get(verdict, "Review manually."), normal))
    story.append(Spacer(1, 16))

    story.append(Paragraph(
        "Disclaimer: This report is generated by an AI-assisted screening tool for triage purposes. "
        "It does not replace official laboratory testing or regulatory determination of drug authenticity.",
        ParagraphStyle("disclaimer", parent=normal, fontSize=8, textColor=colors.grey),
    ))

    doc.build(story)
    buf.seek(0)
    return buf.read()
