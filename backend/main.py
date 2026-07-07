"""
PharmaShield AI -- FastAPI Backend

Production-style REST API exposing the analysis pipeline. Run with:

    uvicorn backend.main:app --reload --port 8000

Endpoints:
    GET  /health                    -> liveness check
    GET  /api/v1/registry           -> list registered medicines (demo DB)
    POST /api/v1/analyze            -> upload packaging (+ optional pill) image, get full analysis
    POST /api/v1/report             -> generate a PDF report from a prior analysis result
"""

import io
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.pipeline import PharmaShieldPipeline
from src.reports.report_generator import generate_report
from src.utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="PharmaShield AI API",
    description="Intelligent Fake Medicine Detection and Drug Authenticity Verification System",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = PharmaShieldPipeline()


class ReportRequest(BaseModel):
    analysis_result: dict


def _read_upload_to_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image. Please upload a valid JPG/PNG.")
    return img


@app.get("/health")
def health():
    return {"status": "ok", "ml_model_loaded": pipeline.classifier.is_available}


@app.get("/api/v1/registry")
def get_registry():
    return {"records": pipeline.registry_matcher.registry}


@app.post("/api/v1/analyze")
async def analyze(
    packaging_image: UploadFile = File(...),
    pill_image: UploadFile = File(None),
):
    logger.info("Received analyze request: packaging=%s pill=%s", packaging_image.filename,
                pill_image.filename if pill_image else None)

    packaging_bytes = await packaging_image.read()
    packaging_img = _read_upload_to_image(packaging_bytes)

    pill_img = None
    if pill_image is not None:
        pill_bytes = await pill_image.read()
        if pill_bytes:
            pill_img = _read_upload_to_image(pill_bytes)

    try:
        result = pipeline.analyze(packaging_img, pill_img)
    except Exception as e:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    return result


@app.post("/api/v1/report")
def report(req: ReportRequest):
    data = req.analysis_result
    pdf_bytes = generate_report({
        "medicine_name": data.get("medicine_name"),
        "manufacturer": data.get("manufacturer"),
        "authenticity_score": data.get("authenticity_score"),
        "verdict": data.get("verdict"),
        "confidence": data.get("confidence"),
        "extracted_text": data.get("extracted_text", ""),
        "sub_scores": data.get("sub_scores", {}),
        "issues": data.get("issues", []),
        "explanation": data.get("explanation", ""),
        "barcode_status": f"{data.get('barcode_result', {}).get('codes_found', 0)} code(s) found",
        "batch_number": data.get("batch_number"),
        "expiry_date": data.get("expiry_date"),
    })
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=pharmashield_report.pdf"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
