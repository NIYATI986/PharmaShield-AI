import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "static", "sample_images")


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_registry_endpoint_returns_records():
    resp = client.get("/api/v1/registry")
    assert resp.status_code == 200
    assert len(resp.json()["records"]) > 0


def test_analyze_endpoint_with_sample_image():
    path = os.path.join(SAMPLE_DIR, "sample_genuine.png")
    with open(path, "rb") as f:
        resp = client.post("/api/v1/analyze", files={"packaging_image": ("sample.png", f, "image/png")})
    assert resp.status_code == 200
    data = resp.json()
    assert "authenticity_score" in data
    assert "verdict" in data


def test_analyze_endpoint_rejects_invalid_file():
    resp = client.post("/api/v1/analyze", files={"packaging_image": ("bad.txt", b"not an image", "text/plain")})
    assert resp.status_code == 400


def test_report_endpoint_generates_pdf():
    analysis_result = {
        "medicine_name": "Paracetamol", "manufacturer": "GSK", "authenticity_score": 80.0,
        "verdict": "Probably Genuine", "confidence": 90.0, "extracted_text": "sample text",
        "sub_scores": {"text_match_score": 0.9}, "issues": [], "explanation": "Looks fine.",
        "barcode_result": {"codes_found": 1}, "batch_number": "GSK123", "expiry_date": "02/2028",
    }
    resp = client.post("/api/v1/report", json={"analysis_result": analysis_result})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert len(resp.content) > 500
