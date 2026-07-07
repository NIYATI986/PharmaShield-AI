# 🛡️ PharmaShield AI
### Intelligent Fake Medicine Detection and Drug Authenticity Verification System

PharmaShield AI is a multimodal AI system (Computer Vision + OCR + NLP + Machine Learning) that
verifies medicine packaging authenticity, computes a calibrated **0–100 Authenticity Score**, explains
*why* a product looks suspicious, and generates a professional PDF report — the kind of tool a
pharmacy, hospital, customs department, or drug regulator could plausibly deploy.

>  **Scope note:** This is a research/portfolio-grade reference implementation. It uses a small mock
> drug registry and a synthetic training dataset (see [`docs/THEORY.md`](docs/THEORY.md) for why, and
> how to swap in real data). It is **not** connected to a live government drug database and must not be
> used for real-world authenticity decisions without proper regulatory-grade validation.

---

## 1. What it does

| Capability | How |
|---|---|
| Extract text from packaging | Tesseract OCR (`src/ocr`) |
| Verify Batch Number, Mfg/Expiry Dates, License No. | Regex NER + rule validation (`src/nlp`) |
| Compare text to official records | Fuzzy (Levenshtein) matching vs registry (`src/verification`) |
| Detect packaging/logo inconsistency | Color histograms + ORB keypoint matching (`src/cv`) |
| Detect possible tampering | Block-variance forensic heuristic (`src/cv`) |
| Verify barcode/QR | GTIN check-digit validation via `pyzbar` (`src/verification/barcode_qr.py`) |
| Predict counterfeit probability | Logistic Regression / Random Forest / XGBoost (`src/ml`) |
| Explain *why* | Rule-based summary + SHAP feature attribution (`src/explainability`) |
| Score authenticity 0–100 | Weighted, calibrated scoring engine (`src/scoring`) |
| Generate a report | ReportLab PDF (`src/reports`) |
| Web app | Streamlit UI (`frontend/app.py`) + FastAPI REST API (`backend/main.py`) |

---

## 2. Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# System dependency (Ubuntu/Debian) for OCR + barcode decoding:
sudo apt-get install tesseract-ocr libzbar0

# 2. Generate synthetic training data + train the ML classifier
python3 scripts/generate_synthetic_data.py
python3 -m src.ml.train_model

# 3. Generate demo sample images (since real counterfeit photos aren't publicly distributable)
python3 scripts/make_test_image.py

# 4. Run the Streamlit web app
streamlit run frontend/app.py

# 5. (Optional) Run the FastAPI backend as a separate microservice
uvicorn backend.main:app --reload --port 8000
```

Or with Docker:
```bash
docker-compose up --build
# Streamlit -> http://localhost:8501
# FastAPI   -> http://localhost:8000/docs
```

Run the test suite:
```bash
pytest tests/ -v
```

---

## 3. Project structure

```
pharmashield-ai/
├── backend/main.py              # FastAPI REST API
├── frontend/app.py              # Streamlit web app
├── config/config.yaml           # Central configuration (paths, weights, hyperparameters)
├── data/
│   ├── drug_registry.json       # Mock official drug registry (CDSCO/WHO-style)
│   └── synthetic_training_data.csv
├── src/
│   ├── preprocessing/image_processor.py   # Resize, denoise, CLAHE, deskew, quality scoring
│   ├── ocr/ocr_engine.py                  # Tesseract wrapper + confidence scoring
│   ├── nlp/entity_extractor.py            # Regex NER + fuzzy matching + date/batch validation
│   ├── cv/image_features.py               # Color similarity, ORB logo matching, tamper heuristic
│   ├── verification/registry_matcher.py   # Cross-checks OCR/NLP output against the registry
│   ├── verification/barcode_qr.py         # GTIN/QR structural verification
│   ├── ml/train_model.py, model.py        # Model comparison, training, inference
│   ├── scoring/authenticity_engine.py     # Weighted + calibrated 0-100 scoring engine
│   ├── explainability/explainer.py        # SHAP + rule-based plain-language explanations
│   ├── reports/report_generator.py        # PDF report generation
│   ├── pipeline.py                        # Orchestrates every stage above
│   └── utils/                             # Config loader, logger
├── models/                      # Trained model artifacts (.pkl)
├── scripts/                     # Data generation, test-image generation
├── tests/                       # Unit + integration + API tests (pytest)
├── docs/                        # Theory, architecture, viva prep, resume pitch
├── Dockerfile, Dockerfile.frontend, docker-compose.yml
└── requirements.txt
```

---

## 4. The Authenticity Scoring Engine (core innovation)

Instead of a binary Fake/Real label, the system produces a continuous score:

```
S = 100 * Σ (w_i * x_i)      where Σ w_i = 1
```

8 normalized (0–1) verification signals `x_i` (text match, batch validity, expiry validity,
manufacturer trust, image quality, packaging color similarity, logo/seal integrity, barcode/QR
validity) are combined with domain-set weights, then blended 50/50 with the ML classifier's
`predict_proba` output, and finally passed through a mild logistic recentering (Platt-scaling-style
calibration) so scores don't cluster unrealistically at the extremes.

```
85–100  Genuine
70–84   Probably Genuine
50–69   Suspicious
30–49   High Risk
0–29    Counterfeit
```

Full mathematical derivation: [`src/scoring/authenticity_engine.py`](src/scoring/authenticity_engine.py)
docstring and [`docs/THEORY.md`](docs/THEORY.md).

---

## 5. Documentation

- [`docs/THEORY.md`](docs/THEORY.md) — problem statement, datasets, EDA approach, CV/OCR/NLP/ML
  technique comparisons, feature-engineering math, MLOps notes.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — system + sequence diagrams (Mermaid).
- [`docs/VIVA_QUESTIONS.md`](docs/VIVA_QUESTIONS.md) — 100+ viva/interview questions with answers.
- [`docs/RESUME_PITCH.md`](docs/RESUME_PITCH.md) — resume bullets, GitHub/LinkedIn description,
  elevator pitch, STAR-format interview answers.
- [`docs/RESEARCH_PAPER_OUTLINE.md`](docs/RESEARCH_PAPER_OUTLINE.md) — IEEE-style paper skeleton.
- [`docs/FUTURE_WORK.md`](docs/FUTURE_WORK.md) — roadmap (blockchain traceability, mobile app,
  federated learning, edge deployment, etc).

---

## 6. Tech stack

Python · OpenCV · Tesseract OCR · scikit-learn · XGBoost · SHAP · FastAPI · Streamlit · ReportLab ·
Plotly · pyzbar · fuzzywuzzy · Docker

## 7. License / disclaimer

Educational/portfolio project. Not a certified medical device or regulatory tool.
