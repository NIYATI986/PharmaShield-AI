FROM python:3.12-slim

# System dependencies: tesseract-ocr for OCR, libzbar0 for barcode/QR decoding,
# libgl1 for OpenCV's imshow-free but still linked GUI libs.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libzbar0 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train the model at build time so the image is ready to serve immediately.
RUN python3 scripts/generate_synthetic_data.py && \
    python3 -m src.ml.train_model && \
    python3 scripts/make_test_image.py

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
