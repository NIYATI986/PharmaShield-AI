"""
OCR Engine

Theory
Optical Character Recognition converts pixel data into machine-readable text.
Tesseract (used here) is an LSTM-based OCR engine: it slides a recurrent
neural network across text line images and decodes a probability
distribution over characters at each timestep using CTC (Connectionist
Temporal Classification) decoding, which allows the network to learn
character alignment without needing pre-segmented characters.

Engine comparison (why Tesseract for this demo, and when to swap):

| Engine          | Strengths                                | Weaknesses                        | Best for                     |
|-----------------|-------------------------------------------|------------------------------------|-------------------------------|
| Tesseract       | Free, offline, no GPU needed              | Weaker on curved/stylized fonts    | Offline/edge deployment       |
| EasyOCR         | Good accuracy, 80+ languages, GPU-friendly| Slower on CPU, larger install      | Cloud batch processing        |
| PaddleOCR       | Excellent multi-orientation text          | More complex setup                 | Angled/rotated packaging shots|
| Google Vision   | Best-in-class accuracy                    | Paid, needs internet/API key       | High-accuracy cloud pipelines |
| AWS Textract    | Great structured-form extraction          | Paid, needs AWS account            | Form/table-heavy documents    |

This module wraps Tesseract behind a stable interface so it can be swapped
for any of the above without touching the rest of the pipeline.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
import pytesseract
from pytesseract import Output


@dataclass
class OCRResult:
    full_text: str
    mean_confidence: float
    word_boxes: list = field(default_factory=list)  # [(text, conf, (x, y, w, h)), ...]


class OCREngine:
    def __init__(self, lang: str = "eng", min_confidence: int = 40):
        self.lang = lang
        self.min_confidence = min_confidence

    def extract(self, image: np.ndarray) -> OCRResult:
        """
        Runs Tesseract in "data" mode to get per-word bounding boxes and
        confidence scores (needed later for highlighting suspicious words
        in the explainability layer), then also computes the plain full
        text string.
        """
        data = pytesseract.image_to_data(image, lang=self.lang, output_type=Output.DICT)

        words, confidences, boxes = [], [], []
        n = len(data["text"])
        for i in range(n):
            text = data["text"][i].strip()
            conf = float(data["conf"][i])
            if text and conf >= 0:
                words.append(text)
                confidences.append(conf)
                boxes.append((text, conf, (data["left"][i], data["top"][i], data["width"][i], data["height"][i])))

        full_text = " ".join(words)
        mean_conf = float(np.mean(confidences)) if confidences else 0.0

        return OCRResult(full_text=full_text, mean_confidence=round(mean_conf, 2), word_boxes=boxes)

    def low_confidence_words(self, result: OCRResult) -> list:
        """Words below the configured confidence threshold -- these are
        flagged in reports as 'unclear / possibly manipulated text'."""
        return [w for w, c, box in result.word_boxes if c < self.min_confidence]
