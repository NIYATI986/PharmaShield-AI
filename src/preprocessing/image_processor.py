"""
Image Preprocessing Pipeline

Theory
------
Raw photographs of medicine packaging/pills captured by a pharmacist's phone
camera vary wildly in resolution, lighting, angle, and noise. Before any
computer-vision or OCR model can produce reliable features, the image must be
normalized. This module implements the classic CV preprocessing chain:

    1. Resize                -> fixed input shape for downstream models
    2. Denoise                -> fastNlMeansDenoising removes sensor/JPEG noise
    3. Contrast enhancement   -> CLAHE (Contrast Limited Adaptive Histogram
                                  Equalization) boosts local contrast without
                                  blowing out highlights, which is important
                                  because counterfeit packaging often has
                                  duller, lower-contrast printing.
    4. Deskew                -> corrects camera-tilt using minAreaRect on the
                                  largest text contour, improving OCR accuracy.
    5. Sharpen                -> unsharp mask improves edge legibility for OCR.

Mathematically, CLAHE operates on tiles of the image, computing a histogram
per tile, clipping it at a threshold to limit noise amplification, then
redistributing the clipped mass uniformly before applying histogram
equalization: for a tile with intensity histogram h(i), the equalized
intensity is

    T(i) = ((L - 1) / N) * sum_{j=0}^{i} h(j)

where L is the number of gray levels and N is the number of pixels in the
tile. Bilinear interpolation is used across tile borders to avoid blocking
artifacts.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ImageQualityReport:
    sharpness_score: float       # variance of Laplacian; higher = sharper
    brightness_score: float      # mean pixel intensity 0-255
    contrast_score: float        # std deviation of intensity
    resolution: tuple
    quality_score_0_100: float   # combined heuristic score


class ImageProcessor:
    """Encapsulates the full preprocessing pipeline used before CV/OCR."""

    def __init__(self, target_size: tuple = (640, 640)):
        self.target_size = target_size

    # Core pipeline
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Run the full pipeline and return a cleaned BGR image."""
        img = self._resize(image)
        img = self._denoise(img)
        img = self._enhance_contrast(img)
        img = self._sharpen(img)
        return img

    def preprocess_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """
        A separate, more aggressive pipeline tuned for OCR: OCR engines
        perform best on binarized, high-contrast, deskewed grayscale images
        rather than natural color photos.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.fastNlMeansDenoising(gray, h=10)
        gray = self._deskew(gray)
        # Otsu's thresholding automatically finds the optimal binarization
        # threshold by minimizing intra-class intensity variance.
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    # Individual steps
    def _resize(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoisingColored(image, None, 8, 8, 7, 21)

    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        merged = cv2.merge((l, a, b))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def _sharpen(self, image: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=3)
        return cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

    def _deskew(self, gray: np.ndarray) -> np.ndarray:
        """Estimate and correct rotation using the minimum-area bounding box
        of thresholded foreground pixels."""
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))
        if coords.shape[0] < 20:
            return gray
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        (h, w) = gray.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Quality assessment
    def assess_quality(self, image: np.ndarray) -> ImageQualityReport:
        """
        Computes an objective image-quality score used as one of the
        authenticity-scoring engine's input features. Poor quality images
        (blurry, dark, low-contrast) reduce confidence in *every* downstream
        decision, so this is reported separately from the authenticity
        verdict itself.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Laplacian variance is a standard blur-detection metric: sharp
        # edges produce high-frequency components with large second
        # derivatives, so a blurry image has low variance.
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))

        sharpness_norm = min(sharpness / 500.0, 1.0)
        brightness_norm = 1.0 - abs(brightness - 127.5) / 127.5
        contrast_norm = min(contrast / 80.0, 1.0)

        quality_score = 100 * (0.5 * sharpness_norm + 0.25 * brightness_norm + 0.25 * contrast_norm)

        return ImageQualityReport(
            sharpness_score=round(sharpness, 2),
            brightness_score=round(brightness, 2),
            contrast_score=round(contrast, 2),
            resolution=(image.shape[1], image.shape[0]),
            quality_score_0_100=round(float(np.clip(quality_score, 0, 100)), 2),
        )
