"""
Computer Vision Feature Extraction

Theory
A production system would fine-tune a CNN/ViT backbone (ResNet-50,
EfficientNet-B3, or a ViT-B/16) on a large labelled dataset of genuine vs
counterfeit packaging to learn discriminative embeddings, then compare a
query embedding against genuine reference embeddings using cosine
similarity. Since we don't have access to a proprietary labelled counterfeit
dataset here, this module implements the same *interface* using classical,
fully-explainable CV descriptors:

  - Color histogram similarity (packaging color-consistency check)
  - ORB keypoint + descriptor matching (packaging/logo similarity --
    conceptually identical to what an embedding-based similarity model
    would produce, just without learned weights)
  - Edge-density / print-sharpness (proxy for "seal integrity" /
    tampering detection -- counterfeit packaging often has blurrier,
    lower DPI printing)

This keeps the pipeline modular: `CNNEmbeddingExtractor` (see the docstring
at the bottom) shows exactly where a pretrained ResNet/EfficientNet would be
swapped in without changing any other part of the system -- this is the
"transfer learning upgrade path" referenced in Phase 7 of the design doc.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PackagingVisionFeatures:
    color_similarity: float          # 0-1, similarity to reference packaging colors
    logo_similarity: float           # 0-1, ORB keypoint match ratio vs reference
    edge_density: float              # proxy for print/seal sharpness
    tamper_suspicion: float          # 0-1, higher = more suspicious
    dominant_colors: list


class VisionFeatureExtractor:
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=800)
        self.bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def extract_dominant_colors(self, image: np.ndarray, k: int = 3) -> list:
        """
        K-means clustering in RGB space to find the k dominant colors.
        Used to compare against the registry's expected `packaging_colors`.
        """
        small = cv2.resize(image, (100, 100))
        pixels = small.reshape(-1, 3).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS)
        counts = np.bincount(labels.flatten())
        order = np.argsort(-counts)
        colors = []
        for idx in order:
            b, g, r = centers[idx]
            colors.append(self._rgb_to_name(int(r), int(g), int(b)))
        return colors

    @staticmethod
    def _rgb_to_name(r: int, g: int, b: int) -> str:
        """Very small heuristic color-namer (sufficient for packaging
        color-family comparisons; a production system would use a proper
        color-name lookup table like CSS3/X11 names + nearest-neighbor)."""
        palette = {
            "white": (255, 255, 255), "black": (0, 0, 0),
            "red": (200, 30, 30), "orange": (240, 140, 20),
            "yellow": (230, 210, 40), "green": (40, 160, 70),
            "blue": (40, 90, 200), "purple": (130, 60, 170),
            "gray": (140, 140, 140),
        }
        best, best_dist = "unknown", 1e9
        for name, (pr, pg, pb) in palette.items():
            dist = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
            if dist < best_dist:
                best_dist, best = dist, name
        return best

    def color_similarity(self, image: np.ndarray, expected_colors: list) -> float:
        """Fraction of detected dominant colors that appear in the
        registry's expected color list for that product."""
        if not expected_colors:
            return 0.5  # neutral -- no reference to compare against
        detected = set(self.extract_dominant_colors(image, k=3))
        expected = set(c.lower() for c in expected_colors)
        overlap = len(detected & expected)
        return round(overlap / max(len(expected), 1), 3)

    def logo_similarity(self, query_image: np.ndarray, reference_image: np.ndarray) -> float:
        """
        ORB (Oriented FAST + Rotated BRIEF) feature matching between the
        query packaging image and a genuine reference image. This is the
        classical-CV stand-in for what a learned embedding model + cosine
        similarity would do. Returns the fraction of "good" matches
        (Lowe's-ratio-style filtering via Hamming distance threshold).
        """
        gray_q = cv2.cvtColor(query_image, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)

        kp1, des1 = self.orb.detectAndCompute(gray_q, None)
        kp2, des2 = self.orb.detectAndCompute(gray_r, None)

        if des1 is None or des2 is None or len(kp1) == 0 or len(kp2) == 0:
            return 0.0

        matches = self.bf_matcher.match(des1, des2)
        if not matches:
            return 0.0

        good = [m for m in matches if m.distance < 40]
        ratio = len(good) / max(min(len(kp1), len(kp2)), 1)
        return round(float(np.clip(ratio, 0, 1)), 3)

    def edge_density(self, image: np.ndarray) -> float:
        """
        Canny edge density as a proxy for print sharpness / seal integrity.
        Genuine packaging from an industrial press has crisp, high-density
        fine print (holograms, micro-text, seal borders); low-quality
        counterfeit reproductions (photocopies, low-DPI reprints) tend to
        have measurably lower edge density in the seal/logo region.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 160)
        density = np.sum(edges > 0) / edges.size
        return round(float(density), 4)

    def tamper_suspicion(self, image: np.ndarray) -> float:
        """
        Heuristic tamper-detection: looks for local blocky discontinuities
        using an 8x8 DCT-block variance analysis (a lightweight relative of
        Error Level Analysis used in image forensics). High variance across
        block boundaries suggests possible splicing/copy-paste tampering of
        a seal or expiry date.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        h -= h % 8
        w -= w % 8
        gray = gray[:h, :w]
        block_vars = []
        for y in range(0, h, 8):
            for x in range(0, w, 8):
                block = gray[y:y + 8, x:x + 8]
                block_vars.append(np.var(block))
        block_vars = np.array(block_vars)
        if block_vars.std() == 0:
            return 0.0
        # Normalize the coefficient of variation of block variances into 0-1
        cv_score = block_vars.std() / (block_vars.mean() + 1e-6)
        return round(float(np.clip(cv_score / 3.0, 0, 1)), 3)

    def extract_all(self, image: np.ndarray, expected_colors: list = None,
                     reference_image: np.ndarray = None) -> PackagingVisionFeatures:
        colors = self.extract_dominant_colors(image)
        return PackagingVisionFeatures(
            color_similarity=self.color_similarity(image, expected_colors or []),
            logo_similarity=self.logo_similarity(image, reference_image) if reference_image is not None else 0.6,
            edge_density=self.edge_density(image),
            tamper_suspicion=self.tamper_suspicion(image),
            dominant_colors=colors,
        )


class CNNEmbeddingExtractor:
    """
    PRODUCTION UPGRADE PATH (documented, not required for the demo to run):

    Swap the classical `VisionFeatureExtractor.logo_similarity` /
    `color_similarity` methods with this class once a labelled dataset of
    >=5k genuine packaging images per SKU is available:

        import torch, torchvision.models as models
        backbone = models.efficientnet_b3(weights="IMAGENET1K_V1")
        backbone.classifier = torch.nn.Identity()   # use as embedding extractor
        backbone.eval()

        def embed(image_tensor):
            with torch.no_grad():
                return backbone(image_tensor)  # 1536-d embedding

    Similarity between a query embedding and genuine reference embeddings is
    then cosine similarity:  sim = (a . b) / (||a|| * ||b||)

    Fine-tuning strategy: freeze the backbone, train a small classification
    head (2-3 dense layers) on top for 10-20 epochs with heavy augmentation
    (rotation, brightness, occlusion) since real-world phone photos vary
    significantly from studio product shots.
    """
    pass
