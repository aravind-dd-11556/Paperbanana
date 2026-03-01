"""ATLAS texture feature extraction using Local Binary Patterns, HOG, and GLCM.

Part of the ATLAS (Algorithmic Textual Layout Analysis System) pipeline.
Pure ML/CV — no neural networks. Requires scikit-image.
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)


# ── LBP (Local Binary Patterns) ─────────────────────────────────────────────

def compute_lbp_histogram(
    gray: np.ndarray,
    radius: int = 3,
    n_points: int = 24,
    method: str = "uniform",
) -> np.ndarray:
    """Compute LBP histogram for a grayscale image or region.

    Returns a normalized histogram (sums to 1.0) with n_points+2 bins
    for 'uniform' method.
    """
    from skimage.feature import local_binary_pattern

    lbp = local_binary_pattern(gray, n_points, radius, method=method)
    n_bins = n_points + 2  # uniform method
    hist, _ = np.histogram(
        lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True,
    )
    return hist


def classify_texture(
    gray_region: np.ndarray,
    radius: int = 3,
    n_points: int = 24,
) -> tuple[str, float]:
    """Classify a grayscale region's texture type.

    Returns (texture_label, confidence) where label is one of:
      "smooth", "fine_texture", "coarse_texture", "hatched", "noisy"

    Classification uses LBP histogram variance and uniformity metrics.
    """
    if gray_region.size < 64:
        return "smooth", 0.3

    hist = compute_lbp_histogram(gray_region, radius, n_points)
    uniformity = float(np.sum(hist ** 2))  # high = smooth, low = textured
    variance = float(np.var(hist))

    if uniformity > 0.5:
        return "smooth", min(uniformity, 1.0)

    if uniformity > 0.2:
        # Check for periodic patterns (hatching)
        peaks = np.where(hist > np.mean(hist) + 2 * np.std(hist))[0]
        if len(peaks) >= 3:
            intervals = np.diff(peaks)
            if len(intervals) > 0 and np.std(intervals) < np.mean(intervals) * 0.3:
                return "hatched", 0.7
        return "fine_texture", 0.6

    if variance > 0.01:
        return "noisy", 0.5
    return "coarse_texture", 0.6


# ── HOG (Histogram of Oriented Gradients) ────────────────────────────────────

def compute_hog_descriptor(
    gray_region: np.ndarray,
    target_size: tuple[int, int] = (64, 64),
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Compute a compact HOG descriptor for a grayscale region.

    Resizes the region to target_size first for consistent descriptor length.
    Returns a 1D feature vector.
    """
    from skimage.feature import hog
    from skimage.transform import resize

    if gray_region.size < 16:
        return np.zeros(0)

    resized = resize(
        gray_region, target_size, anti_aliasing=True, preserve_range=False,
    )
    descriptor = hog(
        resized,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        feature_vector=True,
    )
    return descriptor


def match_hog_descriptors(
    desc1: np.ndarray,
    desc2: np.ndarray,
) -> float:
    """Compute similarity between two HOG descriptors using cosine similarity.

    Returns 0.0 (completely different) to 1.0 (identical).
    """
    if desc1.size == 0 or desc2.size == 0:
        return 0.0
    if desc1.shape != desc2.shape:
        return 0.0
    norm1 = np.linalg.norm(desc1)
    norm2 = np.linalg.norm(desc2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(desc1, desc2) / (norm1 * norm2))


# ── GLCM (Gray Level Co-occurrence Matrix) ──────────────────────────────────

def compute_glcm_features(
    gray_region: np.ndarray,
    distances: list[int] | None = None,
    angles: list[float] | None = None,
) -> dict[str, float]:
    """Compute GLCM texture features for a grayscale region.

    Returns dict with: contrast, dissimilarity, homogeneity, energy,
    correlation.
    """
    from skimage.feature import graycomatrix, graycoprops

    if gray_region.size < 16:
        return {p: 0.0 for p in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")}

    if distances is None:
        distances = [1, 3]
    if angles is None:
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    # Quantize to 64 levels for efficiency
    quantized = (gray_region / 4).astype(np.uint8)

    glcm = graycomatrix(
        quantized, distances=distances, angles=angles,
        levels=64, symmetric=True, normed=True,
    )

    features: dict[str, float] = {}
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        features[prop] = float(np.mean(graycoprops(glcm, prop)))

    return features
