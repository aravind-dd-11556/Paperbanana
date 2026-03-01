"""ATLAS image comparison utilities using structural similarity.

Part of the ATLAS (Algorithmic Textual Layout Analysis System) pipeline.
Pure ML/CV — no neural networks. Requires scikit-image.
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)


def compare_images_ssim(
    img1_gray: np.ndarray,
    img2_gray: np.ndarray,
    target_size: tuple[int, int] = (512, 512),
) -> tuple[float, np.ndarray]:
    """Compute SSIM between two grayscale images.

    Resizes both to target_size for fair comparison.
    Returns (ssim_score, diff_map) where diff_map highlights differences.
    """
    from skimage.metrics import structural_similarity as ssim
    from skimage.transform import resize

    r1 = resize(img1_gray, target_size, anti_aliasing=True, preserve_range=False)
    r2 = resize(img2_gray, target_size, anti_aliasing=True, preserve_range=False)

    score, diff = ssim(r1, r2, full=True, data_range=1.0)
    return float(score), diff


def compare_analysis_results(
    analysis_ml: dict,
    analysis_vlm: dict,
) -> dict[str, float]:
    """Compare two ImageAnalysis results field-by-field.

    Returns metrics dict:
      - element_count_ratio: similarity of element counts (0-1)
      - text_recall: fraction of VLM text fragments found in ML text
      - text_precision: fraction of ML text fragments found in VLM text
      - text_f1: harmonic mean of recall and precision
      - connection_overlap: Jaccard similarity of connection sets
      - color_palette_distance: avg min-distance between palettes (0=same)
      - type_match: 1.0 if diagram_type matches, 0.0 otherwise
      - layout_match: 1.0 if layout matches, 0.0 otherwise
    """
    metrics: dict[str, float] = {}

    # Type match
    metrics["type_match"] = 1.0 if analysis_ml.get("diagram_type") == analysis_vlm.get("diagram_type") else 0.0

    # Layout match
    metrics["layout_match"] = 1.0 if analysis_ml.get("layout") == analysis_vlm.get("layout") else 0.0

    # Element count ratio
    ml_count = len(analysis_ml.get("elements", []))
    vlm_count = len(analysis_vlm.get("elements", []))
    max_count = max(ml_count, vlm_count)
    if max_count > 0:
        metrics["element_count_ratio"] = 1.0 - abs(ml_count - vlm_count) / max_count
    else:
        metrics["element_count_ratio"] = 1.0

    # Text recall / precision
    ml_texts = set(t.lower().strip() for t in analysis_ml.get("text_content", []) if t.strip())
    vlm_texts = set(t.lower().strip() for t in analysis_vlm.get("text_content", []) if t.strip())

    if vlm_texts:
        # Fuzzy matching: ML text contains VLM text fragment (substring)
        recall_hits = sum(
            1 for vt in vlm_texts
            if any(vt in mt or mt in vt for mt in ml_texts)
        )
        metrics["text_recall"] = recall_hits / len(vlm_texts)
    else:
        metrics["text_recall"] = 1.0

    if ml_texts:
        precision_hits = sum(
            1 for mt in ml_texts
            if any(mt in vt or vt in mt for vt in vlm_texts)
        )
        metrics["text_precision"] = precision_hits / len(ml_texts)
    else:
        metrics["text_precision"] = 1.0

    r, p = metrics["text_recall"], metrics["text_precision"]
    metrics["text_f1"] = 2 * r * p / (r + p) if (r + p) > 0 else 0.0

    # Connection overlap (Jaccard)
    ml_conns = set(analysis_ml.get("connections", []))
    vlm_conns = set(analysis_vlm.get("connections", []))
    union = ml_conns | vlm_conns
    intersection = ml_conns & vlm_conns
    metrics["connection_overlap"] = len(intersection) / len(union) if union else 1.0

    # Color palette distance (avg min Euclidean distance in RGB)
    ml_palette = analysis_ml.get("color_palette", [])
    vlm_palette = analysis_vlm.get("color_palette", [])
    metrics["color_palette_distance"] = _palette_distance(ml_palette, vlm_palette)

    return metrics


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    """Convert hex color string to RGB tuple."""
    hex_str = hex_str.lstrip("#")
    if len(hex_str) < 6:
        return (0, 0, 0)
    return (int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16))


def _palette_distance(palette_a: list[str], palette_b: list[str]) -> float:
    """Compute average minimum Euclidean distance between two color palettes.

    Returns 0.0 for identical palettes, higher for more different.
    Normalized to 0-1 range (max RGB distance = sqrt(3 * 255^2) ~ 441).
    """
    if not palette_a or not palette_b:
        return 1.0

    rgb_a = [_hex_to_rgb(c) for c in palette_a]
    rgb_b = [_hex_to_rgb(c) for c in palette_b]

    max_dist = (3 * 255 ** 2) ** 0.5  # ~441

    # For each color in A, find min distance to any color in B
    total = 0.0
    for ra, ga, ba in rgb_a:
        min_d = min(
            ((ra - rb) ** 2 + (ga - gb) ** 2 + (ba - bb) ** 2) ** 0.5
            for rb, gb, bb in rgb_b
        )
        total += min_d / max_dist

    return total / len(rgb_a)
