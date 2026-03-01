"""
ATLAS — Algorithmic Textual Layout Analysis System

Converts an image to a detailed textual representation using classical ML
and computer vision algorithms — NO LLM/AI calls.

Techniques:
  - KMeans + Color Coherence Vectors (CCV) for palette extraction
  - LSD (Line Segment Detector) for parameter-free arrow/connector detection
  - Connected component analysis for element detection
  - Projection profiles for layout/grid inference
  - LBP / HOG / GLCM for texture and shape descriptors
  - SLIC superpixels for perceptual region segmentation
  - Bilateral & rotational symmetry detection
  - Multi-signal image type classification (7 strategies)
  - pytesseract OCR for text extraction
  - Confidence scoring (shape + type) via geometric invariants
"""
import logging
import math
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)

# ── Shape classification helpers ─────────────────────────────────────────────

_SHAPE_LABELS = {
    3: "triangle",
    4: "rectangle",
    5: "pentagon",
    6: "hexagon",
}

# ── Extensible domain taxonomy for text-based refinement ─────────────────────
# Maps domain → (type_label, keyword_set).
# To support a new domain, just add an entry here — no logic changes needed.
_DOMAIN_TAXONOMY: dict[str, tuple[str, frozenset[str]]] = {
    "biology": ("biological_diagram", frozenset({
        "cell", "nucleus", "membrane", "mitochondria", "chloroplast",
        "vacuole", "ribosome", "endoplasmic", "reticulum", "golgi",
        "lysosome", "cytoplasm", "dna", "rna", "protein", "enzyme",
        "tissue", "artery", "vein", "neuron", "synapse", "organ",
        "chromosome", "photosynthesis", "respiration",
        # Kidney / nephron / excretory
        "nephron", "glomerulus", "bowman", "capsule", "tubule",
        "henle", "cortex", "medulla", "renal", "corpuscle",
        "proximal", "distal", "collecting", "duct", "loop",
        "capillaries", "efferent", "afferent", "urine", "filtrate",
        # Digestive / circulatory / respiratory
        "stomach", "intestine", "liver", "pancreas", "alveoli",
        "bronchi", "trachea", "diaphragm", "ventricle", "atrium",
        "aorta", "capillary", "plasma", "platelet", "hemoglobin",
        # Plant biology
        "xylem", "phloem", "stomata", "epidermis", "cortex",
        "cambium", "pollen", "ovule", "anther", "stigma",
    })),
    "chemistry": ("chemistry_diagram", frozenset({
        "atom", "molecule", "bond", "electron", "proton", "neutron",
        "orbital", "ionic", "covalent", "reaction", "catalyst",
        "equilibrium", "acid", "base", "solution", "mole",
        "oxidation", "reduction", "titration",
    })),
    "physics": ("physics_diagram", frozenset({
        "force", "velocity", "acceleration", "momentum", "energy",
        "wave", "frequency", "amplitude", "wavelength",
        "resistor", "capacitor", "inductor", "voltage", "current",
        "magnetic", "electric", "field", "lens", "mirror", "prism",
        "circuit", "ohm", "volt", "ampere",
    })),
    "mathematics": ("math_diagram", frozenset({
        "angle", "triangle", "circle", "radius", "diameter",
        "tangent", "perpendicular", "parallel", "coordinate",
        "graph", "function", "equation", "integral", "derivative",
    })),
    "engineering": ("engineering_diagram", frozenset({
        "gear", "shaft", "bearing", "piston", "valve", "pipe",
        "torque", "pressure", "hydraulic", "pneumatic",
        "schematic", "blueprint", "weld", "bolt",
    })),
    "geography": ("geography_diagram", frozenset({
        "latitude", "longitude", "continent", "ocean", "river",
        "mountain", "plateau", "valley", "climate", "erosion",
        "tectonic", "volcano", "earthquake", "sediment",
    })),
}

# ── Image type classification constants ──────────────────────────────────────

_IMAGE_TYPES = (
    "chart", "diagram", "screenshot", "document",
    "table", "code", "meme_text",
)

_CODE_KEYWORDS: frozenset[str] = frozenset({
    "def", "class", "import", "from", "return", "self", "function",
    "const", "let", "var", "if", "else", "for", "while", "print",
    "int", "str", "float", "bool", "void", "public", "private",
    "static", "async", "await", "try", "except", "catch", "throw",
})

_UI_KEYWORDS: frozenset[str] = frozenset({
    "button", "submit", "cancel", "login", "sign", "menu", "settings",
    "search", "home", "profile", "notification", "dashboard", "tab",
    "checkbox", "dropdown", "modal", "sidebar", "navbar", "footer",
    "header", "toolbar", "save", "delete", "edit",
    # Web / e-commerce UI
    "cart", "account", "orders", "deals", "shopping", "price",
    "buy", "add", "wishlist", "returns", "delivery", "shipping",
    "browse", "browsing", "history", "continue", "more", "view",
    # Common site elements
    "amazon", "google", "facebook", "youtube", "instagram",
    "copyright", "privacy", "terms", "help", "contact",
    "subscribe", "register", "password", "email",
})

# ── Color name lookup ────────────────────────────────────────────────────────

_COLOR_NAMES: dict[str, str] = {
    "#FFFFFF": "white",
    "#000000": "black",
    "#FF0000": "red",
    "#00FF00": "green",
    "#0000FF": "blue",
    "#FFFF00": "yellow",
    "#FF6600": "orange",
    "#800080": "purple",
    "#FFC0CB": "pink",
    "#A52A2A": "brown",
    "#808080": "gray",
    "#C0C0C0": "silver",
    "#00FFFF": "cyan",
    "#FF00FF": "magenta",
    "#1A1A1A": "near-black",
    "#2E86C1": "steel blue",
    "#C0392B": "crimson red",
    "#27AE60": "emerald green",
    "#E67E22": "carrot orange",
    "#D6EAF8": "light sky blue",
    "#FFD6CC": "peach",
    "#FFF3CD": "cream yellow",
    "#D5F5E3": "mint green",
    "#E8D5F5": "lavender",
    "#F5F5DC": "beige",
    "#ADD8E6": "light blue",
    "#90EE90": "light green",
    "#FFB6C1": "light pink",
    "#FAFAF7": "off-white",
    "#333333": "charcoal",
    "#666666": "dim gray",
    "#999999": "medium gray",
    "#CCCCCC": "light gray",
    "#FF6B35": "burnt orange",
    "#3B82F6": "bright blue",
    "#6B7280": "slate gray",
    "#1F2937": "dark slate",
    "#404040": "dark gray",
    "#E5E7EB": "pale gray",
    "#1E8449": "forest green",
    "#F39C12": "amber",
    "#8E44AD": "deep purple",
    "#2980B9": "ocean blue",
    "#E74C3C": "tomato red",
}


def _nearest_color_name(hex_str: str) -> str:
    """Return the closest human-readable color name for a hex code."""
    if not hex_str or len(hex_str) < 7 or hex_str[0] != "#":
        return "unknown"
    hex_upper = hex_str.upper()
    if hex_upper in _COLOR_NAMES:
        return _COLOR_NAMES[hex_upper]
    r = int(hex_upper[1:3], 16)
    g = int(hex_upper[3:5], 16)
    b = int(hex_upper[5:7], 16)
    best_name = "unknown"
    best_dist = float("inf")
    for ref_hex, name in _COLOR_NAMES.items():
        rr, rg, rb = int(ref_hex[1:3], 16), int(ref_hex[3:5], 16), int(ref_hex[5:7], 16)
        dist = (r - rr) ** 2 + (g - rg) ** 2 + (b - rb) ** 2
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def _classify_shape(contour: np.ndarray) -> str:
    """Classify a contour into a named shape using polygon approximation."""
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
    vertices = len(approx)

    if vertices in _SHAPE_LABELS:
        # Distinguish square vs rectangle
        if vertices == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect = w / h if h != 0 else 1
            if 0.85 <= aspect <= 1.15:
                return "square"
            return "rectangle"
        return _SHAPE_LABELS[vertices]

    if vertices > 6:
        area = cv2.contourArea(contour)
        circularity = (4 * math.pi * area) / (peri * peri) if peri > 0 else 0
        if circularity > 0.7:
            return "circle"
        if circularity > 0.5:
            return "ellipse"
        return "irregular"

    return f"polygon_{vertices}"


def _compute_shape_confidence(contour: np.ndarray, shape_label: str) -> float:
    """Score how well a contour matches its classified shape.

    Uses circularity, solidity, and bounding-box fill ratio.
    Returns 0.0–1.0.
    """
    peri = cv2.arcLength(contour, True)
    area = cv2.contourArea(contour)
    if peri == 0 or area == 0:
        return 0.0

    circularity = (4 * math.pi * area) / (peri * peri)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0

    if shape_label == "circle":
        return min(circularity / 0.85, 1.0)
    if shape_label in ("rectangle", "square"):
        x, y, bw, bh = cv2.boundingRect(contour)
        fill_ratio = area / (bw * bh) if (bw * bh) > 0 else 0
        return min(fill_ratio / 0.9, 1.0) * min(solidity / 0.95, 1.0)
    if shape_label == "ellipse":
        return min(circularity / 0.6, 1.0) * min(solidity / 0.9, 1.0)
    if shape_label in ("triangle", "pentagon", "hexagon"):
        expected_verts = {"triangle": 3, "pentagon": 5, "hexagon": 6}[shape_label]
        approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
        vert_match = 1.0 - abs(len(approx) - expected_verts) / max(expected_verts, 1)
        return max(vert_match, 0.0) * min(solidity / 0.85, 1.0)
    return max(0.2, solidity * 0.5)


def _contour_position(cx: int, cy: int, w: int, h: int) -> str:
    """Map centroid coordinates to a human-readable position label."""
    col = "left" if cx < w / 3 else ("center" if cx < 2 * w / 3 else "right")
    row = "top" if cy < h / 3 else ("middle" if cy < 2 * h / 3 else "bottom")
    return f"{row}-{col}"


def _directional_relation(
    cx1: int, cy1: int, cx2: int, cy2: int, w: int, h: int,
) -> str:
    """Describe how element at (cx2, cy2) is positioned relative to (cx1, cy1)."""
    dx = cx2 - cx1
    dy = cy2 - cy1
    nx = dx / w if w else 0
    ny = dy / h if h else 0

    parts: list[str] = []
    if abs(ny) > 0.03:
        parts.append("below" if ny > 0 else "above")
    if abs(nx) > 0.03:
        parts.append("to the right of" if nx > 0 else "to the left of")

    if not parts:
        return "adjacent to"

    dist = math.hypot(nx, ny)
    if dist < 0.10:
        qualifier = "directly"
    elif dist < 0.25:
        qualifier = "near,"
    else:
        qualifier = "far"

    if len(parts) == 1:
        return f"{qualifier} {parts[0]}"
    return f"{qualifier} {parts[0]} and {parts[1]}"


def _find_nearest_element(
    px: int, py: int,
    elem_positions: list[tuple[int, int, str]],
    max_dist: float,
) -> str | None:
    """Find the name of the nearest element within max_dist of point (px, py)."""
    best_name = None
    best_dist = float("inf")
    for cx, cy, name in elem_positions:
        d = math.hypot(px - cx, py - cy)
        if d < best_dist and d < max_dist:
            best_dist = d
            best_name = name
    return best_name


def _infer_flow_direction(connections: list[str]) -> str:
    """Infer dominant flow direction from directional connection descriptions."""
    vertical = 0
    horizontal = 0
    for c in connections:
        lower = c.lower()
        if "below" in lower or "above" in lower:
            vertical += 1
        if "left" in lower or "right" in lower:
            horizontal += 1
    if vertical > horizontal * 1.5:
        return "top-to-bottom"
    if horizontal > vertical * 1.5:
        return "left-to-right"
    if vertical > 0 and horizontal > 0:
        return "mixed directional"
    return "loosely connected"


class _TextBox:
    """Internal struct for OCR text with bounding box."""
    __slots__ = ("text", "cx", "cy", "x", "y", "w", "h")

    def __init__(self, text: str, x: int, y: int, w: int, h: int):
        self.text = text
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.cx = x + w // 2
        self.cy = y + h // 2


# ── ML Analyzer Class ────────────────────────────────────────────────────────


class MLImageAnalyzerAgent:
    """ATLAS — Algorithmic Textual Layout Analysis System.

    Pure ML/CV image-to-text pipeline. No neural networks, no API calls.
    """

    def __init__(
        self,
        n_colors: int = 6,
        min_area_ratio: float = 0.0008,
        screenshot_min_area_ratio: float = 0.0003,
        table_line_threshold: int = 5,
    ):
        self.n_colors = n_colors
        # min_area_ratio: minimum contour area as fraction of image area
        # 0.0008 = 0.08% of image → captures small organelles and icons
        self.min_area_ratio = min_area_ratio
        # screenshot_min_area_ratio: ~6x lower for small UI elements
        self.screenshot_min_area_ratio = screenshot_min_area_ratio
        self.table_line_threshold = table_line_threshold
        # Per-run state (set during analysis, read in run())
        self._last_type_confidence: float = 0.0
        self._techniques_used: list[str] = []
        self._total_contours_found: int = 0

    # ── Strategy methods (one per image type) ─────────────────────────────

    def _analyze_chart(
        self, gray, rgb, text_content, text_boxes, palette, w, h,
    ) -> dict:
        """Chart strategy: wraps existing chart pipeline."""
        elements = self._detect_chart_elements(gray, rgb, w, h, palette)
        chart_data = self._extract_chart_structure(text_content)
        return {
            "elements": elements,
            "connections": chart_data.get("series_connections", []),
            "layout": "chart-layout",
            "diagram_type": chart_data.get("chart_type", "statistical_chart"),
            "chart_data_series": chart_data.get("data_series", []),
        }

    def _analyze_diagram(
        self, gray, rgb, text_content, text_boxes, palette, w, h,
    ) -> dict:
        """Diagram strategy: nested contour detection + text association.

        v2.0: uses LSD arrow detection (falls back to Hough), supplements
        contour detection with connected component analysis, and adds
        projection-profile-based layout inference.
        """
        elements, connections = self._detect_shapes_nested(gray, rgb, w, h)
        self._techniques_used.append("contour_detection")
        self._associate_text_to_elements(elements, text_boxes, w, h)

        # Supplement with connected component analysis
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        _, otsu_bin = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
        cc_elements = self._detect_elements_cc(otsu_bin, rgb, w, h,
                                                max(int(w * h * self.min_area_ratio), 100))
        # Merge CC elements that don't overlap existing ones
        existing_bboxes = [(e["_x"], e["_y"], e["_bw"], e["_bh"]) for e in elements]
        existing_aspects = [e["_bw"] / e["_bh"] if e.get("_bh", 0) else 1.0 for e in elements]
        for cc_e in cc_elements:
            x, y, bw, bh = cc_e["_x"], cc_e["_y"], cc_e["_bw"], cc_e["_bh"]
            aspect = bw / bh if bh else 1.0
            if not self._is_overlapping(x, y, bw, bh, existing_bboxes, 0.5,
                                         aspect=aspect, existing_aspects=existing_aspects):
                elements.append(cc_e)
                existing_bboxes.append((x, y, bw, bh))
                existing_aspects.append(aspect)
        if cc_elements:
            self._techniques_used.append("connected_components")

        # Arrow detection: LSD first, Hough fallback
        arrow_conns, arrow_conf = self._detect_arrows_lsd(gray, rgb, elements, w, h)
        if arrow_conns:
            self._techniques_used.append("LSD_line_detection")
        else:
            arrow_conns = self._detect_arrows(gray, rgb, elements, w, h)
            if arrow_conns:
                self._techniques_used.append("Hough_line_detection")

        if arrow_conns:
            arrow_pairs: set[tuple[str, str]] = set()
            for ac in arrow_conns:
                parts = ac.split(" -> ", 1)
                if len(parts) == 2:
                    target = parts[1].split(" [")[0].strip()
                    arrow_pairs.add((parts[0], target))
            # Remove proximity connections that duplicate arrow-detected ones
            filtered = []
            for c in connections:
                parts = c.split(" -> ", 1)
                if len(parts) == 2:
                    target = parts[1].split(" [")[0].strip()
                    if (parts[0], target) not in arrow_pairs:
                        filtered.append(c)
                else:
                    filtered.append(c)
            connections = arrow_conns + filtered

        # Projection profiles for layout inference
        h_prof, v_prof = self._compute_projection_profiles(otsu_bin)
        row_bounds, col_bounds = self._detect_grid_from_profiles(h_prof, v_prof)
        self._techniques_used.append("projection_profiles")

        layout = self._infer_layout(elements, w, h)
        diagram_type = self._infer_diagram_type(
            elements, connections, text_content, layout, w, h,
        )
        return {
            "elements": elements,
            "connections": connections,
            "layout": layout,
            "diagram_type": diagram_type,
            "chart_data_series": [],
        }

    def _analyze_screenshot(
        self, gray, rgb, text_content, text_boxes, palette, w, h,
    ) -> dict:
        """Screenshot strategy: UI layout parser.

        Instead of generic contour detection, segments the page into
        horizontal bands → columns → cells, producing a hierarchical
        description detailed enough for an LLM to recreate the page.
        """
        # Filter OCR garbage before any processing
        clean_texts, clean_boxes = self._filter_ocr_garbage(
            text_content, text_boxes,
        )

        bands = self._detect_page_bands(gray, rgb, w, h, clean_boxes)
        logger.info(f"[ML] Detected {len(bands)} page bands")

        # ── Uniform-page fallback (≤2 bands) ─────────────────────────
        if len(bands) <= 2:
            # Detect contours for alignment check
            blurred = cv2.GaussianBlur(gray, (7, 7), 0)
            _thresh = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 15, 4,
            )
            _kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            _closed = cv2.morphologyEx(
                _thresh, cv2.MORPH_CLOSE, _kern, iterations=2,
            )
            cnts, _ = cv2.findContours(
                _closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
            )
            img_area = w * h
            _min_a = max(
                int(img_area * self.screenshot_min_area_ratio), 50,
            )
            contour_bboxes = [
                cv2.boundingRect(c) for c in cnts
                if cv2.contourArea(c) >= _min_a
            ]

            alignment = self._detect_layout_alignment(
                clean_boxes, contour_bboxes, w, h,
            )
            logger.info(
                f"[ML] Uniform page detected, layout: {alignment}"
            )

            elems, conns, lines, suppressed = self._analyze_uniform_page(
                gray, rgb, clean_boxes, palette, w, h, alignment,
            )

            full_text = "\n".join(lines)
            # Exclude suppressed text (Indic garbage) from OCR dump
            dump_texts = [
                t for t in clean_texts if t not in suppressed
            ]
            if dump_texts:
                full_text += "\n\nALL OCR TEXT (reading order):\n"
                for txt in dump_texts:
                    full_text += f"  \u2022 {txt}\n"
            full_text += "\nCOLOR PALETTE:\n"
            for c in palette:
                full_text += f"  {_nearest_color_name(c)} ({c})\n"

            return {
                "elements": elems,
                "connections": conns,
                "layout": f"webpage ({alignment})",
                "diagram_type": "ui_screenshot",
                "chart_data_series": [],
                "_full_textual_representation": full_text,
            }

        # ── Multi-band path (complex pages like Amazon) ──────────────
        # Use cleaned text boxes for the rest of the method
        text_boxes = clean_boxes
        text_content = clean_texts

        elements: list[dict] = []
        connections: list[str] = []
        layout_lines: list[str] = [
            "NOTE: Everything below describes the STRUCTURE of the page.",
            "Only text inside double-quotes (\"...\") is actual visible text.",
            "Section names, coordinates, and labels like HEADER/NAVIGATION",
            "are structural metadata — do NOT render them as visible content.",
            "",
            f"PAGE LAYOUT ({w} x {h} pixels)",
            f"Background: {_nearest_color_name(palette[0])} ({palette[0]})",
            "",
        ]

        # Median text height for font-size classification
        if text_boxes:
            all_heights = sorted(tb.h for tb in text_boxes)
            median_th = all_heights[len(all_heights) // 2]
        else:
            median_th = 20

        def _text_size_label(tb_h: int) -> str:
            """Classify text as heading/body/small based on height."""
            if tb_h > median_th * 1.8:
                return "HEADING"
            if tb_h > median_th * 1.2:
                return "subheading"
            if tb_h < median_th * 0.6:
                return "small"
            return "body"

        def _describe_empty_band(
            band_rgb: np.ndarray, band_h: int, brightness: float,
        ) -> str:
            """Describe a band with no OCR text (image-only or spacer)."""
            # Check color variance to distinguish image from solid spacer
            color_std = float(np.mean(np.std(
                band_rgb.reshape(-1, 3).astype(float), axis=0,
            )))
            if color_std > 35:
                return "[IMAGE/BANNER] rich visual content (photograph or graphic)"
            if band_h < h * 0.03:
                return "[DIVIDER] thin separator line"
            if brightness > 200:
                return "[SPACER] blank white space"
            return "[VISUAL BLOCK] colored panel, possibly decorative"

        def _group_into_blocks(
            texts: list, col_x0: int, col_x1: int,
        ) -> list[list]:
            """Group text boxes into visual blocks by vertical proximity.

            Text boxes close together vertically (gap < 1.5x median height)
            are grouped into a single visual block (card, section, etc.).
            """
            if not texts:
                return []
            blocks: list[list] = [[texts[0]]]
            gap_threshold = max(median_th * 1.5, 15)
            for tb in texts[1:]:
                prev = blocks[-1][-1]
                gap = tb.y - (prev.y + prev.h)
                if gap > gap_threshold:
                    blocks.append([tb])
                else:
                    blocks[-1].append(tb)
            return blocks

        for band_idx, band in enumerate(bands, 1):
            y0, y1, bg_hex, band_type = (
                band["y0"], band["y1"], band["bg_color"], band["type"],
            )
            band_h = y1 - y0
            band_name = f"row_{band_idx}_{band_type}"
            bg_name = _nearest_color_name(bg_hex)
            brightness = band.get("brightness", 128)

            # Collect text boxes that fall in this band
            band_texts = [
                tb for tb in text_boxes
                if y0 <= tb.cy < y1
            ]
            band_texts.sort(key=lambda tb: (tb.y, tb.x))

            # Detect columns within the band
            band_rgb = rgb[y0:y1, :, :]
            band_gray = gray[y0:y1, :]
            columns = self._detect_columns_in_band(
                band_gray, band_rgb, band_texts, w, band_h, y0,
            )

            # Band header line — no row numbers to avoid LLMs
            # rendering them as visible content
            pct = round(band_h / h * 100)
            layout_lines.append(
                f"{'═' * 3} {band_type.upper()} SECTION "
                f"(height: {pct}% of page) {'═' * 3}"
            )
            layout_lines.append(
                f"Background: {bg_name} ({bg_hex})"
            )

            band_elem = {
                "name": band_name,
                "shape": f"page_band_{band_type}",
                "position": f"row_{band_idx}_full_width",
                "color": bg_hex,
                "size": "large" if band_h > h * 0.15 else "medium",
                "_cx": w // 2, "_cy": (y0 + y1) // 2,
                "_x": 0, "_y": y0, "_bw": w, "_bh": band_h,
            }
            elements.append(band_elem)

            # If no text in the band, describe its visual content
            if not band_texts:
                desc = _describe_empty_band(band_rgb, band_h, brightness)
                layout_lines.append(f"├─ {desc}")
                layout_lines.append("")
                continue

            if len(columns) <= 1:
                # Single-column band — group text into blocks
                blocks = _group_into_blocks(band_texts, 0, w)
                for block in blocks:
                    if len(block) > 1:
                        layout_lines.append("├─ [TEXT GROUP]")
                        for tb in block:
                            size_lbl = _text_size_label(tb.h)
                            layout_lines.append(
                                f"│   {size_lbl}: \"{tb.text}\""
                            )
                    else:
                        tb = block[0]
                        size_lbl = _text_size_label(tb.h)
                        layout_lines.append(
                            f"├─ {size_lbl}: \"{tb.text}\""
                        )
            else:
                # Multi-column band — describe by position, not number
                n_cols = len(columns)
                _pos_labels = {
                    1: "left", 2: "center-left", 3: "center-right", 4: "right",
                }
                for col_idx, col in enumerate(columns, 1):
                    cx0, cx1, col_texts, has_image = (
                        col["x0"], col["x1"], col["texts"], col["has_image"],
                    )
                    col_name = f"row{band_idx}_col{col_idx}"
                    col_w = cx1 - cx0
                    col_pct = round(col_w / w * 100)

                    if n_cols == 1:
                        pos_label = "full-width"
                    elif n_cols == 2:
                        pos_label = "left-half" if col_idx == 1 else "right-half"
                    elif n_cols == 3:
                        pos_label = ["left-third", "center-third", "right-third"][col_idx - 1]
                    else:
                        pos_label = _pos_labels.get(col_idx, f"col-{col_idx}")

                    layout_lines.append(
                        f"  ┌─ {pos_label} column "
                        f"(width: {col_pct}% of page) ─┐"
                    )

                    col_elem = {
                        "name": col_name,
                        "shape": "column_section",
                        "position": f"row_{band_idx}_col_{col_idx}",
                        "color": bg_hex,
                        "size": "medium",
                        "_cx": (cx0 + cx1) // 2,
                        "_cy": (y0 + y1) // 2,
                        "_x": cx0, "_y": y0,
                        "_bw": cx1 - cx0, "_bh": band_h,
                    }
                    elements.append(col_elem)
                    connections.append(
                        f"{band_name} contains {col_name}"
                    )

                    if has_image:
                        layout_lines.append(
                            "  │ [IMAGE REGION] photograph/graphic"
                        )

                    # Group text into visual blocks within this column
                    blocks = _group_into_blocks(col_texts, cx0, cx1)
                    for block in blocks:
                        if len(block) > 1:
                            layout_lines.append("  │ [CARD/GROUP]")
                            for tb in block:
                                size_lbl = _text_size_label(tb.h)
                                layout_lines.append(
                                    f"  │   {size_lbl}: \"{tb.text}\""
                                )
                        elif block:
                            tb = block[0]
                            size_lbl = _text_size_label(tb.h)
                            layout_lines.append(
                                f"  │ {size_lbl}: \"{tb.text}\""
                            )

                    if not col_texts and not has_image:
                        # Empty column — describe visually
                        col_rgb = band_rgb[:, cx0:cx1, :]
                        col_desc = _describe_empty_band(
                            col_rgb, band_h, brightness,
                        )
                        layout_lines.append(f"  │ {col_desc}")

                    layout_lines.append(f"  └{'─' * 40}┘")

            layout_lines.append("")

        # Build full_textual_representation directly
        full_text = "\n".join(layout_lines)

        # Add an OCR dump section for completeness
        if text_content:
            full_text += "\n\nALL OCR TEXT (reading order):\n"
            for txt in text_content:
                full_text += f"  • {txt}\n"

        full_text += f"\nCOLOR PALETTE:\n"
        for c in palette:
            full_text += f"  {_nearest_color_name(c)} ({c})\n"

        return {
            "elements": elements,
            "connections": connections,
            "layout": "webpage",
            "diagram_type": "ui_screenshot",
            "chart_data_series": [],
            "_full_textual_representation": full_text,
        }

    # ── Uniform-page fallback (centered / simple layouts) ─────────────

    def _analyze_uniform_page(
        self,
        gray: np.ndarray,
        rgb: np.ndarray,
        text_boxes: list,
        palette: list[str],
        w: int,
        h: int,
        alignment: str,
    ) -> tuple[list[dict], list[str], list[str], set[str]]:
        """Fallback parser for uniform-color pages (e.g. Google homepage).

        Uses contour detection to find UI elements (search bars, buttons,
        icons) and clusters them + text into virtual rows.

        Returns (elements, connections, layout_lines, suppressed_texts).
        """
        image_area = w * h
        min_area = max(int(image_area * self.screenshot_min_area_ratio), 50)

        # ── Step 1: Detect UI element contours ───────────────────────
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 15, 4,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(
            thresh, cv2.MORPH_CLOSE, kernel, iterations=2,
        )
        contours_raw, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        # ── Step 2: Classify contours as UI elements ─────────────────
        ui_elements: list[dict] = []
        bboxes: list[tuple[int, int, int, int]] = []
        bbox_aspects: list[float] = []
        _mask = np.zeros(gray.shape, dtype=np.uint8)  # reuse across contours

        for cnt in sorted(contours_raw, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if area < min_area or area > image_area * 0.90:
                continue
            if self._is_photograph_region(cnt, rgb, gray, _mask):
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / bh if bh else 1.0
            if self._is_overlapping(
                x, y, bw, bh, bboxes, 0.70, aspect, bbox_aspects,
            ):
                continue

            shape = _classify_shape(cnt)
            M = cv2.moments(cnt)
            cx = int(M["m10"] / M["m00"]) if M["m00"] else x + bw // 2
            cy = int(M["m01"] / M["m00"]) if M["m00"] else y + bh // 2

            # Average color
            _mask[:] = 0
            cv2.drawContours(_mask, [cnt], -1, 255, -1)
            mean_c = cv2.mean(rgb, mask=_mask)[:3]
            color = (f"#{int(mean_c[0]):02X}{int(mean_c[1]):02X}"
                     f"{int(mean_c[2]):02X}")

            # UI heuristic classification
            relative_area = area / image_area
            h_ratio = bh / h
            centered = abs(cx - w / 2) < w * 0.15

            if (shape == "rectangle" and 3.0 < aspect < 15.0
                    and 0.02 < h_ratio < 0.06 and centered):
                ui_class = "search_bar"
            elif (shape == "rectangle" and 1.5 < aspect < 5.0
                  and relative_area < 0.02):
                ui_class = "button"
            elif shape in ("circle", "ellipse") and relative_area < 0.03:
                ui_class = "icon"
            elif shape == "rectangle" and relative_area > 0.15:
                ui_class = "panel"
            else:
                ui_class = f"ui_{shape}"

            ui_elements.append({
                "type": "ui_contour", "cx": cx, "cy": cy,
                "x": x, "y": y, "bw": bw, "bh": bh,
                "ui_class": ui_class, "color": color,
                "shape": shape, "text": None, "area": area,
            })
            bboxes.append((x, y, bw, bh))
            bbox_aspects.append(aspect)

        # ── Step 2.5: Detect subtle (low-contrast) buttons ─────────
        subtle = self._detect_subtle_elements(
            gray, rgb, palette[0], w, h, bboxes, bbox_aspects,
        )
        ui_elements.extend(subtle)
        if subtle:
            logger.info(
                f"[ML] Uniform page: +{len(subtle)} subtle buttons/panels"
            )

        # ── Step 3: HSV colored regions ────────────────────────────
        hsv_regions = self._detect_colored_regions(
            rgb, gray, w, h, min_area,
        )

        # Step 3.5: Separate text-absorbed vs independent colored contours
        independent_regions, text_color_map = (
            self._merge_colored_contours_with_text(hsv_regions, text_boxes)
        )

        for cnt, hex_color in independent_regions:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            if area < min_area or area > image_area * 0.90:
                continue
            aspect = bw / bh if bh else 1.0
            if self._is_overlapping(
                x, y, bw, bh, bboxes, 0.50, aspect, bbox_aspects,
            ):
                continue
            M = cv2.moments(cnt)
            cx = int(M["m10"] / M["m00"]) if M["m00"] else x + bw // 2
            cy = int(M["m01"] / M["m00"]) if M["m00"] else y + bh // 2
            shape = _classify_shape(cnt)
            relative_area = area / image_area

            if shape in ("circle", "ellipse") and relative_area < 0.05:
                ui_class = "colored_icon"
            elif (shape == "rectangle" and 1.5 < aspect < 5.0
                  and relative_area < 0.02):
                ui_class = "colored_button"
            else:
                ui_class = f"colored_{shape}"

            ui_elements.append({
                "type": "ui_contour", "cx": cx, "cy": cy,
                "x": x, "y": y, "bw": bw, "bh": bh,
                "ui_class": ui_class, "color": hex_color,
                "shape": shape, "text": None, "area": area,
            })
            bboxes.append((x, y, bw, bh))
            bbox_aspects.append(aspect)

        logger.info(
            f"[ML] Uniform page: detected {len(ui_elements)} UI contours"
        )
        if text_color_map:
            logger.info(
                f"[ML] Merged colored contours into "
                f"{len(text_color_map)} text boxes"
            )

        # ── Step 4: Merge with text boxes ────────────────────────────
        all_elems: list[dict] = list(ui_elements)
        for tb_idx, tb in enumerate(text_boxes):
            all_elems.append({
                "type": "text", "cx": tb.cx, "cy": tb.cy,
                "x": tb.x, "y": tb.y, "bw": tb.w, "bh": tb.h,
                "ui_class": "text", "color": "",
                "shape": "text_box", "text": tb.text,
                "area": tb.w * tb.h,
                "_tb_idx": tb_idx,
            })

        elements: list[dict] = []
        connections: list[str] = []
        layout_lines: list[str] = [
            "NOTE: Everything below describes the STRUCTURE of the page.",
            "Only text inside double-quotes (\"...\") is actual visible text.",
            "Section names and labels are structural metadata.",
            "",
            f"PAGE LAYOUT ({w} x {h} pixels) — {alignment} layout",
            f"Background: {_nearest_color_name(palette[0])} ({palette[0]})",
            "",
        ]

        if not all_elems:
            return elements, connections, layout_lines, set()

        # ── Step 5: Cluster into virtual rows by y-position ──────────
        all_elems.sort(key=lambda e: e["cy"])

        median_th = 20
        if text_boxes:
            heights = sorted(tb.h for tb in text_boxes)
            median_th = heights[len(heights) // 2]

        row_gap = max(median_th * 2.5, h * 0.04)

        virtual_rows: list[list[dict]] = [[all_elems[0]]]
        for elem in all_elems[1:]:
            cur_max_bottom = max(
                e["y"] + e["bh"] for e in virtual_rows[-1]
            )
            if elem["cy"] - cur_max_bottom > row_gap:
                virtual_rows.append([elem])
            else:
                virtual_rows[-1].append(elem)

        def _text_size_label(tb_h: int) -> str:
            if tb_h > median_th * 1.8:
                return "HEADING"
            if tb_h > median_th * 1.2:
                return "subheading"
            if tb_h < median_th * 0.6:
                return "small"
            return "body"

        # ── Step 6: Describe each virtual row ────────────────────────
        suppressed_texts: set[str] = set()
        for row_idx, row_elems in enumerate(virtual_rows, 1):
            row_elems.sort(key=lambda e: e["x"])

            row_min_y = min(e["y"] for e in row_elems)
            row_max_y = max(e["y"] + e["bh"] for e in row_elems)
            row_min_x = min(e["x"] for e in row_elems)
            row_max_x = max(e["x"] + e["bw"] for e in row_elems)
            row_h = row_max_y - row_min_y
            row_w = row_max_x - row_min_x

            pct = round(row_h / h * 100)
            row_cx = (row_min_x + row_max_x) / 2
            row_align = ("centered" if abs(row_cx - w / 2) < w * 0.15
                         else "left-aligned")

            # Classify row type
            has_search = any(
                e["ui_class"] == "search_bar" for e in row_elems
            )
            has_button = any(
                "button" in e["ui_class"] for e in row_elems
            )
            has_icon = any("icon" in e["ui_class"] for e in row_elems)
            text_els = [e for e in row_elems if e["type"] == "text"]
            ui_els = [e for e in row_elems if e["type"] == "ui_contour"]

            if has_search:
                row_type = "SEARCH"
            elif has_button and len(ui_els) >= 2:
                row_type = "BUTTON_ROW"
            elif (has_icon and len(ui_els) >= 1
                  and not text_els and row_min_y < h * 0.4):
                row_type = "LOGO"
            elif (all(e["type"] == "text" for e in row_elems)
                  and row_min_y > h * 0.8):
                row_type = "FOOTER"
            elif all(e["type"] == "text" for e in row_elems):
                row_type = "TEXT_ROW"
            else:
                row_type = "CONTENT"

            layout_lines.append(
                f"{'═' * 3} {row_type} ({row_align}, "
                f"height: {pct}% of page) {'═' * 3}"
            )

            row_name = f"vrow_{row_idx}_{row_type.lower()}"
            elements.append({
                "name": row_name,
                "shape": f"virtual_row_{row_type.lower()}",
                "position": _contour_position(
                    (row_min_x + row_max_x) // 2,
                    (row_min_y + row_max_y) // 2, w, h,
                ),
                "color": palette[0],
                "size": "large" if row_h > h * 0.15 else "medium",
                "_cx": (row_min_x + row_max_x) // 2,
                "_cy": (row_min_y + row_max_y) // 2,
                "_x": row_min_x, "_y": row_min_y,
                "_bw": row_w, "_bh": row_h,
            })

            # Check for Indic script cluster in this row
            is_indic, skip_indices = self._detect_indic_script_clusters(
                row_elems, image_area, row_min_y, h, text_color_map,
            )

            if is_indic:
                # Render non-garbled text normally, suppress Indic
                for ei, elem in enumerate(row_elems):
                    if ei in skip_indices:
                        if elem["type"] == "text":
                            suppressed_texts.add(elem["text"])
                        continue
                    if elem["type"] == "text":
                        size_lbl = _text_size_label(elem["bh"])
                        layout_lines.append(
                            f'├─ {size_lbl}: "{elem["text"]}"'
                        )
                layout_lines.append(
                    "├─ [LANGUAGE LINKS] regional language options"
                )
            else:
                # Build set of expanded bboxes for colorful text
                # so we can suppress contours that are part of logos
                colorful_zones: list[tuple[int, int, int, int]] = []
                for elem in row_elems:
                    if elem["type"] != "text":
                        continue
                    tb_idx = elem.get("_tb_idx")
                    if tb_idx is not None and tb_idx in text_color_map:
                        pad = max(elem["bw"], elem["bh"])
                        colorful_zones.append((
                            elem["x"] - pad,
                            elem["y"] - pad,
                            elem["x"] + elem["bw"] + pad,
                            elem["y"] + elem["bh"] + pad,
                        ))

                for ei, elem in enumerate(row_elems):
                    if elem["type"] == "ui_contour":
                        # Skip contours inside a colorful-text zone
                        # (they're part of the logo, not separate UI)
                        in_logo = False
                        for zx0, zy0, zx1, zy1 in colorful_zones:
                            if (zx0 <= elem["cx"] <= zx1
                                    and zy0 <= elem["cy"] <= zy1):
                                in_logo = True
                                break
                        if in_logo:
                            continue

                        c_name = _nearest_color_name(elem["color"])
                        e_name = (
                            f"{elem['ui_class']}_{len(elements)+1}"
                        )
                        layout_lines.append(
                            f"├─ [{elem['ui_class'].upper()}] "
                            f"{c_name} ({elem['color']}), "
                            f"{elem['bw']}x{elem['bh']}px"
                        )
                        elements.append({
                            "name": e_name,
                            "shape": elem["ui_class"],
                            "position": _contour_position(
                                elem["cx"], elem["cy"], w, h,
                            ),
                            "color": elem["color"],
                            "size": (
                                "large"
                                if elem["area"] > image_area * 0.05
                                else "medium"
                                if elem["area"] > image_area * 0.01
                                else "small"
                            ),
                            "_cx": elem["cx"],
                            "_cy": elem["cy"],
                            "_x": elem["x"], "_y": elem["y"],
                            "_bw": elem["bw"],
                            "_bh": elem["bh"],
                        })
                        connections.append(
                            f"{row_name} contains {e_name}"
                        )
                    else:
                        # Text element — check for absorbed colors
                        size_lbl = _text_size_label(elem["bh"])
                        tb_idx = elem.get("_tb_idx")
                        if (tb_idx is not None
                                and tb_idx in text_color_map):
                            colors = text_color_map[tb_idx]
                            unique = list(dict.fromkeys(colors))
                            color_desc = ", ".join(
                                f"{_nearest_color_name(c)} ({c})"
                                for c in unique
                            )
                            layout_lines.append(
                                f'├─ {size_lbl}: "{elem["text"]}" '
                                f"(colorful text: {color_desc})"
                            )
                        else:
                            layout_lines.append(
                                f'├─ {size_lbl}: '
                                f'"{elem["text"]}"'
                            )

            layout_lines.append("")

        # Row-to-row reading order
        row_names = [
            e["name"] for e in elements
            if e["name"].startswith("vrow_")
        ]
        for i in range(len(row_names) - 1):
            connections.append(
                f"{row_names[i]} -> {row_names[i + 1]} [below]"
            )

        return elements, connections, layout_lines, suppressed_texts

    # ── Page band detection ──────────────────────────────────────────

    @staticmethod
    def _detect_page_bands(
        gray: np.ndarray, rgb: np.ndarray, w: int, h: int,
        text_boxes: list | None = None,
    ) -> list[dict]:
        """Segment a screenshot into horizontal bands by color transitions.

        Web pages are structured as horizontal rows (header, nav, banner,
        content sections, footer). This detects boundaries by measuring
        row-by-row average color and finding significant transitions.
        Uses text_boxes (if provided) for smarter band classification.
        """
        # Compute average color per row (subsample every 2px for speed)
        step = max(1, h // 500)
        row_colors = np.zeros((h, 3), dtype=np.float32)
        for y in range(0, h, step):
            row_colors[y] = np.mean(rgb[y, :, :], axis=0)
            # Fill skipped rows
            for dy in range(1, step):
                if y + dy < h:
                    row_colors[y + dy] = row_colors[y]

        # Compute color difference between consecutive rows
        diffs = np.zeros(h)
        for y in range(1, h):
            diffs[y] = np.linalg.norm(row_colors[y] - row_colors[y - 1])

        # Smooth to avoid noise
        kernel_size = max(3, h // 100)
        if kernel_size % 2 == 0:
            kernel_size += 1
        smoothed = cv2.GaussianBlur(
            diffs.astype(np.float32).reshape(-1, 1),
            (kernel_size, 1), 0,
        ).flatten()

        # Find peaks in the diff signal — these are band boundaries
        threshold = np.percentile(smoothed[smoothed > 0], 75) if np.any(smoothed > 0) else 5.0
        threshold = max(threshold, 3.0)

        boundaries = [0]
        min_band_height = max(20, h // 50)
        for y in range(min_band_height, h - min_band_height):
            if smoothed[y] > threshold:
                # Check it's a local peak
                window = smoothed[max(0, y - 5):y + 6]
                if smoothed[y] >= np.max(window) - 0.5:
                    if y - boundaries[-1] >= min_band_height:
                        boundaries.append(y)
        boundaries.append(h)

        # Keywords for text-aware classification
        _NAV_KW = frozenset({
            "home", "menu", "deals", "sell", "cart", "orders",
            "account", "lists", "returns", "bestsellers", "buy",
            "browse", "categories", "fresh", "prime", "today",
            "gift", "pay", "player", "history", "rufus",
        })
        _SEARCH_KW = frozenset({
            "search", "find", "deliver", "location", "address",
            "pin", "zip",
        })
        _FOOTER_KW = frozenset({
            "copyright", "privacy", "terms", "conditions", "contact",
            "about", "help", "©", "back to top", "sign in", "policy",
        })

        tboxes = text_boxes or []

        # Build band descriptors
        bands: list[dict] = []
        for i in range(len(boundaries) - 1):
            y0, y1 = boundaries[i], boundaries[i + 1]
            if y1 - y0 < min_band_height:
                continue

            # Background color = median of the band
            band_pixels = rgb[y0:y1, :, :]
            median_color = np.median(
                band_pixels.reshape(-1, 3), axis=0,
            ).astype(int)
            bg_hex = (f"#{median_color[0]:02X}{median_color[1]:02X}"
                      f"{median_color[2]:02X}")

            # Core features for classification
            brightness = (0.299 * median_color[0]
                          + 0.587 * median_color[1]
                          + 0.114 * median_color[2])
            relative_y = (y0 + y1) / 2 / h
            band_h = y1 - y0

            # Collect text in this band for keyword matching
            band_words: set[str] = set()
            for tb in tboxes:
                if y0 <= tb.cy < y1:
                    for word in tb.text.lower().split():
                        band_words.add(re.sub(r"[^a-z]", "", word))

            nav_hits = len(band_words & _NAV_KW)
            search_hits = len(band_words & _SEARCH_KW)
            footer_hits = len(band_words & _FOOTER_KW)

            # ── Classification logic ─────────────────────────────
            # Very first thin band (< 3% page) → likely browser chrome
            if i == 0 and band_h < h * 0.03:
                band_type = "browser_chrome"
            # Top region with search keywords or logo → header/search bar
            elif relative_y < 0.15 and (search_hits >= 1 or "amazon" in band_words or "google" in band_words):
                band_type = "header"
            # Top dark bar with nav keywords → navigation
            elif relative_y < 0.20 and brightness < 100 and nav_hits >= 2:
                band_type = "navigation"
            # Top dark bar without nav keywords → header
            elif relative_y < 0.15 and brightness < 80:
                band_type = "header"
            # Any band with many nav keywords → navigation
            elif nav_hits >= 3:
                band_type = "navigation"
            # Footer by position or keywords
            elif relative_y > 0.90 or (relative_y > 0.80 and footer_hits >= 1):
                band_type = "footer"
            # Tall colorful band → likely banner/hero
            elif band_h > h * 0.20 and brightness > 100 and brightness < 200:
                band_type = "hero_banner"
            # Light band → content
            elif brightness > 200:
                band_type = "content"
            # Dark band → dark section
            elif brightness < 80:
                band_type = "dark_section"
            # Colored band (medium brightness) → promotional section
            elif band_h > h * 0.05:
                band_type = "promotional"
            else:
                band_type = "section"

            bands.append({
                "y0": y0, "y1": y1,
                "bg_color": bg_hex,
                "type": band_type,
                "brightness": brightness,
            })

        # Merge adjacent bands of the same type and similar color
        if len(bands) > 1:
            merged: list[dict] = [bands[0]]
            for b in bands[1:]:
                prev = merged[-1]
                color_diff = sum(
                    abs(int(b["bg_color"][i:i+2], 16) - int(prev["bg_color"][i:i+2], 16))
                    for i in (1, 3, 5)
                )
                if prev["type"] == b["type"] and color_diff < 40:
                    prev["y1"] = b["y1"]
                else:
                    merged.append(b)
            bands = merged

        return bands

    @staticmethod
    def _detect_layout_alignment(
        text_boxes: list,
        contour_bboxes: list[tuple[int, int, int, int]],
        w: int,
        h: int,
    ) -> str:
        """Detect centered vs full-width vs left-aligned page layout."""
        if not text_boxes and not contour_bboxes:
            return "full-width"

        left_edges: list[int] = []
        right_edges: list[int] = []

        for tb in text_boxes:
            left_edges.append(tb.x)
            right_edges.append(tb.x + tb.w)

        for x, y, bw, bh in contour_bboxes:
            left_edges.append(x)
            right_edges.append(x + bw)

        if not left_edges:
            return "full-width"

        # Trim outermost 10% on each side to ignore outliers
        left_sorted = sorted(left_edges)
        right_sorted = sorted(right_edges)
        n = len(left_sorted)
        trim = min(max(1, n // 10), n - 1)

        content_left = left_sorted[trim]
        content_right = (right_sorted[-(trim + 1)]
                         if trim + 1 <= n else right_sorted[-1])

        content_width = content_right - content_left
        content_center = (content_left + content_right) / 2

        if content_width < w * 0.70 and abs(content_center - w / 2) < w * 0.10:
            return "centered"
        if content_width > w * 0.85:
            return "full-width"
        return "left-aligned"

    @staticmethod
    def _detect_columns_in_band(
        band_gray: np.ndarray, band_rgb: np.ndarray,
        band_texts: list, w: int, band_h: int, band_y0: int,
    ) -> list[dict]:
        """Detect vertical columns within a horizontal band.

        Uses vertical edge projection and text x-position clustering
        to find column boundaries.
        """
        if band_h < 30 or not band_texts:
            return [{"x0": 0, "x1": w, "texts": band_texts, "has_image": False}]

        # Approach: cluster text x-positions to find columns
        # Group texts by x-position into bins
        bin_width = max(w // 20, 30)
        x_bins: dict[int, list] = {}
        for tb in band_texts:
            bin_idx = tb.cx // bin_width
            x_bins.setdefault(bin_idx, []).append(tb)

        if len(x_bins) <= 1:
            return [{"x0": 0, "x1": w, "texts": band_texts, "has_image": False}]

        # Also use vertical edge detection to confirm column boundaries
        edges = cv2.Canny(band_gray, 30, 100)
        v_profile = np.sum(edges, axis=0).astype(float)
        # Smooth
        v_smooth = cv2.GaussianBlur(
            v_profile.reshape(1, -1).astype(np.float32),
            (1, max(3, w // 50) | 1), 0,
        ).flatten()

        # Find column boundaries: look for x positions where both
        # text density and edge density are low
        text_density = np.zeros(w, dtype=float)
        for tb in band_texts:
            x_start = max(0, tb.x)
            x_end = min(w, tb.x + tb.w)
            text_density[x_start:x_end] += 1.0

        # Combined signal: low text + low edges = column gap
        gap_signal = np.maximum(text_density, 0) + v_smooth / max(v_smooth.max(), 1) * 2

        # Find valleys in gap_signal
        min_col_width = max(w // 8, 100)
        gap_threshold = np.percentile(gap_signal, 15)

        # Scan for gaps wider than bin_width
        column_boundaries = [0]
        in_gap = False
        gap_start = 0
        for x in range(w):
            if gap_signal[x] <= gap_threshold:
                if not in_gap:
                    gap_start = x
                    in_gap = True
            else:
                if in_gap and x - gap_start > bin_width // 2:
                    gap_center = (gap_start + x) // 2
                    if gap_center - column_boundaries[-1] >= min_col_width:
                        column_boundaries.append(gap_center)
                in_gap = False
        column_boundaries.append(w)

        if len(column_boundaries) <= 2:
            return [{"x0": 0, "x1": w, "texts": band_texts, "has_image": False}]

        # Build column descriptors
        columns: list[dict] = []
        for i in range(len(column_boundaries) - 1):
            cx0 = column_boundaries[i]
            cx1 = column_boundaries[i + 1]
            col_texts = [
                tb for tb in band_texts
                if cx0 <= tb.cx < cx1
            ]
            col_texts.sort(key=lambda tb: (tb.y, tb.x))

            # Check for photograph regions in this column
            col_region = band_rgb[:, cx0:cx1, :]
            col_gray = band_gray[:, cx0:cx1]
            has_image = False
            if col_region.size > 0:
                color_std = float(np.mean(np.std(
                    col_region.reshape(-1, 3).astype(float), axis=0,
                )))
                gray_std = float(np.std(col_gray))
                has_image = gray_std > 45 and color_std > 25

            columns.append({
                "x0": cx0, "x1": cx1,
                "texts": col_texts,
                "has_image": has_image,
            })

        return columns

    def _analyze_document(
        self, gray, rgb, text_content, text_boxes, palette, w, h,
    ) -> dict:
        """Document strategy: reading-order text extraction with paragraph grouping."""
        sorted_boxes = sorted(text_boxes, key=lambda tb: (tb.y // max(h // 20, 1), tb.x))

        # Group into paragraphs by vertical gap
        paragraphs: list[list[_TextBox]] = []
        current_para: list[_TextBox] = []
        for tb in sorted_boxes:
            if current_para:
                prev = current_para[-1]
                gap = tb.y - (prev.y + prev.h)
                avg_h = np.mean([b.h for b in current_para])
                if gap > avg_h * 1.5:
                    paragraphs.append(current_para)
                    current_para = []
            current_para.append(tb)
        if current_para:
            paragraphs.append(current_para)

        # Detect columns
        n_columns = 1
        if text_boxes:
            x_bins = Counter(round(tb.x / max(w // 10, 1)) for tb in text_boxes)
            n_columns = max(len([c for c in x_bins.values() if c >= 2]), 1)

        # Build elements from paragraphs
        elements: list[dict] = []
        for idx, para in enumerate(paragraphs):
            text = " ".join(tb.text for tb in para)
            min_x = min(tb.x for tb in para)
            min_y = min(tb.y for tb in para)
            max_x = max(tb.x + tb.w for tb in para)
            max_y = max(tb.y + tb.h for tb in para)
            cx = (min_x + max_x) // 2
            cy = (min_y + max_y) // 2
            pos = _contour_position(cx, cy, w, h)
            area = (max_x - min_x) * (max_y - min_y)
            size = "large" if area > (w * h * 0.1) else (
                "medium" if area > (w * h * 0.02) else "small"
            )
            elements.append({
                "name": text[:60] + ("..." if len(text) > 60 else ""),
                "shape": "text_block",
                "position": pos,
                "color": "",
                "size": size,
                "_cx": cx,
                "_cy": cy,
                "_full_text": text,
            })

        connections = []
        for i in range(len(elements) - 1):
            connections.append(
                f"{elements[i]['name'][:30]} -> {elements[i + 1]['name'][:30]} "
                f"[reading order]"
            )

        layout = f"{n_columns}-column" if n_columns > 1 else "single-column"
        return {
            "elements": elements,
            "connections": connections,
            "layout": layout,
            "diagram_type": "document",
            "chart_data_series": [],
        }

    def _analyze_table(
        self, gray, rgb, text_content, text_boxes, palette, w, h,
    ) -> dict:
        """Table strategy: grid line detection and cell reconstruction."""
        # Extract horizontal lines via morphological operations
        inv = cv2.adaptiveThreshold(
            cv2.GaussianBlur(gray, (3, 3), 0), 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4,
        )
        h_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(w // 15, 20), 1),
        )
        h_lines_img = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel)

        v_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, max(h // 15, 20)),
        )
        v_lines_img = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel)

        # Find grid intersections
        combined = cv2.bitwise_and(h_lines_img, v_lines_img)
        combined = cv2.dilate(
            combined, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        )
        contours_pts, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        intersections = []
        for cnt in contours_pts:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                intersections.append(
                    (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
                )

        # Cluster into rows/columns
        if len(intersections) >= 4:
            y_coords = sorted(set(
                round(iy / max(h // 50, 1)) * max(h // 50, 1)
                for _, iy in intersections
            ))
            x_coords = sorted(set(
                round(ix / max(w // 50, 1)) * max(w // 50, 1)
                for ix, _ in intersections
            ))
            n_rows = max(len(y_coords) - 1, 1)
            n_cols = max(len(x_coords) - 1, 1)
        elif text_boxes:
            # Fallback: estimate from text distribution
            y_bins = sorted(set(
                round(tb.cy / max(h // 20, 1)) for tb in text_boxes
            ))
            x_bins = sorted(set(
                round(tb.cx / max(w // 10, 1)) for tb in text_boxes
            ))
            n_rows = max(len(y_bins), 1)
            n_cols = max(len(x_bins), 1)
            y_coords = [b * max(h // 20, 1) for b in y_bins]
            x_coords = [b * max(w // 10, 1) for b in x_bins]
        else:
            return {
                "elements": [], "connections": [],
                "layout": "table (unknown)", "diagram_type": "table",
                "chart_data_series": [],
            }

        # Map text to cells
        cells: dict[tuple[int, int], list[str]] = {}
        for tb in text_boxes:
            row = 0
            for ri in range(len(y_coords) - 1):
                if y_coords[ri] <= tb.cy < y_coords[ri + 1]:
                    row = ri
                    break
            else:
                row = max(len(y_coords) - 2, 0)
            col = 0
            for ci in range(len(x_coords) - 1):
                if x_coords[ci] <= tb.cx < x_coords[ci + 1]:
                    col = ci
                    break
            else:
                col = max(len(x_coords) - 2, 0)
            cells.setdefault((row, col), []).append(tb.text)

        elements = []
        for (row, col), cell_texts in sorted(cells.items()):
            cell_text = " ".join(cell_texts)
            elements.append({
                "name": cell_text[:40] + ("..." if len(cell_text) > 40 else ""),
                "shape": "table_cell",
                "position": f"row_{row + 1}_col_{col + 1}",
                "color": "",
                "size": "small",
                "_cx": x_coords[min(col, len(x_coords) - 1)],
                "_cy": y_coords[min(row, len(y_coords) - 1)],
                "_row": row,
                "_col": col,
                "_full_text": cell_text,
            })

        # Row-wise reading order connections
        connections = []
        rows_grouped: dict[int, list[dict]] = {}
        for e in elements:
            rows_grouped.setdefault(e["_row"], []).append(e)
        for row_idx in sorted(rows_grouped):
            row_elems = sorted(rows_grouped[row_idx], key=lambda e: e["_col"])
            for i in range(len(row_elems) - 1):
                connections.append(
                    f"{row_elems[i]['name'][:25]} -> "
                    f"{row_elems[i + 1]['name'][:25]} [same row]"
                )

        return {
            "elements": elements,
            "connections": connections,
            "layout": f"table ({n_rows} rows x {n_cols} cols)",
            "diagram_type": "table",
            "chart_data_series": [],
        }

    def _analyze_code(
        self, gray, rgb, text_content, text_boxes, palette, w, h,
    ) -> dict:
        """Code screenshot strategy: reconstruct code lines, detect language."""
        sorted_boxes = sorted(text_boxes, key=lambda tb: (tb.y, tb.x))

        # Group into code lines by vertical overlap
        code_lines: list[str] = []
        current_line_boxes: list[_TextBox] = []
        for tb in sorted_boxes:
            if current_line_boxes:
                prev = current_line_boxes[-1]
                overlap = (
                    min(prev.y + prev.h, tb.y + tb.h)
                    - max(prev.y, tb.y)
                )
                if overlap > min(prev.h, tb.h) * 0.5:
                    current_line_boxes.append(tb)
                else:
                    line_text = " ".join(
                        b.text for b in sorted(current_line_boxes, key=lambda b: b.x)
                    )
                    code_lines.append(line_text)
                    current_line_boxes = [tb]
            else:
                current_line_boxes.append(tb)
        if current_line_boxes:
            code_lines.append(" ".join(
                b.text for b in sorted(current_line_boxes, key=lambda b: b.x)
            ))

        # Detect language
        all_code = "\n".join(code_lines).lower()
        language = "unknown"
        lang_signals = {
            "python": ["def ", "import ", "self.", "elif", "print(", "__init__"],
            "javascript": ["const ", "let ", "function ", "=>", "console.log"],
            "java": ["public class", "public static", "system.out", "void "],
            "c_cpp": ["#include", "int main", "printf(", "std::"],
            "html": ["<div", "<html", "<body", "class="],
            "css": ["margin:", "padding:", "display:", "color:"],
        }
        for lang, patterns in lang_signals.items():
            if sum(1 for p in patterns if p in all_code) >= 2:
                language = lang
                break

        # Elements = structural code blocks
        elements: list[dict] = []
        structural_kw = [
            "def ", "class ", "function ", "public ", "private ",
            "import ", "#include", "const ", "let ", "var ",
        ]
        for i, line in enumerate(code_lines):
            stripped = line.strip().lower()
            if any(kw in stripped for kw in structural_kw):
                elements.append({
                    "name": line.strip()[:60],
                    "shape": "code_block",
                    "position": f"line_{i + 1}",
                    "color": "",
                    "size": "medium",
                    "_cx": w // 2,
                    "_cy": int(h * (i / max(len(code_lines), 1))),
                })

        if not elements:
            elements.append({
                "name": f"code_block ({language}, {len(code_lines)} lines)",
                "shape": "code_block",
                "position": "center",
                "color": "",
                "size": "large",
                "_cx": w // 2,
                "_cy": h // 2,
            })

        connections = []
        for i in range(len(elements) - 1):
            connections.append(
                f"{elements[i]['name'][:30]} -> "
                f"{elements[i + 1]['name'][:30]} [sequential]"
            )

        return {
            "elements": elements,
            "connections": connections,
            "layout": "top-down",
            "diagram_type": f"code_screenshot ({language})",
            "chart_data_series": [],
        }

    def _analyze_meme_text(
        self, gray, rgb, text_content, text_boxes, palette, w, h,
    ) -> dict:
        """Meme/text-heavy strategy: prominent text with spatial context."""
        sorted_boxes = sorted(
            text_boxes, key=lambda tb: tb.w * tb.h, reverse=True,
        )

        elements: list[dict] = []
        for tb in sorted_boxes[:15]:
            pos = _contour_position(tb.cx, tb.cy, w, h)
            area = tb.w * tb.h
            size = "large" if area > (w * h * 0.05) else (
                "medium" if area > (w * h * 0.01) else "small"
            )
            elements.append({
                "name": tb.text,
                "shape": "text_block",
                "position": pos,
                "color": "",
                "size": size,
                "_cx": tb.cx,
                "_cy": tb.cy,
            })

        # Detect background regions
        blurred = cv2.GaussianBlur(gray, (11, 11), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 21, 5,
        )
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            area = cv2.contourArea(cnt)
            if area < w * h * 0.1:
                break
            x, y, bw, bh = cv2.boundingRect(cnt)
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            mc = cv2.mean(rgb, mask=mask)[:3]
            color = f"#{int(mc[0]):02X}{int(mc[1]):02X}{int(mc[2]):02X}"
            elements.append({
                "name": f"background_region_{len(elements) + 1}",
                "shape": "region",
                "position": _contour_position(x + bw // 2, y + bh // 2, w, h),
                "color": color,
                "size": "large",
                "_cx": x + bw // 2,
                "_cy": y + bh // 2,
            })

        connections = []
        text_elems = [e for e in elements if e["shape"] == "text_block"]
        for i in range(len(text_elems) - 1):
            connections.append(
                f"'{text_elems[i]['name'][:25]}' -> "
                f"'{text_elems[i + 1]['name'][:25]}' [reading order]"
            )

        return {
            "elements": elements,
            "connections": connections,
            "layout": self._infer_layout(elements, w, h) if elements else "freeform",
            "diagram_type": "text_heavy_image",
            "chart_data_series": [],
        }

    # ── Main entry point ──────────────────────────────────────────────────

    def run(self, image_path: Path) -> dict:
        """
        ATLAS pipeline: returns a dict with the same keys as
        ImageAnalysis so the caller can build the Pydantic model.
        """
        import time
        t0 = time.perf_counter()

        # Reset per-run state
        self._techniques_used = ["KMeans_color"]
        self._total_contours_found = 0
        self._last_type_confidence = 0.0

        logger.info(f"[ML] Analyzing image: {image_path}")
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise RuntimeError(f"OpenCV could not read: {image_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = img_bgr.shape[:2]

        # ── 1. Shared preprocessing ──────────────────────────────────
        palette, ccv_info = self._extract_palette_with_ccv(img_rgb)
        if not palette:
            palette = ["#000000"]
            ccv_info = []
        self._techniques_used.append("CCV_color_coherence")
        logger.info(f"[ML] Color palette ({len(palette)} colors) with CCV")

        text_content, text_boxes = self._extract_text(img_gray)
        self._techniques_used.append("OCR_pytesseract")
        logger.info(f"[ML] Extracted {len(text_content)} text fragments")

        # ── 2. Image type classification ─────────────────────────────
        image_type = self._classify_image_type(
            img_gray, img_rgb, text_content, text_boxes, w, h,
        )
        self._techniques_used.append("multi_signal_classifier")

        # ── 3. Strategy dispatch ─────────────────────────────────────
        strategy_map = {
            "chart": self._analyze_chart,
            "diagram": self._analyze_diagram,
            "screenshot": self._analyze_screenshot,
            "document": self._analyze_document,
            "table": self._analyze_table,
            "code": self._analyze_code,
            "meme_text": self._analyze_meme_text,
        }
        strategy = strategy_map.get(image_type, self._analyze_diagram)
        result = strategy(
            img_gray, img_rgb, text_content, text_boxes, palette, w, h,
        )

        elements = result["elements"]
        connections = result["connections"]
        layout = result["layout"]
        diagram_type = result["diagram_type"]
        chart_data_series = result.get("chart_data_series", [])

        logger.info(
            f"[ML] Detected {len(elements)} elements, "
            f"{len(connections)} connections"
        )

        # ── 4. Texture analysis ──────────────────────────────────────
        texture_regions: list[dict] = []
        try:
            texture_regions = self._compute_texture_map(img_gray, w, h)
            self._techniques_used.append("LBP_texture")
            logger.info(f"[ML] Texture map: {len(texture_regions)} regions")

            # Per-element texture classification
            from .ml_image_analyzer import classify_texture as _ct
        except Exception:
            pass
        try:
            from ..utils.texture_features import classify_texture as _ct_fn
            for e in elements:
                ex = e.get("_x", 0)
                ey = e.get("_y", 0)
                ebw = e.get("_bw", 0)
                ebh = e.get("_bh", 0)
                if ebw > 10 and ebh > 10:
                    region = img_gray[ey:ey + ebh, ex:ex + ebw]
                    if region.size >= 64:
                        tex_label, _ = _ct_fn(region)
                        e["_texture_label"] = tex_label
        except Exception:
            pass

        # ── 5. Symmetry detection ────────────────────────────────────
        symmetry_type, symmetry_conf = self._detect_symmetry(img_gray, w, h)
        symmetry_info = ""
        if symmetry_type != "none" and symmetry_conf > 0.7:
            symmetry_info = symmetry_type.replace("_", " ")
            self._techniques_used.append("symmetry_detection")
        logger.info(f"[ML] Symmetry: {symmetry_type} ({symmetry_conf:.2f})")

        # ── 6. Build textual representation ──────────────────────────
        title = self._infer_title(text_content, text_boxes, h)
        spatial = self._build_spatial_description(
            elements, connections, w, h, chart_data_series,
        )

        # If the strategy produced its own textual representation
        # (e.g. screenshot layout parser), use it directly
        strategy_full_text = result.get("_full_textual_representation")
        if strategy_full_text:
            full_text = strategy_full_text
        else:
            full_text = self._build_full_representation(
                diagram_type, title, layout, elements, connections,
                text_content, palette, spatial, w, h,
                chart_data_series, image_type,
            )

        # Append texture and symmetry summary to full text
        extra_paras: list[str] = []
        if texture_regions:
            from collections import Counter as _C
            tex_counts = _C(r["texture_type"] for r in texture_regions)
            tex_desc = ", ".join(f"{c} {t}" for t, c in tex_counts.most_common())
            extra_paras.append(
                f"Texture analysis ({len(texture_regions)} regions): {tex_desc}."
            )
        if symmetry_info:
            extra_paras.append(f"The image exhibits {symmetry_info} symmetry.")
        if extra_paras:
            full_text += "\n\n" + " ".join(extra_paras)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"[ML] Analysis complete | Type: {diagram_type} "
            f"({self._last_type_confidence:.0%}) | "
            f"Elements: {len(elements)} | Layout: {layout} | "
            f"{elapsed_ms:.0f}ms"
        )

        # ── 7. Strip internal keys, map to schema ────────────────────
        clean_elements = []
        for e in elements:
            clean = {k: v for k, v in e.items() if not k.startswith("_")}
            # Map internal confidence keys to schema fields
            clean["confidence"] = e.get("_confidence", 0.0)
            clean["shape_confidence"] = e.get("_shape_confidence", 0.0)
            clean["texture_label"] = e.get("_texture_label", "")
            clean["labels"] = e.get("_labels", [])
            clean_elements.append(clean)

        metadata = {
            "processing_time_ms": elapsed_ms,
            "techniques_used": self._techniques_used,
            "analyzer_version": "ATLAS-2.0.0",
            "image_dimensions": (w, h),
            "total_contours_found": self._total_contours_found,
            "total_contours_kept": len(elements),
        }

        return {
            "diagram_type": diagram_type,
            "title": title,
            "layout": layout,
            "elements": clean_elements,
            "connections": connections,
            "text_content": text_content,
            "color_palette": palette,
            "spatial_description": spatial,
            "full_textual_representation": full_text,
            "type_confidence": self._last_type_confidence,
            "color_coherence": ccv_info,
            "texture_regions": texture_regions,
            "symmetry_info": symmetry_info,
            "metadata": metadata,
        }

    # ── Color extraction ─────────────────────────────────────────────────

    def _extract_palette(self, img_rgb: np.ndarray) -> list[str]:
        """Use KMeans clustering to find dominant colors."""
        pixels = img_rgb.reshape(-1, 3).astype(np.float32)
        # Sample for speed on large images
        if len(pixels) > 50_000:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(pixels), 50_000, replace=False)
            pixels = pixels[idx]

        n_clusters = min(self.n_colors, len(pixels))
        if n_clusters == 0:
            return ["#000000"]
        kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        kmeans.fit(pixels)

        # Sort by cluster frequency
        counts = Counter(kmeans.labels_)
        centers = kmeans.cluster_centers_
        sorted_indices = [i for i, _ in counts.most_common()]

        palette: list[str] = []
        for i in sorted_indices:
            r, g, b = centers[i].astype(int)
            palette.append(f"#{r:02X}{g:02X}{b:02X}")
        return palette

    def _extract_palette_with_ccv(
        self, img_rgb: np.ndarray, coherence_threshold: int = 50,
    ) -> tuple[list[str], list[dict]]:
        """KMeans palette extraction enhanced with Color Coherence Vectors.

        For each cluster color, classifies pixels as coherent (in large
        connected regions) or incoherent (scattered). Returns
        (palette_hex_list, ccv_info_list).
        """
        pixels = img_rgb.reshape(-1, 3).astype(np.float32)
        h, w = img_rgb.shape[:2]
        total_pixels = h * w

        if len(pixels) > 50_000:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(pixels), 50_000, replace=False)
            fit_pixels = pixels[idx]
        else:
            fit_pixels = pixels

        n_clusters = min(self.n_colors, len(fit_pixels))
        if n_clusters == 0:
            return ["#000000"], []

        kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        kmeans.fit(fit_pixels)

        # Assign all pixels to clusters
        all_labels = kmeans.predict(pixels).reshape(h, w)
        counts = Counter(all_labels.ravel())
        centers = kmeans.cluster_centers_
        sorted_indices = [i for i, _ in counts.most_common()]

        palette: list[str] = []
        ccv_info: list[dict] = []

        for cluster_idx in sorted_indices:
            r, g, b = centers[cluster_idx].astype(int)
            hex_color = f"#{r:02X}{g:02X}{b:02X}"
            palette.append(hex_color)

            # Build binary mask for this cluster
            cluster_mask = (all_labels == cluster_idx).astype(np.uint8)
            n_comp, comp_labels, stats, _ = cv2.connectedComponentsWithStats(
                cluster_mask, connectivity=8,
            )

            coherent_pixels = 0
            incoherent_pixels = 0
            for comp_idx in range(1, n_comp):  # skip background (0)
                comp_area = stats[comp_idx, cv2.CC_STAT_AREA]
                if comp_area >= coherence_threshold:
                    coherent_pixels += comp_area
                else:
                    incoherent_pixels += comp_area

            cluster_total = coherent_pixels + incoherent_pixels
            ccv_info.append({
                "hex_color": hex_color,
                "name": _nearest_color_name(hex_color),
                "coherent_ratio": coherent_pixels / cluster_total if cluster_total > 0 else 0.0,
                "incoherent_ratio": incoherent_pixels / cluster_total if cluster_total > 0 else 0.0,
                "total_pixel_fraction": cluster_total / total_pixels if total_pixels > 0 else 0.0,
            })

        return palette, ccv_info

    # ── LSD Line Segment Detection (arrow/connection upgrade) ────────────

    @staticmethod
    def _detect_arrows_lsd(
        gray: np.ndarray, rgb: np.ndarray,
        elements: list[dict], w: int, h: int,
    ) -> tuple[list[str], float]:
        """Detect arrows/connections using LSD (Line Segment Detector).

        LSD is parameter-free and returns sub-pixel accurate segments with
        line width, allowing thin connectors to be distinguished from thick
        shape borders. Returns (connections, avg_confidence).
        """
        connections: list[str] = []
        if len(elements) < 2:
            return connections, 0.0

        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines_raw, widths, precisions, nfa = lsd.detect(gray)

        if lines_raw is None:
            return connections, 0.0

        elem_positions = [
            (e.get("_cx", 0), e.get("_cy", 0), e["name"])
            for e in elements
        ]

        diag = math.hypot(w, h)
        snap_radius = diag * 0.08
        min_length = min(w, h) * 0.03
        seen_pairs: set[tuple[str, str]] = set()
        total_conf = 0.0
        n_valid = 0

        for idx, line in enumerate(lines_raw):
            x1, y1, x2, y2 = line[0]
            length = math.hypot(x2 - x1, y2 - y1)
            if length < min_length:
                continue

            # Filter by width: thin lines (< 3px) are likely connectors
            line_width = widths[idx][0] if widths is not None else 1.0
            if line_width > 5.0:
                continue  # thick border, not an arrow

            # Skip lines whose midpoint falls inside an element bbox
            mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
            inside_element = False
            for e in elements:
                ex = e.get("_x", e.get("_cx", 0) - 25)
                ey = e.get("_y", e.get("_cy", 0) - 25)
                ebw = e.get("_bw", 50)
                ebh = e.get("_bh", 50)
                if (ex <= mid_x <= ex + ebw and ey <= mid_y <= ey + ebh):
                    inside_element = True
                    break
            if inside_element:
                continue

            best_start = _find_nearest_element(
                int(x1), int(y1), elem_positions, snap_radius,
            )
            best_end = _find_nearest_element(
                int(x2), int(y2), elem_positions, snap_radius,
            )

            if (best_start is not None and best_end is not None
                    and best_start != best_end):
                pair = (best_start, best_end)
                reverse = (best_end, best_start)
                if pair not in seen_pairs and reverse not in seen_pairs:
                    seen_pairs.add(pair)
                    # Use NFA as confidence proxy (lower = more confident)
                    line_conf = 1.0 - min(abs(nfa[idx][0]) / 10.0, 1.0) if nfa is not None else 0.5
                    connections.append(f"{best_start} -> {best_end} [arrow]")
                    total_conf += line_conf
                    n_valid += 1

        avg_conf = total_conf / n_valid if n_valid > 0 else 0.0
        return connections, avg_conf

    # ── Connected Component Analysis ─────────────────────────────────────

    def _detect_elements_cc(
        self,
        binary: np.ndarray,
        rgb: np.ndarray,
        w: int,
        h: int,
        min_area: int,
    ) -> list[dict]:
        """Detect elements via connectedComponentsWithStats.

        Supplements contour detection — catches filled regions that contour
        detection might miss or fragment.
        """
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8,
        )
        image_area = w * h
        elements: list[dict] = []
        _mask = np.zeros((h, w), dtype=np.uint8)

        for comp_idx in range(1, n_labels):  # skip background
            area = stats[comp_idx, cv2.CC_STAT_AREA]
            if area < min_area or area > image_area * 0.9:
                continue

            x = stats[comp_idx, cv2.CC_STAT_LEFT]
            y = stats[comp_idx, cv2.CC_STAT_TOP]
            bw = stats[comp_idx, cv2.CC_STAT_WIDTH]
            bh = stats[comp_idx, cv2.CC_STAT_HEIGHT]
            cx = int(centroids[comp_idx][0])
            cy = int(centroids[comp_idx][1])

            # Approximate shape from bbox aspect ratio and fill ratio
            fill_ratio = area / (bw * bh) if (bw * bh) > 0 else 0
            aspect = bw / bh if bh > 0 else 1.0

            if fill_ratio > 0.85 and 0.85 <= aspect <= 1.15:
                shape = "square"
            elif fill_ratio > 0.85 and aspect > 1.15:
                shape = "rectangle"
            elif fill_ratio > 0.7:
                shape = "circle" if 0.85 <= aspect <= 1.15 else "ellipse"
            else:
                shape = "irregular"

            # Average color
            _mask[:] = 0
            _mask[labels == comp_idx] = 255
            mean_c = cv2.mean(rgb, mask=_mask)[:3]
            color = f"#{int(mean_c[0]):02X}{int(mean_c[1]):02X}{int(mean_c[2]):02X}"

            size = "large" if area > (image_area * 0.05) else (
                "medium" if area > (image_area * 0.01) else "small"
            )

            idx = len(elements) + 1
            elements.append({
                "name": f"cc_{shape}_{idx}",
                "shape": shape,
                "position": _contour_position(cx, cy, w, h),
                "color": color,
                "size": size,
                "_confidence": fill_ratio,
                "_shape_confidence": fill_ratio,
                "_cx": cx, "_cy": cy,
                "_x": x, "_y": y, "_bw": bw, "_bh": bh,
                "_parent_idx": None, "_depth": 0,
            })

        self._total_contours_found += n_labels - 1
        return elements

    # ── Projection Profiles ──────────────────────────────────────────────

    @staticmethod
    def _compute_projection_profiles(
        binary: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute horizontal and vertical projection histograms.

        h_profile[y] = count of foreground pixels in row y
        v_profile[x] = count of foreground pixels in column x
        """
        h_profile = np.sum(binary > 0, axis=1).astype(np.float32)
        v_profile = np.sum(binary > 0, axis=0).astype(np.float32)
        return h_profile, v_profile

    @staticmethod
    def _detect_grid_from_profiles(
        h_profile: np.ndarray,
        v_profile: np.ndarray,
        min_gap: int = 10,
    ) -> tuple[list[int], list[int]]:
        """Find row and column boundaries from projection profile valleys.

        Returns (row_boundaries, col_boundaries) — y/x coordinates where
        content gaps indicate layout structure.
        """
        def _find_valleys(profile: np.ndarray, min_gap: int) -> list[int]:
            threshold = np.mean(profile) * 0.1
            in_valley = False
            valley_start = 0
            valleys: list[int] = []
            for i, val in enumerate(profile):
                if val <= threshold:
                    if not in_valley:
                        valley_start = i
                        in_valley = True
                else:
                    if in_valley:
                        gap = i - valley_start
                        if gap >= min_gap:
                            valleys.append(valley_start + gap // 2)
                        in_valley = False
            return valleys

        row_bounds = _find_valleys(h_profile, min_gap)
        col_bounds = _find_valleys(v_profile, min_gap)
        return row_bounds, col_bounds

    # ── Symmetry Detection ───────────────────────────────────────────────

    @staticmethod
    def _detect_symmetry(
        gray: np.ndarray, w: int, h: int,
    ) -> tuple[str, float]:
        """Detect bilateral and rotational symmetry.

        Returns (symmetry_type, confidence).
        """
        # Resize for speed
        target = 256
        scale = min(target / w, target / h, 1.0)
        if scale < 1.0:
            small = cv2.resize(
                gray, (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = gray

        sh, sw = small.shape[:2]
        small_f = small.astype(np.float32)

        # Bilateral: horizontal flip correlation
        flipped_h = cv2.flip(small_f, 1)
        corr_h = float(cv2.matchTemplate(
            small_f, flipped_h, cv2.TM_CCOEFF_NORMED,
        )[0][0])

        # Bilateral: vertical flip correlation
        flipped_v = cv2.flip(small_f, 0)
        corr_v = float(cv2.matchTemplate(
            small_f, flipped_v, cv2.TM_CCOEFF_NORMED,
        )[0][0])

        # Rotational: 180-degree
        rotated_180 = cv2.rotate(small_f, cv2.ROTATE_180)
        corr_180 = float(cv2.matchTemplate(
            small_f, rotated_180, cv2.TM_CCOEFF_NORMED,
        )[0][0])

        threshold = 0.7
        results: list[tuple[str, float]] = []

        if corr_h > threshold and corr_v > threshold:
            results.append(("bilateral_both", (corr_h + corr_v) / 2))
        elif corr_h > threshold:
            results.append(("bilateral_vertical", corr_h))
        elif corr_v > threshold:
            results.append(("bilateral_horizontal", corr_v))

        if corr_180 > threshold:
            results.append(("rotational_180", corr_180))

        if not results:
            return "none", max(corr_h, corr_v, corr_180)

        # Pick strongest
        results.sort(key=lambda x: x[1], reverse=True)
        return results[0]

    # ── SLIC Superpixel Segmentation ─────────────────────────────────────

    @staticmethod
    def _segment_with_superpixels(
        rgb: np.ndarray, gray: np.ndarray, w: int, h: int,
        n_segments: int = 200, compactness: float = 10.0,
    ) -> tuple[list[dict], np.ndarray]:
        """Segment image into perceptually meaningful regions using SLIC.

        Returns (region_descriptors, label_map).
        """
        from skimage.segmentation import slic
        from skimage.measure import regionprops

        segments = slic(
            rgb, n_segments=n_segments, compactness=compactness,
            start_label=0, channel_axis=2,
        )

        # Merge similar adjacent superpixels by color
        unique_labels = np.unique(segments)
        regions: list[dict] = []

        for label_id in unique_labels:
            mask = (segments == label_id)
            area = int(np.sum(mask))
            if area < 50:
                continue

            mean_color = rgb[mask].mean(axis=0).astype(int)
            hex_color = f"#{mean_color[0]:02X}{mean_color[1]:02X}{mean_color[2]:02X}"

            ys, xs = np.where(mask)
            cx = int(np.mean(xs))
            cy = int(np.mean(ys))

            regions.append({
                "label": int(label_id),
                "area": area,
                "area_fraction": area / (w * h),
                "cx": cx, "cy": cy,
                "color": hex_color,
                "position": _contour_position(cx, cy, w, h),
            })

        return regions, segments

    # ── Texture Map Computation ──────────────────────────────────────────

    @staticmethod
    def _compute_texture_map(
        gray: np.ndarray, w: int, h: int,
        grid_size: int = 4,
    ) -> list[dict]:
        """Divide image into grid cells and classify texture of each.

        Returns list of TextureRegion-compatible dicts.
        """
        from ..utils.texture_features import classify_texture

        regions: list[dict] = []
        cell_h = h // grid_size
        cell_w = w // grid_size
        region_id = 0

        for row in range(grid_size):
            for col in range(grid_size):
                y0 = row * cell_h
                y1 = min((row + 1) * cell_h, h)
                x0 = col * cell_w
                x1 = min((col + 1) * cell_w, w)

                cell = gray[y0:y1, x0:x1]
                if cell.size < 64:
                    continue

                tex_label, tex_conf = classify_texture(cell)
                cx = (x0 + x1) // 2
                cy = (y0 + y1) // 2
                cell_area = (y1 - y0) * (x1 - x0)

                # Dominant color in cell
                from ..utils.texture_features import compute_glcm_features
                mean_val = int(np.mean(cell))
                dom_color = f"#{mean_val:02X}{mean_val:02X}{mean_val:02X}"

                regions.append({
                    "region_id": region_id,
                    "texture_type": tex_label,
                    "position": _contour_position(cx, cy, w, h),
                    "area_fraction": cell_area / (w * h),
                    "dominant_color": dom_color,
                })
                region_id += 1

        return regions

    # ── Chart pre-classification ─────────────────────────────────────────

    @staticmethod
    def _is_chart_image(
        gray: np.ndarray, rgb: np.ndarray,
        text_content: list[str], w: int, h: int,
    ) -> float:
        """Score how likely the image is a chart/plot using visual + text signals.

        Returns a raw numeric score (higher = more chart-like).

        Visual signals:
          - Dominant straight lines (Hough transform) — axes, grid lines
          - Large uniform background regions (chart panels)
          - Thin colored lines against a neutral background

        Text signals (generic, not domain-specific):
          - Metric patterns: "word: 0.xxx" or "word: xx%"
          - Axis-like single words at image edges
          - Numeric tick labels
        """
        score = 0.0

        # --- Visual: detect long straight lines (axes / grid) ---
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=100,
            minLineLength=int(min(w, h) * 0.25), maxLineGap=10,
        )
        n_long_lines = 0 if lines is None else len(lines)
        if n_long_lines >= 4:
            score += 2.0
        elif n_long_lines >= 2:
            score += 1.0

        # --- Visual: check for large uniform background (chart panel) ---
        # If >60% of pixels are within a narrow intensity range → likely a
        # chart with a solid background.
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        top_bin_ratio = hist.max() / hist.sum()
        if top_bin_ratio > 0.15:  # single color dominates
            score += 1.0

        # --- Text: metric patterns like "Acc: 0.723", "F1: 0.88", "72%" ---
        all_text = " ".join(text_content).lower()
        metric_hits = len(re.findall(
            r"\b\w+[:\s]+\d+\.\d+\b", all_text
        ))
        pct_hits = len(re.findall(r"\d+\.?\d*\s*%", all_text))
        if metric_hits >= 2 or pct_hits >= 2:
            score += 2.0
        elif metric_hits >= 1 or pct_hits >= 1:
            score += 1.0

        # --- Text: chart vocabulary (generic, not domain-specific) ---
        chart_words = {
            "loss", "accuracy", "epochs", "epoch", "baseline",
            "training", "validation", "test", "score", "precision",
            "recall", "error", "rate", "performance", "comparison",
            "legend", "plot", "chart", "graph", "figure",
            "dataset", "model", "pipeline", "benchmark",
            "axis", "x-axis", "y-axis",
        }
        words_found = set(re.findall(r"[a-z]{3,}", all_text))
        chart_word_hits = len(words_found & chart_words)
        if chart_word_hits >= 3:
            score += 2.0
        elif chart_word_hits >= 1:
            score += 1.0

        # --- Text: numeric tick-label pattern (several bare numbers) ---
        bare_numbers = re.findall(r"(?<!\w)\d+(?!\w)", all_text)
        if len(bare_numbers) >= 3:
            score += 1.0

        # Penalty: dark backgrounds are more likely screenshots, not charts
        border_brightness = (
            np.mean(gray[:5, :]) + np.mean(gray[-5:, :])
            + np.mean(gray[:, :5]) + np.mean(gray[:, -5:])
        ) / 4
        if border_brightness < 60:
            score -= 1.5

        logger.debug(f"[ML] Chart score: {score:.1f} "
                     f"(lines={n_long_lines}, metrics={metric_hits}, "
                     f"chart_words={chart_word_hits})")

        return score

    # ── Image type classification ─────────────────────────────────────────

    def _classify_image_type(
        self,
        gray: np.ndarray,
        rgb: np.ndarray,
        text_content: list[str],
        text_boxes: list[_TextBox],
        w: int,
        h: int,
    ) -> str:
        """Classify image into one of _IMAGE_TYPES using multi-signal scoring.

        Signals: text density, code patterns, grid lines, UI rectangles,
        chart heuristics, and text-to-shape ratio.
        """
        all_text = " ".join(text_content).lower()
        all_words = set(re.findall(r"[a-z]{3,}", all_text))

        # ── Shared feature extraction ─────────────────────────────────
        total_chars = sum(len(t) for t in text_content)
        text_density = total_chars / (w * h) if (w * h) > 0 else 0

        border_brightness = (
            np.mean(gray[:5, :]) + np.mean(gray[-5:, :])
            + np.mean(gray[:, :5]) + np.mean(gray[:, -5:])
        ) / 4

        # Hough lines for table/grid detection
        edges = cv2.Canny(gray, 50, 150)
        lines_p = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=80,
            minLineLength=int(min(w, h) * 0.15), maxLineGap=10,
        )
        h_lines_count = 0
        v_lines_count = 0
        if lines_p is not None:
            for line in lines_p:
                x1, y1, x2, y2 = line[0]
                angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
                if angle < 10 or angle > 170:
                    h_lines_count += 1
                elif 80 < angle < 100:
                    v_lines_count += 1

        # Small filled rectangles for screenshot detection
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 3,
        )
        contours_ext, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        small_rect_count = 0
        for cnt in contours_ext:
            area = cv2.contourArea(cnt)
            if area < (w * h * 0.0001) or area > (w * h * 0.05):
                continue
            x_, y_, bw_, bh_ = cv2.boundingRect(cnt)
            fill = area / (bw_ * bh_) if (bw_ * bh_) else 0
            aspect = bw_ / bh_ if bh_ else 1
            if 0.3 < aspect < 8.0 and fill > 0.7:
                small_rect_count += 1

        # ── Per-type scoring ──────────────────────────────────────────

        # Chart — graduated score from raw chart signals
        chart_raw = self._is_chart_image(gray, rgb, text_content, w, h)
        chart_score = chart_raw if chart_raw >= 3.5 else chart_raw * 0.3

        # Code
        code_token_hits = sum(
            1 for t in text_content
            for kw in _CODE_KEYWORDS
            if kw in t.lower().split()
        )
        indented_lines = sum(1 for t in text_content if t != t.lstrip())
        joined = "\n".join(text_content)
        brace_count = joined.count("{") + joined.count("}")
        semicolon_count = joined.count(";")
        code_score = 0.0
        if code_token_hits >= 3:
            code_score += 2.0
        elif code_token_hits >= 1:
            code_score += 0.5
        if indented_lines >= 3:
            code_score += 1.5
        if brace_count >= 2 or semicolon_count >= 2:
            code_score += 1.0

        # Table
        table_score = 0.0
        if (h_lines_count >= self.table_line_threshold
                and v_lines_count >= self.table_line_threshold):
            table_score += 3.0
        elif h_lines_count >= 3 and v_lines_count >= 3:
            table_score += 1.5

        # Screenshot
        ui_word_hits = len(all_words & _UI_KEYWORDS)
        screenshot_score = 0.0
        if small_rect_count >= 8:
            screenshot_score += 2.0
        elif small_rect_count >= 4:
            screenshot_score += 1.0
        if ui_word_hits >= 4:
            screenshot_score += 3.5
        elif ui_word_hits >= 2:
            screenshot_score += 2.0
        elif ui_word_hits >= 1:
            screenshot_score += 0.5
        if border_brightness < 60:
            screenshot_score += 0.5
        # Dark top band (navbar) — strong screenshot signal
        top_strip = np.mean(gray[:max(h // 15, 10), :])
        if top_strip < 80 and border_brightness > top_strip:
            screenshot_score += 1.5
        # Wide aspect ratio with many text fragments → likely a web page
        if w > h * 1.3 and len(text_content) >= 10:
            screenshot_score += 1.0

        # Document
        document_score = 0.0
        if text_density > 0.0015:
            document_score += 2.5
        elif text_density > 0.0008:
            document_score += 1.0
        if len(text_content) >= 15:
            document_score += 1.5
        elif len(text_content) >= 8:
            document_score += 0.5
        if text_boxes:
            x_bins = Counter(
                round(tb.x / max(w // 10, 1)) for tb in text_boxes
            )
            x_mode_count = x_bins.most_common(1)[0][1]
            if x_mode_count > len(text_boxes) * 0.5:
                document_score += 1.0

        # Meme / text-heavy
        meme_score = 0.0
        if text_density > 0.0003 and small_rect_count < 3:
            meme_score += 1.5
        if 2 <= len(text_content) <= 10 and text_boxes:
            avg_text_h = np.mean([tb.h for tb in text_boxes])
            if avg_text_h > h * 0.04:
                meme_score += 1.5

        # Diagram — must earn its score from domain vocab / flowchart rectangles
        diagram_score = 0.0

        # Domain vocabulary boost: biology, chemistry, physics, etc.
        domain_hits = 0
        for _domain, (_, kw_set) in _DOMAIN_TAXONOMY.items():
            domain_hits += len(all_words & kw_set)
        if domain_hits >= 3:
            diagram_score += 3.0
        elif domain_hits >= 2:
            diagram_score += 2.0
        elif domain_hits >= 1:
            diagram_score += 1.0

        # Color diversity boost: images with multiple saturated colors are
        # more likely diagrams than tables (which are typically monochrome).
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        saturated_mask = (hsv[:, :, 1] > 50) & (hsv[:, :, 2] > 50)
        saturated_ratio = np.count_nonzero(saturated_mask) / max(w * h, 1)
        if saturated_ratio > 0.10:
            diagram_score += 1.5
        elif saturated_ratio > 0.05:
            diagram_score += 0.5

        # Use Otsu thresholding (better for colored boxes on white BG than
        # adaptive threshold which targets small UI elements)
        _, otsu_bin = cv2.threshold(
            cv2.GaussianBlur(gray, (5, 5), 0),
            0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
        # Close small gaps in box borders
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        otsu_closed = cv2.morphologyEx(otsu_bin, cv2.MORPH_CLOSE, kernel)
        contours_otsu, _ = cv2.findContours(
            otsu_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        flow_rect_count = 0
        total_area = w * h
        for cnt in contours_otsu:
            area = cv2.contourArea(cnt)
            if area < total_area * 0.005 or area > total_area * 0.3:
                continue
            x_, y_, bw_, bh_ = cv2.boundingRect(cnt)
            fill = area / (bw_ * bh_) if (bw_ * bh_) else 0
            aspect = bw_ / bh_ if bh_ else 1
            if fill > 0.6 and 0.3 < aspect < 5.0:
                verts = cv2.approxPolyDP(
                    cnt, 0.04 * cv2.arcLength(cnt, True), True,
                )
                if 4 <= len(verts) <= 8:
                    flow_rect_count += 1

        if flow_rect_count >= 3:
            diagram_score += 3.5
            chart_score = max(chart_score - 2.0, 0.0)
        elif flow_rect_count >= 2:
            diagram_score += 2.0
            chart_score = max(chart_score - 1.0, 0.0)

        # ── Tie-breaking: chart vs diagram ────────────────────────────
        if abs(chart_score - diagram_score) < 1.0 and chart_score > 2.0:
            diagram_score = max(diagram_score - 1.0, 0.0)

        # ── Pick best ─────────────────────────────────────────────────
        scores = {
            "chart": chart_score,
            "code": code_score,
            "table": table_score,
            "screenshot": screenshot_score,
            "document": document_score,
            "meme_text": meme_score,
            "diagram": diagram_score,
        }
        best_type = max(scores, key=lambda k: scores[k])
        if scores[best_type] < 2.0:
            best_type = "diagram"

        # Compute type confidence (softmax-like normalization)
        total = sum(max(v, 0) for v in scores.values()) or 1.0
        self._last_type_confidence = scores[best_type] / total

        logger.info(f"[ML] Image type: {best_type} ({self._last_type_confidence:.0%}) | "
                    f"flow_rects={flow_rect_count} domain_hits={domain_hits} "
                    f"(scores: {', '.join(f'{k}={v:.1f}' for k, v in scores.items())})")
        return best_type

    # ── Chart-specific element detection ─────────────────────────────────

    @staticmethod
    def _detect_chart_elements(
        gray: np.ndarray, rgb: np.ndarray,
        w: int, h: int, palette: list[str],
    ) -> list[dict]:
        """Detect chart-specific visual elements: axes, lines, legend, panels.

        Instead of generic contour→shape, this uses:
          - Hough lines for axes and grid
          - Color-based line detection for data series
          - Region analysis for legend boxes and chart panels
        """
        elements: list[dict] = []
        image_area = w * h

        # --- 1. Detect chart panels (large rectangles) ---
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 15, 4,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        panel_idx = 0
        _mask = np.zeros(gray.shape, dtype=np.uint8)  # reuse across contours
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if area < image_area * 0.05:  # only large panels
                break
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / bh if bh else 1
            if aspect < 0.3 or aspect > 10:  # skip weird slivers
                continue
            panel_idx += 1
            pos = _contour_position(x + bw // 2, y + bh // 2, w, h)
            _mask[:] = 0
            cv2.drawContours(_mask, [cnt], -1, 255, -1)
            mc = cv2.mean(rgb, mask=_mask)[:3]
            color = f"#{int(mc[0]):02X}{int(mc[1]):02X}{int(mc[2]):02X}"
            elements.append({
                "name": f"chart_panel_{panel_idx}",
                "shape": "chart_panel",
                "position": pos,
                "color": color,
                "size": "large",
            })

        # --- 2. Detect axis lines (Hough) ---
        edges = cv2.Canny(gray, 50, 150)
        lines_p = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=80,
            minLineLength=int(min(w, h) * 0.20), maxLineGap=10,
        )
        h_axes = []
        v_axes = []
        if lines_p is not None:
            for line in lines_p:
                x1, y1, x2, y2 = line[0]
                length = math.hypot(x2 - x1, y2 - y1)
                angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
                if angle < 5 or angle > 175:  # horizontal
                    h_axes.append((x1, y1, x2, y2, length))
                elif 85 < angle < 95:  # vertical
                    v_axes.append((x1, y1, x2, y2, length))

        if h_axes:
            # Pick the longest horizontal line as X-axis
            best = max(h_axes, key=lambda l: l[4])
            mx = (best[0] + best[2]) // 2
            my = (best[1] + best[3]) // 2
            elements.append({
                "name": "x_axis",
                "shape": "axis_line",
                "position": _contour_position(mx, my, w, h),
                "color": "#000000",
                "size": "medium",
            })
        if v_axes:
            best = max(v_axes, key=lambda l: l[4])
            mx = (best[0] + best[2]) // 2
            my = (best[1] + best[3]) // 2
            elements.append({
                "name": "y_axis",
                "shape": "axis_line",
                "position": _contour_position(mx, my, w, h),
                "color": "#000000",
                "size": "medium",
            })

        # --- 3. Detect colored data lines / series ---
        # Filter out near-white and near-black from palette → the remaining
        # colors are likely data series colors.
        series_colors = []
        for hex_color in palette:
            r = int(hex_color[1:3], 16)
            g = int(hex_color[3:5], 16)
            b = int(hex_color[5:7], 16)
            brightness = 0.299 * r + 0.587 * g + 0.114 * b
            saturation = max(r, g, b) - min(r, g, b)
            # Skip near-white, near-black, and low-saturation grays
            if 30 < brightness < 220 and saturation > 25:
                series_colors.append((hex_color, np.array([r, g, b])))

        for idx, (hex_c, target_rgb) in enumerate(series_colors, 1):
            # Create a mask for pixels close to this color
            diff = np.abs(rgb.astype(np.int16) - target_rgb.astype(np.int16))
            close = np.all(diff < 40, axis=2).astype(np.uint8) * 255
            pixel_count = cv2.countNonZero(close)
            if pixel_count < image_area * 0.002:  # too few pixels
                continue
            # Find where these pixels are concentrated
            coords = cv2.findNonZero(close)
            if coords is None:
                continue
            cx = int(np.mean(coords[:, 0, 0]))
            cy = int(np.mean(coords[:, 0, 1]))
            elements.append({
                "name": f"data_series_{idx}",
                "shape": "line_series",
                "position": _contour_position(cx, cy, w, h),
                "color": hex_c,
                "size": "medium",
            })

        # --- 4. Detect small legend markers / annotation boxes ---
        small_contours, _ = cv2.findContours(
            closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE,
        )
        legend_idx = 0
        for cnt in small_contours:
            area = cv2.contourArea(cnt)
            # Legend markers are typically very small (0.01%–0.5% of image)
            if area < image_area * 0.0001 or area > image_area * 0.005:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / bh if bh else 1
            if not (0.5 < aspect < 4.0):
                continue
            legend_idx += 1
            _mask[:] = 0
            cv2.drawContours(_mask, [cnt], -1, 255, -1)
            mc = cv2.mean(rgb, mask=_mask)[:3]
            color = f"#{int(mc[0]):02X}{int(mc[1]):02X}{int(mc[2]):02X}"
            pos = _contour_position(x + bw // 2, y + bh // 2, w, h)
            elements.append({
                "name": f"legend_marker_{legend_idx}",
                "shape": "legend_marker",
                "position": pos,
                "color": color,
                "size": "small",
            })
            if legend_idx >= 10:  # cap legend markers
                break

        return elements

    # ── Chart structure from OCR text ────────────────────────────────────

    @staticmethod
    def _extract_chart_structure(text_content: list[str]) -> dict:
        """Parse OCR text into structured chart data: title, axes, series, metrics.

        Returns a dict with:
          - chart_type: statistical_chart | bar_chart | line_chart | pie_chart
          - title: inferred chart title
          - axes: {x_label, y_label}
          - data_series: list of {name, metrics: {key: value}}
          - series_connections: list of "seriesA -> seriesB [progression]" strings
        """
        all_text = " ".join(text_content).lower()

        # --- Infer chart sub-type from text patterns ---
        chart_type = "statistical_chart"
        if re.search(r"\b(bar|histogram)\b", all_text):
            chart_type = "bar_chart"
        elif re.search(r"\b(pie|proportion|share)\b", all_text):
            chart_type = "pie_chart"
        elif re.search(r"\b(loss|epoch|training|accuracy|score|error)\b", all_text):
            chart_type = "line_chart"

        # --- Extract metric pairs: "Label" followed by "Key: Value" ---
        series: list[dict] = []
        current_name: str | None = None
        current_metrics: dict[str, str] = {}

        for text in text_content:
            # Check if this is a metric line like "Acc: 0.723" or  "F1: 0.88"
            metric_match = re.match(
                r"^([A-Za-z][A-Za-z0-9\s]*?)\s*:\s*(\d+\.?\d*%?)$",
                text.strip(),
            )
            if metric_match:
                key = metric_match.group(1).strip()
                val = metric_match.group(2).strip()
                current_metrics[key] = val
                continue

            # Check if this is a bare number (tick label) — skip
            if re.match(r"^\d+$", text.strip()):
                continue

            # Otherwise it's a label / series name / axis label
            # Flush previous series
            if current_name is not None and current_metrics:
                series.append({"name": current_name, "metrics": current_metrics})
                current_metrics = {}
            current_name = text.strip()

        # Flush last series
        if current_name and current_metrics:
            series.append({"name": current_name, "metrics": current_metrics})

        # --- Build progression connections between series ---
        connections: list[str] = []
        for i in range(len(series) - 1):
            connections.append(
                f"{series[i]['name']} -> {series[i + 1]['name']} [progression]"
            )

        return {
            "chart_type": chart_type,
            "data_series": series,
            "series_connections": connections,
        }

    @staticmethod
    def _is_overlapping(
        x: int, y: int, bw: int, bh: int,
        existing: list[tuple[int, int, int, int]],
        iou_thresh: float = 0.70,
        aspect: float | None = None,
        existing_aspects: list[float] | None = None,
    ) -> bool:
        """Check if bounding box overlaps >thresh with any existing box.

        If aspect ratios are provided and differ by >3x, shapes are treated
        as distinct even when bounding boxes overlap (e.g., a thin arrow
        crossing a wide rectangle).
        """
        for idx, (ex, ey, ew, eh) in enumerate(existing):
            ix = max(x, ex)
            iy = max(y, ey)
            ix2 = min(x + bw, ex + ew)
            iy2 = min(y + bh, ey + eh)
            if ix2 <= ix or iy2 <= iy:
                continue
            inter = (ix2 - ix) * (iy2 - iy)
            area_new = bw * bh
            area_old = ew * eh
            union = area_new + area_old - inter
            if union > 0 and inter / union > iou_thresh:
                if (aspect is not None and existing_aspects is not None
                        and idx < len(existing_aspects)):
                    existing_asp = existing_aspects[idx]
                    ratio = (max(aspect, existing_asp)
                             / max(min(aspect, existing_asp), 0.01))
                    if ratio > 3.0:
                        continue
                return True
        return False

    # ── Subtle element detection (low-contrast buttons) ──────────────

    @staticmethod
    def _detect_subtle_elements(
        gray: np.ndarray,
        rgb: np.ndarray,
        bg_hex: str,
        w: int,
        h: int,
        existing_bboxes: list[tuple[int, int, int, int]],
        existing_aspects: list[float],
        brightness_threshold: int = 8,
    ) -> list[dict]:
        """Detect UI elements with subtle brightness difference from background.

        Catches buttons/panels whose color differs from the page background
        by only a few brightness levels — too subtle for adaptive threshold.

        NOTE: Mutates existing_bboxes and existing_aspects in-place so that
        subsequent overlap checks (e.g. HSV step) account for subtle elements.
        """
        r_bg = int(bg_hex[1:3], 16)
        g_bg = int(bg_hex[3:5], 16)
        b_bg = int(bg_hex[5:7], 16)
        bg_brightness = 0.299 * r_bg + 0.587 * g_bg + 0.114 * b_bg

        diff = np.abs(gray.astype(np.float32) - bg_brightness)
        mask = (diff > brightness_threshold).astype(np.uint8) * 255

        # Close gaps inside buttons (text creates holes)
        kw = max(w // 100, 5)
        kh = max(h // 200, 3)
        kern = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern, iterations=2)

        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        image_area = w * h
        subtle: list[dict] = []
        _mask = np.zeros(gray.shape, dtype=np.uint8)  # reuse across contours
        for cnt in contours:
            area = cv2.contourArea(cnt)
            rel_area = area / image_area
            if rel_area < 0.001 or rel_area > 0.05:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / bh if bh else 1.0
            shape = _classify_shape(cnt)
            if shape not in ("rectangle", "square"):
                continue
            if aspect < 1.5 or aspect > 8.0:
                continue

            if MLImageAnalyzerAgent._is_overlapping(
                x, y, bw, bh, existing_bboxes, 0.30,
                aspect, existing_aspects,
            ):
                continue

            M = cv2.moments(cnt)
            cx = int(M["m10"] / M["m00"]) if M["m00"] else x + bw // 2
            cy = int(M["m01"] / M["m00"]) if M["m00"] else y + bh // 2

            _mask[:] = 0
            cv2.drawContours(_mask, [cnt], -1, 255, -1)
            mean_c = cv2.mean(rgb, mask=_mask)[:3]
            color = (f"#{int(mean_c[0]):02X}{int(mean_c[1]):02X}"
                     f"{int(mean_c[2]):02X}")

            ui_class = ("subtle_button" if rel_area < 0.01
                        else "subtle_panel")

            subtle.append({
                "type": "ui_contour", "cx": cx, "cy": cy,
                "x": x, "y": y, "bw": bw, "bh": bh,
                "ui_class": ui_class, "color": color,
                "shape": shape, "text": None, "area": area,
            })
            existing_bboxes.append((x, y, bw, bh))
            existing_aspects.append(aspect)

        return subtle

    # ── Colored contour ↔ text merging (logo letters) ────────────────

    @staticmethod
    def _merge_colored_contours_with_text(
        hsv_regions: list[tuple],
        text_boxes: list,
        padding_factor: float = 0.5,
    ) -> tuple[list[tuple], dict[int, list[str]]]:
        """Separate HSV contours into independent vs text-absorbed.

        If a colored contour's centroid falls inside an expanded text
        bounding box, absorb its color into that text (e.g. logo letters)
        rather than emitting it as a separate element.
        """
        # Build expanded text bounding boxes
        expanded: list[tuple[int, int, int, int, int]] = []  # (x0,y0,x1,y1,idx)
        for i, tb in enumerate(text_boxes):
            pad_x = int(tb.w * padding_factor)
            pad_y = int(tb.h * padding_factor)
            expanded.append((
                tb.x - pad_x, tb.y - pad_y,
                tb.x + tb.w + pad_x, tb.y + tb.h + pad_y,
                i,
            ))

        independent: list[tuple] = []
        text_colors: dict[int, list[str]] = {}

        for cnt, hex_color in hsv_regions:
            x, y, bw, bh = cv2.boundingRect(cnt)
            cx = x + bw // 2
            cy = y + bh // 2

            absorbed = False
            best_tb_idx = -1
            best_dist = float("inf")
            for ex0, ey0, ex1, ey1, tb_idx in expanded:
                if ex0 <= cx <= ex1 and ey0 <= cy <= ey1:
                    tb = text_boxes[tb_idx]
                    d = (cx - tb.cx) ** 2 + (cy - tb.cy) ** 2
                    if d < best_dist:
                        best_dist = d
                        best_tb_idx = tb_idx
                        absorbed = True
            if absorbed:
                text_colors.setdefault(best_tb_idx, []).append(hex_color)

            if not absorbed:
                independent.append((cnt, hex_color))

        return independent, text_colors

    # ── Indic script cluster detection ───────────────────────────────

    @staticmethod
    def _detect_indic_script_clusters(
        row_elems: list[dict],
        image_area: int,
        row_min_y: int,
        page_h: int,
        text_color_map: dict[int, list[str]],
        min_evidence: int = 3,
        max_area_fraction: float = 0.005,
    ) -> tuple[bool, set[int]]:
        """Detect if a virtual row contains an Indic script region.

        Indic script regions have small non-rectangular colored contours
        (hexagon/pentagon/irregular) plus short garbled ASCII text.
        Text elements with absorbed colors also count as evidence.

        Only triggers in the lower half of the page (language links
        never appear in header/logo areas).

        Returns (is_indic, indices_to_skip).
        """
        # Language links only appear in the lower portion of the page
        if row_min_y < page_h * 0.50:
            return False, set()

        _NON_RECT = frozenset({
            "hexagon", "pentagon", "irregular", "circle", "ellipse",
            "triangle", "polygon_2", "polygon_3",
        })

        indic_contour_idxs: list[int] = []
        colored_text_idxs: list[int] = []
        short_text_idxs: list[int] = []

        for i, elem in enumerate(row_elems):
            if (elem["type"] == "ui_contour"
                    and elem["area"] < image_area * max_area_fraction
                    and elem["shape"] in _NON_RECT):
                indic_contour_idxs.append(i)
            elif elem["type"] == "text":
                tb_idx = elem.get("_tb_idx")
                is_short = len(elem["text"].strip()) <= 8
                has_color = (tb_idx is not None
                             and tb_idx in text_color_map)
                if is_short and has_color:
                    # Short text with absorbed colors = likely misread Indic
                    colored_text_idxs.append(i)
                elif is_short:
                    short_text_idxs.append(i)

        evidence = len(indic_contour_idxs) + len(colored_text_idxs)
        if evidence >= min_evidence:
            skip = (set(indic_contour_idxs) | set(colored_text_idxs)
                    | set(short_text_idxs))
            return True, skip
        return False, set()

    @staticmethod
    def _is_photograph_region(
        cnt: np.ndarray, rgb: np.ndarray, gray: np.ndarray,
        _reuse_mask: np.ndarray | None = None,
    ) -> bool:
        """Return True if the contour interior looks like a photograph.

        Photographs have high color variance (many different pixel values)
        whereas UI elements, shapes, and solid fills have low variance.
        Uses standard deviation of both grayscale and color channels.
        """
        if _reuse_mask is not None:
            mask = _reuse_mask
            mask[:] = 0
        else:
            mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        pixels = gray[mask == 255]
        if len(pixels) < 50:
            return False
        gray_std = float(np.std(pixels))
        # Also check color channel diversity
        color_pixels = rgb[mask == 255]
        color_std = float(np.mean(np.std(color_pixels, axis=0)))
        # High variance in both luminance and color → photograph
        return gray_std > 45 and color_std > 30

    def _contours_to_elements(
        self,
        contours: tuple,
        hierarchy: np.ndarray | None,
        rgb: np.ndarray,
        gray: np.ndarray,
        w: int,
        h: int,
        min_area: int,
        max_elements: int = 100,
        iou_thresh: float = 0.85,
    ) -> tuple[list[dict], list[str]]:
        """Shared contour-to-element conversion with optional hierarchy.

        Works with both RETR_TREE (hierarchy present) and RETR_EXTERNAL
        (hierarchy is None). Returns (elements, containment_connections).
        """
        raw_elements: list[dict] = []
        bboxes: list[tuple[int, int, int, int]] = []
        bbox_aspects: list[float] = []
        contour_to_elem: dict[int, int] = {}
        containment: list[str] = []
        image_area = w * h
        _mask = np.zeros(gray.shape, dtype=np.uint8)  # reuse across contours

        hier = hierarchy[0] if hierarchy is not None and len(hierarchy.shape) == 3 else hierarchy

        for cnt_idx, cnt in enumerate(contours):
            if len(raw_elements) >= max_elements:
                break
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            # Skip photograph/texture regions (product images, photos)
            if self._is_photograph_region(cnt, rgb, gray, _mask):
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            cnt_aspect = bw / bh if bh else 1.0
            if self._is_overlapping(
                x, y, bw, bh, bboxes, iou_thresh,
                aspect=cnt_aspect, existing_aspects=bbox_aspects,
            ):
                continue

            shape = _classify_shape(cnt)
            shape_conf = _compute_shape_confidence(cnt, shape)
            M = cv2.moments(cnt)
            cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else x + bw // 2
            cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else y + bh // 2
            pos = _contour_position(cx, cy, w, h)

            _mask[:] = 0
            cv2.drawContours(_mask, [cnt], -1, 255, -1)
            mean_c = cv2.mean(rgb, mask=_mask)[:3]
            color = f"#{int(mean_c[0]):02X}{int(mean_c[1]):02X}{int(mean_c[2]):02X}"

            size = "large" if area > (image_area * 0.05) else (
                "medium" if area > (image_area * 0.01) else "small"
            )

            # Hierarchy info (RETR_TREE only)
            parent_elem_idx = None
            depth = 0
            if hier is not None and cnt_idx < len(hier):
                parent_cnt_idx = hier[cnt_idx][3]
                parent_elem_idx = contour_to_elem.get(parent_cnt_idx)
                walk = cnt_idx
                while walk != -1 and hier[walk][3] != -1:
                    walk = hier[walk][3]
                    depth += 1

            elem_idx = len(raw_elements)
            contour_to_elem[cnt_idx] = elem_idx

            raw_elements.append({
                "name": f"{shape}_{elem_idx + 1}",
                "shape": shape,
                "position": pos,
                "color": color,
                "size": size,
                "_confidence": shape_conf,
                "_shape_confidence": shape_conf,
                "_cx": cx,
                "_cy": cy,
                "_x": x, "_y": y, "_bw": bw, "_bh": bh,
                "_parent_idx": parent_elem_idx,
                "_depth": depth,
            })
            bboxes.append((x, y, bw, bh))
            bbox_aspects.append(cnt_aspect)

        # Build containment connections from hierarchy
        for elem in raw_elements:
            pidx = elem.get("_parent_idx")
            if pidx is not None and pidx < len(raw_elements):
                containment.append(
                    f"{raw_elements[pidx]['name']} contains {elem['name']}"
                )

        return raw_elements, containment

    @staticmethod
    def _infer_connections(
        centroids: list[tuple[int, int, str]],
        w: int,
        h: int,
    ) -> list[str]:
        """K-nearest-neighbor connections with directional descriptions."""
        connections: list[str] = []
        n = len(centroids)
        if n < 2:
            return connections

        max_k = min(3, n - 1)
        diag = math.hypot(w, h)
        max_dist = diag * 0.25

        for i in range(n):
            dists = []
            for j in range(n):
                if i == j:
                    continue
                d = math.hypot(
                    centroids[i][0] - centroids[j][0],
                    centroids[i][1] - centroids[j][1],
                )
                if d < max_dist:
                    dists.append((d, j))

            dists.sort()
            for d, j in dists[:max_k]:
                if i < j:
                    direction = _directional_relation(
                        centroids[i][0], centroids[i][1],
                        centroids[j][0], centroids[j][1],
                        w, h,
                    )
                    connections.append(
                        f"{centroids[i][2]} -> {centroids[j][2]} "
                        f"[{direction}]"
                    )
        return connections

    # ── Arrow / directed-line detection ─────────────────────────────────

    @staticmethod
    def _detect_arrows(
        gray: np.ndarray, rgb: np.ndarray,
        elements: list[dict], w: int, h: int,
    ) -> list[str]:
        """Detect arrow-like line segments and map them to element connections.

        Uses Canny + HoughLinesP to find line segments, filters out lines
        that lie inside element bounding boxes (shape borders), then snaps
        endpoints to nearest elements.
        """
        connections: list[str] = []
        if len(elements) < 2:
            return connections

        edges = cv2.Canny(gray, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
        edges = cv2.dilate(edges, kernel, iterations=1)

        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=30,
            minLineLength=int(min(w, h) * 0.03),
            maxLineGap=8,
        )
        if lines is None:
            return connections

        elem_positions = [
            (e.get("_cx", 0), e.get("_cy", 0), e["name"])
            for e in elements
        ]

        diag = math.hypot(w, h)
        snap_radius = diag * 0.08
        seen_pairs: set[tuple[str, str]] = set()

        for line in lines:
            x1, y1, x2, y2 = line[0]
            length = math.hypot(x2 - x1, y2 - y1)
            if length < min(w, h) * 0.03:
                continue

            # Skip lines whose midpoint falls inside an element bbox
            mid_x, mid_y = (x1 + x2) // 2, (y1 + y2) // 2
            inside_element = False
            for e in elements:
                ex = e.get("_x", e.get("_cx", 0) - 25)
                ey = e.get("_y", e.get("_cy", 0) - 25)
                ebw = e.get("_bw", 50)
                ebh = e.get("_bh", 50)
                if (ex <= mid_x <= ex + ebw and ey <= mid_y <= ey + ebh):
                    inside_element = True
                    break
            if inside_element:
                continue

            best_start = _find_nearest_element(
                x1, y1, elem_positions, snap_radius,
            )
            best_end = _find_nearest_element(
                x2, y2, elem_positions, snap_radius,
            )

            if (best_start is not None and best_end is not None
                    and best_start != best_end):
                pair = (best_start, best_end)
                reverse = (best_end, best_start)
                if pair not in seen_pairs and reverse not in seen_pairs:
                    seen_pairs.add(pair)
                    connections.append(f"{best_start} -> {best_end} [arrow]")

        return connections

    # ── HSV color-space segmentation ────────────────────────────────────

    @staticmethod
    def _detect_colored_regions(
        rgb: np.ndarray, gray: np.ndarray, w: int, h: int, min_area: int,
    ) -> list[tuple[np.ndarray, str]]:
        """Detect contours by segmenting saturated color bands in HSV space.

        Supplements grayscale detection for colored shapes that have low
        contrast in grayscale (e.g., red cells on gray backgrounds).
        """
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        results: list[tuple[np.ndarray, str]] = []

        hue_bands = [
            ((0, 70, 50), (10, 255, 255)),       # red-low
            ((170, 70, 50), (180, 255, 255)),     # red-high
            ((10, 70, 50), (25, 255, 255)),       # orange
            ((25, 70, 50), (35, 255, 255)),       # yellow
            ((35, 70, 50), (85, 255, 255)),       # green
            ((85, 70, 50), (100, 255, 255)),      # cyan
            ((100, 70, 50), (130, 255, 255)),     # blue
            ((130, 70, 50), (170, 255, 255)),     # purple
        ]

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        _cnt_mask = np.zeros(gray.shape, dtype=np.uint8)  # reuse across contours
        for lower, upper in hue_bands:
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
            )
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area:
                    continue
                _cnt_mask[:] = 0
                cv2.drawContours(_cnt_mask, [cnt], -1, 255, -1)
                mean_c = cv2.mean(rgb, mask=_cnt_mask)[:3]
                hex_color = (f"#{int(mean_c[0]):02X}{int(mean_c[1]):02X}"
                             f"{int(mean_c[2]):02X}")
                results.append((cnt, hex_color))

        return results

    # ── Nested shape detection (RETR_TREE) ────────────────────────────────

    def _detect_shapes_nested(
        self, gray: np.ndarray, rgb: np.ndarray, w: int, h: int,
    ) -> tuple[list[dict], list[str]]:
        """Detect shapes with parent-child hierarchy using RETR_TREE.

        Unlike _detect_shapes (RETR_EXTERNAL), this preserves nested
        structures like organelles inside a cell membrane.
        """
        image_area = w * h
        min_area = int(image_area * self.min_area_ratio)
        min_area = min(min_area, 2000)  # cap for high-res images
        min_area = max(min_area, 100)   # noise floor

        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 15, 4,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, hierarchy = cv2.findContours(
            closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE,
        )

        elements, containment = self._contours_to_elements(
            contours, hierarchy, rgb, gray, w, h, min_area,
        )

        # ── HSV color-space supplement ─────────────────────────────
        existing_bboxes = [
            (e["_x"], e["_y"], e["_bw"], e["_bh"]) for e in elements
        ]
        existing_aspects = [
            e["_bw"] / e["_bh"] if e.get("_bh", 0) else 1.0
            for e in elements
        ]
        hsv_contours = self._detect_colored_regions(rgb, gray, w, h, min_area)
        for cnt, hex_color in hsv_contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / bh if bh else 1.0
            if self._is_overlapping(
                x, y, bw, bh, existing_bboxes, iou_thresh=0.50,
                aspect=aspect, existing_aspects=existing_aspects,
            ):
                continue
            shape = _classify_shape(cnt)
            M = cv2.moments(cnt)
            cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else x + bw // 2
            cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else y + bh // 2
            area = cv2.contourArea(cnt)
            size = "large" if area > (image_area * 0.05) else (
                "medium" if area > (image_area * 0.01) else "small"
            )
            idx = len(elements) + 1
            elements.append({
                "name": f"{shape}_{idx}",
                "shape": shape,
                "position": _contour_position(cx, cy, w, h),
                "color": hex_color,
                "size": size,
                "_cx": cx,
                "_cy": cy,
                "_x": x, "_y": y, "_bw": bw, "_bh": bh,
                "_parent_idx": None,
                "_depth": 0,
            })
            existing_bboxes.append((x, y, bw, bh))
            existing_aspects.append(aspect)

        # KNN proximity connections + containment
        centroids = [(e["_cx"], e["_cy"], e["name"]) for e in elements]
        connections = self._infer_connections(centroids, w, h)
        connections.extend(containment)

        return elements, connections

    # ── Text-to-element association ──────────────────────────────────────

    @staticmethod
    def _associate_text_to_elements(
        elements: list[dict],
        text_boxes: list[_TextBox],
        w: int,
        h: int,
    ) -> list[dict]:
        """Map OCR text fragments to nearby visual elements by proximity.

        Replaces generic names like 'rectangle_1' with the nearest OCR text
        (e.g., 'Bowman's Capsule') if within 15% of the image diagonal.
        Also adds '_labels' key (list of all associated text strings).
        """
        if not elements or not text_boxes:
            return elements

        diag = math.hypot(w, h)
        max_dist = diag * 0.15

        elem_centroids = [
            (e.get("_cx", 0), e.get("_cy", 0)) for e in elements
        ]

        associations: dict[int, list[_TextBox]] = {}
        for tb in text_boxes:
            best_idx = -1
            best_dist = float("inf")
            for idx, (ecx, ecy) in enumerate(elem_centroids):
                d = math.hypot(tb.cx - ecx, tb.cy - ecy)
                if d < best_dist and d < max_dist:
                    best_dist = d
                    best_idx = idx
            if best_idx >= 0:
                associations.setdefault(best_idx, []).append(tb)

        for idx, tbs in associations.items():
            tbs.sort(key=lambda t: len(t.text), reverse=True)
            elements[idx]["name"] = tbs[0].text
            elements[idx]["_labels"] = [t.text for t in tbs]

        return elements

    # ── OCR ──────────────────────────────────────────────────────────────

    @staticmethod
    def _ocr_pass(gray: np.ndarray) -> tuple[list[str], list[_TextBox]]:
        """Single OCR pass on a grayscale image.

        Returns (text_strings, text_boxes) where text_boxes carry spatial
        positions for downstream text-to-element association.
        """
        try:
            import pytesseract
        except ImportError:
            logger.warning(
                "pytesseract not installed — skipping OCR. "
                "Install with: pip install pytesseract  (and install Tesseract binary)"
            )
            return [], []

        try:
            data = pytesseract.image_to_data(
                gray, output_type=pytesseract.Output.DICT
            )
        except (pytesseract.TesseractError, OSError) as e:
            logger.warning(f"OCR failed: {e}")
            return [], []

        # Group words by (block, paragraph, line) — keep bounding boxes
        lines: dict[tuple[int, int, int], list[tuple[str, int, int, int, int]]] = {}
        n_boxes = len(data["text"])
        for i in range(n_boxes):
            conf = int(data["conf"][i])
            text = data["text"][i].strip()
            if conf > 50 and text:
                key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
                lines.setdefault(key, []).append(
                    (text, data["left"][i], data["top"][i],
                     data["width"][i], data["height"][i])
                )

        # Join words in each line, merge bounding boxes, deduplicate.
        # Split lines at large horizontal gaps (words from different boxes
        # merged into the same Tesseract line).
        seen: set[str] = set()
        texts: list[str] = []
        text_boxes: list[_TextBox] = []

        img_w = gray.shape[1] if len(gray.shape) >= 2 else 1

        for key in sorted(lines):
            words = lines[key]
            # Sort by x-position so we can detect gaps
            words_sorted = sorted(words, key=lambda w: w[1])

            # Compute gaps between consecutive words
            segments: list[list[tuple[str, int, int, int, int]]] = [[words_sorted[0]]]
            avg_word_w = np.mean([w[3] for w in words_sorted])
            for i in range(1, len(words_sorted)):
                prev = words_sorted[i - 1]
                curr = words_sorted[i]
                gap = curr[1] - (prev[1] + prev[3])  # x_curr - (x_prev + w_prev)
                # If gap is larger than 1.5× avg word width or > 4% of image
                # width, treat as a split point (separate boxes/regions)
                if gap > max(avg_word_w * 1.5, img_w * 0.04):
                    segments.append([curr])
                else:
                    segments[-1].append(curr)

            for seg in segments:
                phrase = " ".join(w[0] for w in seg).strip()
                if phrase and phrase not in seen:
                    seen.add(phrase)
                    texts.append(phrase)
                    min_x = min(w[1] for w in seg)
                    min_y = min(w[2] for w in seg)
                    max_x = max(w[1] + w[3] for w in seg)
                    max_y = max(w[2] + w[4] for w in seg)
                    text_boxes.append(_TextBox(
                        phrase, min_x, min_y, max_x - min_x, max_y - min_y,
                    ))
        return texts, text_boxes

    @staticmethod
    def _preprocess_for_ocr(gray: np.ndarray) -> np.ndarray:
        """Apply CLAHE contrast enhancement and light denoising for OCR."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)
        return enhanced

    @staticmethod
    def _extract_text(gray: np.ndarray) -> tuple[list[str], list[_TextBox]]:
        """Extract text with bounding boxes, with inverted-image fallback.

        Tries CLAHE-enhanced OCR first. If fewer than 3 fragments are found
        (common with dark-background screenshots/code), retries on an inverted
        image and keeps the better result.
        """
        enhanced = MLImageAnalyzerAgent._preprocess_for_ocr(gray)
        texts, boxes = MLImageAnalyzerAgent._ocr_pass(enhanced)
        if len(texts) < 3:
            inv_enhanced = MLImageAnalyzerAgent._preprocess_for_ocr(
                cv2.bitwise_not(gray),
            )
            inv_texts, inv_boxes = MLImageAnalyzerAgent._ocr_pass(inv_enhanced)
            if len(inv_texts) > len(texts):
                return inv_texts, inv_boxes
        return texts, boxes

    # ── OCR garbage filter ──────────────────────────────────────────────

    @staticmethod
    def _filter_ocr_garbage(
        texts: list[str],
        text_boxes: list,
    ) -> tuple[list[str], list]:
        """Remove OCR artifacts: garbled non-Latin text, repeated chars."""
        _INDIC_PATTERN = re.compile(
            r'[\u0900-\u097F'   # Devanagari
            r'\u0980-\u09FF'    # Bengali
            r'\u0A80-\u0AFF'    # Gujarati
            r'\u0B00-\u0B7F'    # Oriya
            r'\u0B80-\u0BFF'    # Tamil
            r'\u0C00-\u0C7F'    # Telugu
            r'\u0C80-\u0CFF'    # Kannada
            r'\u0D00-\u0D7F]'   # Malayalam
        )
        _CONSONANT_CLUSTER = re.compile(r'[^aeiou\d\s]{4,}', re.IGNORECASE)
        _REPEATED_CHAR = re.compile(r'^(.)\1{2,}$')

        def _is_garbage(txt: str) -> bool:
            stripped = txt.strip()
            if not stripped:
                return True
            # Non-ASCII majority
            non_ascii = sum(1 for c in stripped if ord(c) > 127)
            if non_ascii > len(stripped) * 0.6:
                return True
            # Consonant clusters (skip all-uppercase acronyms)
            ascii_only = re.sub(r'[^\x00-\x7F]', '', stripped)
            if ascii_only and not ascii_only.isupper():
                if _CONSONANT_CLUSTER.search(ascii_only.lower()):
                    return True
            # Too short with no alphanumeric
            if len(stripped) < 3 and not re.search(r'[a-zA-Z0-9]', stripped):
                return True
            # Single repeated character
            if _REPEATED_CHAR.match(stripped):
                return True
            # Mixed-script incoherence
            has_latin = bool(re.search(r'[a-zA-Z]', stripped))
            has_indic = bool(_INDIC_PATTERN.search(stripped))
            if has_latin and has_indic and len(stripped) < 10:
                return True
            return False

        filtered_texts: list[str] = []
        filtered_boxes: list = []
        for txt, box in zip(texts, text_boxes):
            if not _is_garbage(txt):
                filtered_texts.append(txt)
                filtered_boxes.append(box)

        removed = len(texts) - len(filtered_texts)
        if removed:
            logger.debug(
                f"[ML] OCR garbage filter: {len(texts)} -> "
                f"{len(filtered_texts)} ({removed} removed)"
            )
        return filtered_texts, filtered_boxes

    # ── Layout inference ─────────────────────────────────────────────────

    @staticmethod
    def _infer_layout(
        elements: list[dict], w: int, h: int
    ) -> str:
        """Infer layout direction from element positions."""
        if len(elements) < 2:
            return "single-element"

        positions = [e["position"] for e in elements]
        pos_counter = Counter(positions)

        # Check for horizontal spread
        cols = Counter(p.split("-")[1] for p in positions if "-" in p)
        rows = Counter(p.split("-")[0] for p in positions if "-" in p)

        if len(cols) >= 3 and len(rows) <= 2:
            return "left-to-right"
        if len(rows) >= 3 and len(cols) <= 2:
            return "top-down"
        if len(cols) >= 2 and len(rows) >= 2:
            return "grid"

        # Check for radial: many elements in center
        center_count = sum(1 for p in positions if "middle-center" in p)
        if center_count > len(elements) * 0.3:
            return "radial"

        return "freeform"

    # ── Diagram type — feature-based classification ──────────────────────

    @staticmethod
    def _infer_diagram_type(
        elements: list[dict], connections: list[str], text_content: list[str],
        layout: str, w: int, h: int,
    ) -> str:
        """Classify diagram type using visual features as the PRIMARY signal.

        How it works:
        1. Extract visual features: shape ratios, size distribution,
           connection density, layout pattern.
        2. Extract generic text patterns: axis labels, numeric data,
           unit suffixes — NO domain-specific keywords here.
        3. Score candidate types purely from these features.
        4. If the best visual type is 'labeled_diagram', optionally
           refine with _DOMAIN_TAXONOMY (extensible data, not code).
        """
        n = len(elements)
        n_conn = len(connections)
        if n == 0:
            return "diagram"

        shapes = Counter(e["shape"] for e in elements)
        sizes = Counter(e["size"] for e in elements)

        # ── 1. Visual features ───────────────────────────────────
        n_rect = shapes.get("rectangle", 0) + shapes.get("square", 0)
        n_circle = shapes.get("circle", 0) + shapes.get("ellipse", 0)
        n_irregular = shapes.get("irregular", 0)

        rect_ratio = n_rect / n
        irregular_ratio = n_irregular / n

        has_one_large = sizes.get("large", 0) == 1
        small_ratio = sizes.get("small", 0) / n
        conn_density = n_conn / n  # connections per element

        # ── 2. Generic text patterns (no domain keywords) ────────
        all_text = " ".join(text_content).lower()
        has_axis = bool(re.search(r"\b(axis|x-axis|y-axis|epochs?)\b", all_text))
        has_numeric = bool(re.search(r"\d+\.?\d*\s*%", all_text)) or bool(
            re.search(r"\b\d{2,}\b", all_text)
        )
        has_metric_pairs = len(re.findall(
            r"\b\w+[:\s]+\d+\.\d+\b", all_text,
        )) >= 2
        has_units = bool(re.search(
            r"\b\d+\s*"
            r"(cm|mm|m|kg|g|mol|hz|mhz|ghz|°[cf]?|pa|kpa|mpa|ohm|volt|amp)\b",
            all_text,
        ))
        chart_vocab = {
            "loss", "accuracy", "training", "validation", "baseline",
            "score", "precision", "recall", "error", "performance",
            "pipeline", "benchmark", "model", "dataset", "epoch", "epochs",
        }
        chart_word_hits = len(
            set(re.findall(r"[a-z]{3,}", all_text)) & chart_vocab
        )
        label_count = len(text_content)

        # ── 3. Score candidate types from features ───────────────
        scores: dict[str, float] = {}

        # Labeled / annotated diagram:
        # One large body + many small labeled shapes around it
        s = 0.0
        if has_one_large and n > 3:
            s += 2.0
        if small_ratio > 0.5:
            s += 1.0
        if label_count >= 3:
            s += 1.0
        if irregular_ratio > 0.3:
            s += 0.5  # organic/irregular shapes → scientific content
        if layout in ("freeform", "radial"):
            s += 0.5
        scores["labeled_diagram"] = s

        # Bar chart: many aligned rectangles + axis text
        s = 0.0
        if n_rect > 3 and rect_ratio > 0.6:
            s += 2.5
        if has_axis:
            s += 1.5
        if has_numeric:
            s += 0.5
        if layout in ("left-to-right", "grid"):
            s += 0.5
        scores["bar_chart"] = s

        # Flowchart: rectangles connected in sequence
        s = 0.0
        if n_rect >= 2 and 0.5 < conn_density < 3.0:
            s += 2.0
        if layout in ("top-down", "left-to-right"):
            s += 1.5
        if shapes.get("diamond", 0) > 0 or shapes.get("pentagon", 0) > 0:
            s += 1.0  # decision nodes
        scores["flowchart"] = s

        # Network: high connectivity + many nodes
        s = 0.0
        if conn_density > 2.5:
            s += 2.0
        if n_circle > 3:
            s += 1.0
        if layout == "freeform" and n > 5:
            s += 0.5
        scores["network_diagram"] = s

        # Scatter plot: many small circles
        s = 0.0
        if n_circle > 5 and small_ratio > 0.7:
            s += 2.5
        if has_axis:
            s += 1.0
        scores["scatter_plot"] = s

        # Statistical / line chart: axis + numeric data + metric pairs
        s = 0.0
        if has_axis and has_numeric:
            s += 2.0
        if has_metric_pairs:
            s += 2.0
        if chart_word_hits >= 3:
            s += 1.5
        elif chart_word_hits >= 1:
            s += 0.5
        if n < 4 and label_count > 3:
            s += 1.0  # few shapes but lots of text → chart
        if n <= 2 and sizes.get("large", 0) == n:
            s += 1.0  # only large panels → chart background
        scores["statistical_chart"] = s

        # Schematic: grid of geometric shapes + units
        s = 0.0
        if layout == "grid" and rect_ratio > 0.4:
            s += 2.0
        if has_units:
            s += 1.0
        scores["schematic"] = s

        # ── 4. Pick best visual type ─────────────────────────────
        best_type = max(scores, key=lambda k: scores[k])
        best_score = scores[best_type]

        if best_score < 1.5:
            best_type = "diagram"  # confidence too low

        # ── 5. Domain refinement (only for labeled diagrams) ─────
        # Uses _DOMAIN_TAXONOMY — a data dict, not hardcoded logic.
        # Adding a new domain = adding one dict entry, zero code changes.
        if best_type == "labeled_diagram" and text_content:
            words = set(re.findall(r"[a-z]{3,}", all_text))
            best_domain_hits = 0
            for _domain, (type_label, keywords) in _DOMAIN_TAXONOMY.items():
                hits = len(words & keywords)
                if hits >= 2 and hits > best_domain_hits:
                    best_domain_hits = hits
                    best_type = type_label

        return best_type

    # ── Title inference ──────────────────────────────────────────────────

    @staticmethod
    def _infer_title(
        text_content: list[str],
        text_boxes: list[_TextBox],
        img_h: int,
    ) -> str:
        """Infer the most likely title, preferring top-positioned multi-word phrases."""
        if not text_content:
            return "Untitled"

        axis_pattern = re.compile(
            r"^[\d.]+$"           # bare numbers
            r"|^\d+\s*%$"         # percentages
            r"|^[a-z]\s*[-=]"     # axis ticks like "x -"
            r"|^\w+\s*\(.*\)$",   # axis labels like "Time (s)"
            re.IGNORECASE,
        )

        candidates: list[tuple[float, str]] = []
        for text, tb in zip(text_content, text_boxes):
            if len(text) <= 5:
                continue
            if axis_pattern.match(text.strip()):
                continue

            score = 0.0
            # Prefer text near the top of the image
            if tb.cy < img_h * 0.20:
                score += 3.0
            elif tb.cy < img_h * 0.35:
                score += 1.5
            # Prefer multi-word fragments
            word_count = len(text.split())
            if word_count >= 2:
                score += min(word_count, 6)
            # Prefer reasonable length
            if 10 < len(text) < 80:
                score += 1.0

            candidates.append((score, text))

        if candidates:
            candidates.sort(reverse=True)
            return candidates[0][1]

        # Fallback: first fragment > 5 chars
        for t in text_content:
            if len(t) > 5:
                return t
        return "Untitled"

    # ── Textual descriptions ─────────────────────────────────────────────

    @staticmethod
    def _build_spatial_description(
        elements: list[dict], connections: list[str], w: int, h: int,
        chart_data_series: list[dict] | None = None,
    ) -> str:
        """Build a prose spatial description with groupings and flow."""
        if not elements:
            return "No significant visual elements detected."

        parts: list[str] = []
        n = len(elements)
        shape_counts = Counter(e["shape"] for e in elements)

        # Overall composition
        shape_summary = ", ".join(
            f"{count} {shape}{'s' if count > 1 else ''}"
            for shape, count in shape_counts.most_common()
        )
        parts.append(
            f"The image ({w} x {h} pixels) contains {n} visual "
            f"elements: {shape_summary}."
        )

        # Spatial groupings by region
        groups: dict[str, list[str]] = {}
        for e in elements:
            groups.setdefault(e["position"], []).append(e["name"])

        if len(groups) > 1:
            group_descs: list[str] = []
            for pos in sorted(groups, key=lambda p: len(groups[p]), reverse=True):
                names = groups[pos]
                region = pos.replace("-", " ")
                if len(names) == 1:
                    group_descs.append(f"'{names[0]}' in the {region}")
                else:
                    joined = ", ".join(f"'{n}'" for n in names[:3])
                    extra = f" and {len(names) - 3} more" if len(names) > 3 else ""
                    group_descs.append(f"{joined}{extra} in the {region}")
            parts.append("Spatially: " + "; ".join(group_descs) + ".")

        # Flow direction from connections
        if connections:
            flow = _infer_flow_direction(connections)
            parts.append(
                f"There are {len(connections)} inferred connections "
                f"between elements, suggesting a {flow} arrangement."
            )

        # Chart-specific series info
        if chart_data_series:
            series_names = [s["name"] for s in chart_data_series if s.get("name")]
            if series_names:
                parts.append(
                    f"The chart presents {len(series_names)} data "
                    f"series: {', '.join(series_names)}."
                )

        return " ".join(parts)

    @staticmethod
    def _build_full_representation(
        diagram_type: str, title: str, layout: str,
        elements: list[dict], connections: list[str],
        text_content: list[str], palette: list[str],
        spatial: str, w: int, h: int,
        chart_data_series: list[dict] | None = None,
        image_type: str = "diagram",
    ) -> str:
        """Build a natural-language description detailed enough to recreate the image."""
        paras: list[str] = []

        # ── Paragraph 1: Overview ─────────────────────────────────────
        palette_desc = ", ".join(
            f"{_nearest_color_name(c)} ({c})" for c in palette[:5]
        )
        paras.append(
            f'This is a {diagram_type.replace("_", " ")} titled "{title}", '
            f"presented in a {layout} layout on a {w} x {h} pixel canvas. "
            f"The dominant color palette consists of {palette_desc}."
        )

        # ── Paragraph 2: Elements grouped by region ───────────────────
        if elements:
            position_groups: dict[str, list[dict]] = {}
            for e in elements:
                position_groups.setdefault(e["position"], []).append(e)

            elem_sentences: list[str] = []
            for pos in sorted(position_groups):
                region = pos.replace("-", " ")
                group = position_groups[pos]
                descs: list[str] = []
                for e in group:
                    color_name = _nearest_color_name(e["color"])
                    labels = e.get("_labels", [])
                    extra_labels = ""
                    if labels and len(labels) > 1:
                        extra_labels = (
                            f" (also annotated: "
                            f"{', '.join(repr(l) for l in labels[1:])})"
                        )
                    descs.append(
                        f"a {e['size']} {e['shape']} named '{e['name']}' "
                        f"colored {color_name} ({e['color']}){extra_labels}"
                    )
                if len(descs) == 1:
                    elem_sentences.append(
                        f"In the {region} region, there is {descs[0]}."
                    )
                else:
                    joined = "; ".join(descs)
                    elem_sentences.append(
                        f"The {region} region contains: {joined}."
                    )
            paras.append(" ".join(elem_sentences))

        # ── Paragraph 3: Connections ──────────────────────────────────
        if connections:
            conn_sentences: list[str] = []
            for c in connections:
                # "A -> B [directly below]" → "A connects to B, positioned directly below"
                # "A -> B [progression]"    → "A leads to B"
                conn_parts = c.split(" -> ", 1)
                if len(conn_parts) == 2:
                    source = conn_parts[0]
                    target_and_dir = conn_parts[1]
                    bracket_start = target_and_dir.find("[")
                    if bracket_start >= 0:
                        target = target_and_dir[:bracket_start].strip()
                        direction = target_and_dir[bracket_start + 1:].rstrip("]")
                        if direction == "progression":
                            conn_sentences.append(
                                f"'{source}' leads to '{target}'"
                            )
                        elif direction == "arrow":
                            conn_sentences.append(
                                f"'{source}' connects to '{target}' "
                                f"via a drawn arrow"
                            )
                        else:
                            conn_sentences.append(
                                f"'{source}' connects to '{target}', "
                                f"positioned {direction}"
                            )
                    else:
                        conn_sentences.append(
                            f"'{source}' connects to '{target_and_dir}'"
                        )
                else:
                    conn_sentences.append(c)
            paras.append(
                "Connections between elements: " + ". ".join(conn_sentences) + "."
            )

        # ── Paragraph 4: Text content ─────────────────────────────────
        if text_content:
            associated: set[str] = set()
            for e in elements:
                for lbl in e.get("_labels", []):
                    associated.add(lbl)
            standalone = [t for t in text_content if t not in associated]

            parts: list[str] = []
            if associated:
                parts.append(
                    f"{len(associated)} text fragment(s) are associated with "
                    f"visual elements as labels"
                )
            if standalone:
                quoted = ", ".join(repr(s) for s in standalone[:10])
                extra = (
                    f" and {len(standalone) - 10} more"
                    if len(standalone) > 10 else ""
                )
                parts.append(
                    f"standalone text detected via OCR: {quoted}{extra}"
                )
            if parts:
                paras.append("Text content: " + "; ".join(parts) + ".")

        # ── Paragraph 5: Type-specific content ────────────────────────
        if image_type == "document":
            full_texts = [
                e.get("_full_text", e["name"]) for e in elements
            ]
            if full_texts:
                numbered = "\n".join(
                    f"  [{i + 1}] {t}" for i, t in enumerate(full_texts)
                )
                paras.append(f"Document content in reading order:\n{numbered}")

        elif image_type == "table":
            rows_dict: dict[int, list[tuple[int, str]]] = {}
            for e in elements:
                r = e.get("_row", 0)
                c = e.get("_col", 0)
                rows_dict.setdefault(r, []).append(
                    (c, e.get("_full_text", e["name"]))
                )
            if rows_dict:
                table_lines = []
                for r_idx in sorted(rows_dict):
                    cells = sorted(rows_dict[r_idx], key=lambda x: x[0])
                    table_lines.append(
                        " | ".join(text for _, text in cells)
                    )
                paras.append("Table content:\n" + "\n".join(table_lines))

        elif image_type == "code":
            code_text = "\n".join(text_content)
            if code_text:
                paras.append(f"Code content:\n```\n{code_text}\n```")

        # ── Chart data (conditional) ──────────────────────────────────
        if chart_data_series:
            series_descs: list[str] = []
            for s in chart_data_series:
                metrics = s.get("metrics", {})
                if metrics:
                    metrics_str = ", ".join(
                        f"{k}: {v}" for k, v in metrics.items()
                    )
                    series_descs.append(f"'{s['name']}' ({metrics_str})")
                elif s.get("name"):
                    series_descs.append(f"'{s['name']}'")
            if series_descs:
                paras.append(
                    "Chart data series: " + "; ".join(series_descs) + "."
                )

        # ── Paragraph 6: Spatial summary ──────────────────────────────
        paras.append(spatial)

        return "\n\n".join(paras)
