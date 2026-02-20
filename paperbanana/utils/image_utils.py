import base64
from pathlib import Path

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def load_reference_images(folder: Path | None) -> list[Path]:
    """Return sorted list of image paths from folder. Empty list if folder is None or missing."""
    if not folder or not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def encode_image_base64(path: Path) -> tuple[str, str]:
    """Returns (base64_data, media_type) for Anthropic API image blocks."""
    media_type = _MEDIA_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise ValueError(
            f"Unsupported image type '{path.suffix}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")
    return data, media_type


def build_anthropic_image_block(path: Path) -> dict:
    """Return a single Anthropic content block dict for one image."""
    data, media_type = encode_image_base64(path)
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
    }


def save_image_bytes(image_bytes: bytes, output_path: Path) -> Path:
    """Save raw bytes as PNG. Creates parent directories if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(image_bytes)
    return output_path
