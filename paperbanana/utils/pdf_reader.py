import re
from pathlib import Path
from pypdf import PdfReader


def extract_text_from_pdf(path: Path) -> str:
    """
    Extract all text from a PDF. Raises ValueError if no text found
    (likely a scanned PDF that needs OCR).
    """
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text(extraction_mode="layout")
        if text:
            pages.append(f"[Page {i + 1}]\n{text}")
    if not pages:
        raise ValueError(
            f"No extractable text found in '{path}'. "
            "If this is a scanned PDF, convert it to text first and use --text or a .txt file."
        )
    return "\n\n".join(pages)


def extract_methodology_section(full_text: str) -> str:
    """
    Heuristic extraction of methodology/approach section.
    Falls back to first 4000 chars of full text if no section header is found.
    """
    pattern = re.compile(
        r"(?:^|\n)(?:\d+\.?\s+)?(?:Method(?:ology)?|Approach|Framework|System|"
        r"Model|Architecture|Proposed\s+Method|Our\s+Method)\b(.+?)"
        r"(?=\n\s*\n\s*(?:\d+\.?\s+)?\w)",
        re.IGNORECASE | re.DOTALL,
    )
    match = pattern.search(full_text)
    if match:
        return match.group(0).strip()
    return full_text[:4000]
