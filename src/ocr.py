"""OCR helpers: extract text from images.

Primary engine: Tesseract via pytesseract (needs the tesseract binary).
Optional fallback: EasyOCR if installed (pip install easyocr).
"""

from __future__ import annotations

import io
import shutil


class OCRUnavailableError(RuntimeError):
    pass


def _ocr_with_tesseract(image) -> str:
    if shutil.which("tesseract") is None:
        raise OCRUnavailableError(
            "Tesseract OCR binary is not installed. Install it first "
            "(Windows: https://github.com/UB-Mannheim/tesseract/wiki, "
            "macOS: brew install tesseract, Ubuntu: sudo apt install tesseract-ocr), "
            "or use the provided Dockerfile which includes it."
        )
    import pytesseract

    return pytesseract.image_to_string(image).strip()


def _ocr_with_easyocr(image) -> str:
    import numpy as np
    import easyocr

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    results = reader.readtext(np.array(image))
    return " ".join(text for _, text, _ in results).strip()


def extract_text_from_image(image) -> str:
    """Extract text from a PIL Image. Raises OCRUnavailableError with guidance."""
    try:
        return _ocr_with_tesseract(image)
    except OCRUnavailableError:
        try:
            return _ocr_with_easyocr(image)
        except ImportError:
            raise
    except ImportError as exc:
        raise OCRUnavailableError(
            "pytesseract is not installed. Run: pip install -r requirements.txt"
        ) from exc


def extract_text_from_image_bytes(data: bytes) -> str:
    from PIL import Image

    image = Image.open(io.BytesIO(data)).convert("RGB")
    return extract_text_from_image(image)
