"""OCR simulation helpers for the web demo."""
from .noise import add_ocr_noise


def maybe_corrupt(text: str, enabled: bool) -> str:
    return add_ocr_noise(text) if enabled else text
