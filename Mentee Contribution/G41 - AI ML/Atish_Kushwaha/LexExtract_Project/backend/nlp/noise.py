"""Deterministic OCR-like text corruption used only for augmentation/testing."""
import random


def add_ocr_noise(text: str, seed: int = 17, probability: float = 0.025) -> str:
    rng = random.Random(seed)
    replacements = {"O": "0", "0": "O", "l": "1", "1": "l", "m": "rn"}
    output = []
    for char in text:
        if char in replacements and rng.random() < probability:
            output.append(replacements[char])
        elif char in ",.;:" and rng.random() < probability:
            continue
        else:
            output.append(char)
    return "".join(output)
