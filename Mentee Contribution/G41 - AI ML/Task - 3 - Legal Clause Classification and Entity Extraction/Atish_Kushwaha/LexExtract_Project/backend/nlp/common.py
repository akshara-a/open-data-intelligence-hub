"""Shared text utilities. Token offsets always refer to the original text."""
import re
from typing import List, Dict

TOKEN_PATTERN = re.compile(r"\$?\d+(?:[,./:-]\d+)*%?|[A-Za-z]+(?:['’-][A-Za-z]+)*|[^\w\s]", re.UNICODE)


def tokenize_with_offsets(text: str) -> List[Dict[str, object]]:
    """Return tokens with exact character offsets in the input string."""
    return [
        {"text": match.group(0), "start": match.start(), "end": match.end()}
        for match in TOKEN_PATTERN.finditer(text)
    ]


def split_sentences(text: str) -> List[str]:
    """A lightweight sentence splitter that keeps useful training examples."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()
