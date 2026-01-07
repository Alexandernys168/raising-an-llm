"""Text processing utilities."""

import re
import unicodedata
from typing import Dict


def normalize_text_basic(text: str) -> str:
    """
    Normalize text by applying NFKC normalization and standardizing quotes and punctuation.

    Args:
        text: Input text to normalize

    Returns:
        Normalized text
    """
    text = unicodedata.normalize("NFKC", text)
    return (text.replace("'", "'").replace("'", "'")
                .replace(""", '"').replace(""", '"')
                .replace("–", "-").replace("—", "-").replace("…", "..."))


def pick_text(row: Dict) -> str:
    """
    Extract text content from a dataset row by trying common field names.

    Args:
        row: Dictionary representing a dataset row

    Returns:
        Text content from the row

    Raises:
        ValueError: If no text field found
    """
    # Try common text field names
    for key in ("text", "content", "document", "raw", "source"):
        if key in row and isinstance(row[key], str) and row[key].strip():
            return row[key]

    # Try any string field
    for value in row.values():
        if isinstance(value, str) and value.strip():
            return value

    # Last resort: stringify the entire row
    return str(row)


def pick_source(row: Dict) -> str:
    """
    Extract source/domain information from a dataset row.

    Args:
        row: Dictionary representing a dataset row

    Returns:
        Source identifier or empty string if not found
    """
    for key in ("source", "domain", "corpus", "dataset", "origin"):
        if key in row and isinstance(row[key], str) and row[key].strip():
            return row[key]
    return ""


def simple_sentence_count(text: str) -> int:
    """
    Estimate sentence count using simple punctuation-based heuristics.

    Args:
        text: Input text

    Returns:
        Estimated number of sentences (minimum 1)
    """
    # Normalize multiple punctuation to single period
    text = re.sub(r"[.!?]+", ".", text)
    # Split on periods and newlines
    parts = [p.strip() for p in re.split(r"[.\n]+", text)]
    parts = [p for p in parts if p]
    return max(1, len(parts))


def compact_preview(text: str, max_length: int = 1000) -> str:
    """
    Create a compact preview of text by removing newlines and truncating.

    Args:
        text: Input text
        max_length: Maximum preview length

    Returns:
        Compact text preview
    """
    preview = text.replace("\n", " ")
    return preview if len(preview) <= max_length else preview[:max_length] + "..."
