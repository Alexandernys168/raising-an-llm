"""Text heuristics and feature extraction."""

import re
import string
from typing import Dict, Any
from transformers import AutoTokenizer


def compute_heuristics(
    text: str,
    tokenizer: AutoTokenizer,
    max_length: int = 1024
) -> Dict[str, Any]:
    """
    Compute various text heuristics and readability metrics.

    Args:
        text: Input text
        tokenizer: Tokenizer for token counting
        max_length: Maximum length for tokenization

    Returns:
        Dictionary of heuristic features including:
        - words: word count
        - sents: sentence count
        - wps: words per sentence
        - ttr: type-token ratio (unique words / total words)
        - tokens: token count
        - ppw: tokens per word
        - digit_ratio: ratio of digits
        - punct_ratio: ratio of punctuation
        - upper_ratio: ratio of uppercase letters
        - nonascii: binary indicator for non-ASCII characters
        - fk_grade: Flesch-Kincaid grade (if textstat available)
        - flesch_re: Flesch reading ease (if textstat available)
    """
    # Basic counts
    num_chars = len(text)

    # Sentence count heuristic
    normalized = re.sub(r"[.!?]+", ".", text)
    sentences = [s.strip() for s in re.split(r"[.\n]+", normalized) if s.strip()]
    num_sentences = max(1, len(sentences))

    # Word analysis
    words = re.findall(r"\b\w+\b", text, flags=re.UNICODE)
    num_words = max(1, len(words))
    unique_words = len(set(w.lower() for w in words))

    # Token count
    encoding = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    num_tokens = int(encoding["input_ids"].size(-1))

    # Character type ratios
    num_letters = sum(ch.isalpha() for ch in text)
    num_digits = sum(ch.isdigit() for ch in text)
    punctuation_chars = set(string.punctuation + """''—–·•…")
    num_punct = sum(ch in punctuation_chars for ch in text)
    num_uppers = sum(ch.isupper() for ch in text)

    heuristics = {
        "words": num_words,
        "sents": num_sentences,
        "wps": num_words / num_sentences,
        "ttr": unique_words / num_words,
        "tokens": num_tokens,
        "ppw": num_tokens / num_words,
        "digit_ratio": num_digits / max(1, num_chars),
        "punct_ratio": num_punct / max(1, num_chars),
        "upper_ratio": num_uppers / max(1, num_letters) if num_letters else 0.0,
        "nonascii": int(any(ord(c) > 127 for c in text)),
    }

    # Optional readability metrics (requires textstat package)
    try:
        import textstat
        heuristics["fk_grade"] = float(textstat.flesch_kincaid_grade(text))
        heuristics["flesch_re"] = float(textstat.flesch_reading_ease(text))
    except (ImportError, Exception):
        heuristics["fk_grade"] = ""
        heuristics["flesch_re"] = ""

    return heuristics
