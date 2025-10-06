"""Model loading and inference utilities."""

from typing import Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def build_model(
    model_id: str,
    device: str = None,
    dtype: torch.dtype = None,
    max_length: int = 1024
) -> Tuple[AutoTokenizer, AutoModelForCausalLM, int]:
    """
    Load a pretrained model and tokenizer for perplexity computation.

    Args:
        model_id: Hugging Face model identifier
        device: Device to load model on (defaults to cuda if available)
        dtype: Data type for model weights (defaults to float16 on cuda)
        max_length: Maximum sequence length

    Returns:
        Tuple of (tokenizer, model, effective_max_length)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if dtype is None:
        dtype = torch.float16 if torch.cuda.is_available() else None

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype
    ).to(device).eval()

    # Determine effective max length
    model_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(model_max, int) and 0 < model_max < 10**9:
        effective_max_length = min(max_length, model_max)
    else:
        effective_max_length = max_length

    return tokenizer, model, effective_max_length


@torch.inference_mode()
def mean_nll_sliding(
    text: str,
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    device: str,
    max_length: int,
    window: int = 1024,
    stride: int = 1024
) -> float:
    """
    Compute mean negative log-likelihood using sliding window for long sequences.

    Args:
        text: Input text to score
        tokenizer: Tokenizer for the model
        model: Language model
        device: Device where model is located
        max_length: Maximum sequence length
        window: Window size for sliding window
        stride: Stride for sliding window (window=stride means no overlap)

    Returns:
        Mean negative log-likelihood (cross-entropy loss)
    """
    # Tokenize without truncation
    encoding = tokenizer(text, return_tensors="pt", truncation=False)
    input_ids = encoding["input_ids"][0].to(device)
    seq_length = input_ids.size(0)

    # Fast path: process in single shot if sequence fits
    window_size = min(window, max_length)
    if seq_length <= window_size:
        outputs = model(
            input_ids=input_ids.unsqueeze(0),
            labels=input_ids.unsqueeze(0)
        )
        return float(outputs.loss.item())

    # Sliding window approach for long sequences
    losses = []
    position = 0

    while position < seq_length:
        end_position = min(position + window_size, seq_length)
        chunk = input_ids[position:end_position].unsqueeze(0)

        outputs = model(input_ids=chunk, labels=chunk)
        losses.append(float(outputs.loss.item()))

        if end_position == seq_length:
            break
        position += stride

    return sum(losses) / len(losses)
