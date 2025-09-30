"""Ensemble perplexity scoring for BabyLM dataset."""

import csv
import math
import os
import sys
import time
import argparse
from typing import List, Tuple
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

from .text_utils import normalize_text_basic, pick_text, pick_source
from .model_utils import build_model, mean_nll_sliding
from .heuristics import compute_heuristics


# Default configuration
DEFAULT_MODELS = [
    "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
    "EleutherAI/pythia-1.4b-deduped",
    "microsoft/phi-2",
]
DEFAULT_TAGS = ["tl1.1b", "py1.4b", "phi2"]
DATASET_ID = "ltg/babylm-2024-baby-cosmo-fine-10m"
SPLIT = "train"
MAX_LENGTH = 1024
WINDOW_SIZE = 1024
STRIDE = 1024
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if torch.cuda.is_available() else None
PRINT_EVERY = 1000


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Score BabyLM dataset with ensemble of language models"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="babylm10m_ppl.csv",
        help="Output CSV path"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=DEFAULT_MODELS,
        help="Hugging Face model IDs"
    )
    parser.add_argument(
        "--tags",
        type=str,
        nargs="+",
        default=DEFAULT_TAGS,
        help="Short labels for models (same order as --models)"
    )
    parser.add_argument("--max_len", type=int, default=MAX_LENGTH)
    parser.add_argument("--window", type=int, default=WINDOW_SIZE)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--print_every", type=int, default=PRINT_EVERY)
    parser.add_argument("--dataset", type=str, default=DATASET_ID)
    parser.add_argument("--split", type=str, default=SPLIT)
    return parser.parse_args()


def load_models(
    model_ids: List[str],
    max_length: int
) -> List[Tuple[str, AutoTokenizer, AutoModelForCausalLM, int]]:
    """
    Load all models for ensemble scoring.

    Args:
        model_ids: List of Hugging Face model identifiers
        max_length: Maximum sequence length

    Returns:
        List of tuples (model_id, tokenizer, model, effective_max_length)
    """
    print("Loading models...")
    models = []
    for model_id in model_ids:
        tokenizer, model, eff_max = build_model(
            model_id,
            device=DEVICE,
            dtype=DTYPE,
            max_length=max_length
        )
        models.append((model_id, tokenizer, model, eff_max))
        print(f"  Loaded {model_id} (effective_max_length={eff_max})")
    return models


def prepare_csv_writer(output_path: str, model_tags: List[str]) -> Tuple:
    """
    Create CSV file and writer with appropriate headers.

    Args:
        output_path: Path for output CSV
        model_tags: Short labels for each model

    Returns:
        Tuple of (file_handle, csv_writer)
    """
    fieldnames = ["idx", "source", "text"]

    # Add per-model columns
    for tag in model_tags:
        fieldnames.extend([f"mnll_{tag}", f"ppl_{tag}"])

    # Add ensemble and heuristics columns
    fieldnames.extend([
        "ppl_ensemble",
        "words", "sents", "wps", "ttr", "tokens", "ppw",
        "digit_ratio", "punct_ratio", "upper_ratio", "nonascii",
        "fk_grade", "flesch_re"
    ])

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    file_handle = open(output_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
    writer.writeheader()

    return file_handle, writer


def score_sample(
    text: str,
    models: List[Tuple],
    window: int,
    stride: int
) -> Tuple[List[float], List[float]]:
    """
    Score a single text sample with all models.

    Args:
        text: Text to score
        models: List of (model_id, tokenizer, model, max_length) tuples
        window: Window size for sliding window
        stride: Stride for sliding window

    Returns:
        Tuple of (mean_nlls, perplexities) for each model
    """
    mean_nlls = []
    perplexities = []

    for _, tokenizer, model, eff_max in models:
        nll = mean_nll_sliding(
            text,
            tokenizer,
            model,
            DEVICE,
            eff_max,
            window=window,
            stride=stride
        )
        mean_nlls.append(nll)
        perplexities.append(math.exp(nll))

    return mean_nlls, perplexities


def main():
    """Main execution function."""
    args = parse_args()

    if len(args.models) != len(args.tags):
        print("Error: --models and --tags must have same length", file=sys.stderr)
        sys.exit(1)

    print(f"Device: {DEVICE} | dtype: {DTYPE}")
    print(f"Parameters: max_len={args.max_len}, window={args.window}, stride={args.stride}")

    # Load models
    models = load_models(args.models, args.max_len)
    reference_tokenizer = models[0][1]  # Use first model's tokenizer for heuristics

    # Load dataset
    print(f"\nLoading dataset: {args.dataset} / {args.split}")
    dataset = load_dataset(args.dataset, split=args.split)

    # Prepare output CSV
    file_handle, csv_writer = prepare_csv_writer(args.out, args.tags)

    # Score all samples
    print("\nScoring...")
    start_time = time.time()
    last_print_time = start_time
    total_tokens = 0

    for idx, row in enumerate(dataset):
        # Extract and normalize text
        raw_text = pick_text(row)
        source = pick_source(row)
        normalized_text = normalize_text_basic(raw_text)

        # Score with ensemble
        mean_nlls, perplexities = score_sample(
            normalized_text,
            models,
            args.window,
            args.stride
        )

        # Compute ensemble perplexity (average of mean NLLs, then exp)
        ensemble_ppl = math.exp(sum(mean_nlls) / len(mean_nlls))

        # Compute text heuristics
        heuristics = compute_heuristics(normalized_text, reference_tokenizer, args.max_len)

        # Track tokens for throughput calculation
        token_count = models[0][1](
            normalized_text,
            return_tensors="pt",
            truncation=False
        )["input_ids"].size(-1)
        total_tokens += int(token_count)

        # Write CSV row
        record = {
            "idx": idx,
            "source": source,
            "text": raw_text,
            "ppl_ensemble": f"{ensemble_ppl:.6f}",
            "words": heuristics["words"],
            "sents": heuristics["sents"],
            "wps": f"{heuristics['wps']:.6f}",
            "ttr": f"{heuristics['ttr']:.6f}",
            "tokens": heuristics["tokens"],
            "ppw": f"{heuristics['ppw']:.6f}",
            "digit_ratio": f"{heuristics['digit_ratio']:.6f}",
            "punct_ratio": f"{heuristics['punct_ratio']:.6f}",
            "upper_ratio": f"{heuristics['upper_ratio']:.6f}",
            "nonascii": heuristics["nonascii"],
            "fk_grade": heuristics["fk_grade"],
            "flesch_re": heuristics["flesch_re"],
        }

        # Add per-model scores
        for tag, nll, ppl in zip(args.tags, mean_nlls, perplexities):
            record[f"mnll_{tag}"] = f"{nll:.8f}"
            record[f"ppl_{tag}"] = f"{ppl:.6f}"

        csv_writer.writerow(record)

        # Progress reporting
        if (idx + 1) % args.print_every == 0:
            current_time = time.time()
            chunk_time = current_time - last_print_time
            total_time = current_time - start_time
            throughput = total_tokens / total_time if total_time > 0 else 0.0

            print(
                f"[{idx + 1:,}] chunk_time={chunk_time:6.2f}s  "
                f"total_time={total_time / 3600:6.2f}h  "
                f"tokens={total_tokens:,}  "
                f"throughput={throughput:,.1f} tok/s"
            )
            last_print_time = current_time

    # Cleanup
    file_handle.close()
    total_time = time.time() - start_time
    avg_throughput = total_tokens / total_time if total_time > 0 else 0.0

    print(f"\nDone! Wrote: {args.out}")
    print(f"Total rows: {len(dataset):,}")
    print(f"Total time: {total_time / 3600:.2f} hours")
    print(f"Average throughput: {avg_throughput:,.1f} tokens/s")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
