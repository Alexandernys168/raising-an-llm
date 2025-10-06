"""Rank text samples by ensemble perplexity."""

import math
from typing import List, Dict
import torch
from datasets import load_dataset

from .text_utils import normalize_text_basic, pick_text, compact_preview
from .model_utils import build_model, mean_nll_sliding


# Default configuration
DEFAULT_MODELS = [
    "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
    "EleutherAI/pythia-1.4b-deduped",
    "microsoft/phi-2",
]
MODEL_TAGS = ["tl1.1b", "py1.4b", "phi2"]
DATASET_ID = "ltg/babylm-2024-baby-cosmo-fine-10m"
SPLIT = "train"
MAX_LENGTH = 1024
TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else None


def score_texts(texts: List[str], models: List[str] = None, tags: List[str] = None) -> List[Dict]:
    """
    Score multiple texts and rank by ensemble perplexity.

    Args:
        texts: List of texts to score
        models: List of model IDs (defaults to DEFAULT_MODELS)
        tags: List of model tags (defaults to MODEL_TAGS)

    Returns:
        List of result dictionaries, sorted by ensemble PPL (hardest → easiest)
    """
    if models is None:
        models = DEFAULT_MODELS
    if tags is None:
        tags = MODEL_TAGS

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load all models
    model_packs = []
    for model_id in models:
        tokenizer, model, eff_max = build_model(
            model_id,
            device=device,
            dtype=TORCH_DTYPE,
            max_length=MAX_LENGTH
        )
        model_packs.append((model_id, tokenizer, model, eff_max))

    # Score each text
    results = []
    for idx, raw_text in enumerate(texts):
        text = normalize_text_basic(raw_text)
        mean_nlls = []
        perplexities = []

        for _, tokenizer, model, eff_max in model_packs:
            nll = mean_nll_sliding(text, tokenizer, model, device, eff_max)
            mean_nlls.append(nll)
            perplexities.append(math.exp(nll))

        # Ensemble: average NLL then exponentiate
        ensemble_ppl = math.exp(sum(mean_nlls) / len(mean_nlls))

        results.append({
            "idx": idx,
            "text": raw_text,
            "ppls": perplexities,
            "ens": ensemble_ppl
        })

    # Rank by ensemble perplexity: highest (hardest) → lowest (easiest)
    results.sort(key=lambda r: r["ens"], reverse=True)

    return results


def print_ranking(results: List[Dict], tags: List[str] = None):
    """
    Print ranking results in a readable format.

    Args:
        results: List of result dictionaries from score_texts
        tags: Model tags for display
    """
    if tags is None:
        tags = MODEL_TAGS

    print("\n=== Difficulty ranking (hardest → easiest) ===\n")
    for rank, result in enumerate(results, 1):
        per_model = " | ".join(
            f"{tag}={ppl:.3f}"
            for tag, ppl in zip(tags, result["ppls"])
        )
        print(f"{rank:2d}. ens={result['ens']:.3f}  [{per_model}]")
        print(f"    {compact_preview(result['text'])}\n")


def rank_custom_texts(texts: List[str]):
    """Rank custom text samples by difficulty."""
    results = score_texts(texts)
    print_ranking(results)


def rank_dataset_samples(
    indices: List[int],
    dataset_id: str = DATASET_ID,
    split: str = SPLIT
):
    """
    Rank samples from a dataset by difficulty.

    Args:
        indices: List of dataset indices to sample
        dataset_id: Hugging Face dataset identifier
        split: Dataset split to use
    """
    dataset = load_dataset(dataset_id, split=split)
    texts = [pick_text(dataset[i]) for i in indices if 0 <= i < len(dataset)]
    results = score_texts(texts)
    print_ranking(results)


def main():
    """Main execution for standalone usage."""
    # Example: rank dataset samples
    indices = [i * 100 for i in range(100)]
    rank_dataset_samples(indices)


if __name__ == "__main__":
    main()
