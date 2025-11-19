#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
from typing import Iterable, List

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC, Sequence as NormSeq
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from tokenizers.processors import TemplateProcessing
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

from transformers import PreTrainedTokenizerFast

def iter_lines(paths: List[Path], max_docs: int | None = None) -> Iterable[str]:
    count = 0
    for p in paths:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                yield s
                count += 1
                if max_docs and count >= max_docs:
                    return


def iter_hf_dataset(dataset_name: str, text_column: str = "text", max_docs: int | None = None, token: str | None = None) -> Iterable[str]:
    """Iterate over text from a HuggingFace dataset."""
    dataset = load_dataset(dataset_name, split="train", token=token)
    count = 0
    for example in dataset:
        text = example.get(text_column, "")
        if not text:
            continue
        # Split by lines to maintain similar behavior to file-based iteration
        for line in text.split("\n"):
            s = line.strip()
            if not s:
                continue
            yield s
            count += 1
            if max_docs and count >= max_docs:
                return


def main():
    ap = argparse.ArgumentParser(description="Train a ByteLevel BPE tokenizer (case sensitive, NFKC)")
    input_group = ap.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--in", dest="inputs", nargs="+",
                    help="En eller flera .train-filer (paths eller globbar)")
    input_group.add_argument("--hf-dataset", dest="hf_dataset",
                    help="HuggingFace dataset name (e.g., 'Raising-an-llm/babylm-10m-easy-medium-hard-split')")
    ap.add_argument("--text-column", default="text",
                    help="Column name containing text in HuggingFace dataset (default: text)")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--max-docs", type=int, default=None,
                    help="Valfritt: begränsa antal rader för snabbtest")
    ap.add_argument("--hf-token", dest="hf_token", default=None,
                    help="HuggingFace access token (or set HF_TOKEN env var)")
    ap.add_argument("--out", required=True, help="Sökväg till HF Tokenizers mapp som ska sparas")
    args = ap.parse_args()

    # Determine data source
    if args.hf_dataset:
        token = args.hf_token or os.environ.get("HF_TOKEN")
        data_iterator = iter_hf_dataset(args.hf_dataset, args.text_column, args.max_docs, token=token)
        print(f"Training tokenizer from HuggingFace dataset: {args.hf_dataset}")
    else:
        # expandera globbar
        paths: List[Path] = []
        for pat in args.inputs:
            matches = list(Path().glob(pat))
            if not matches:
                matches = [Path(pat)]
            paths.extend(matches)
        paths = [p.resolve() for p in paths]
        data_iterator = iter_lines(paths, args.max_docs)
        print(f"Training tokenizer from {len(paths)} file(s)")

    SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]

    tok = Tokenizer(BPE(unk_token="<unk>", byte_fallback=True))
    tok.normalizer = NormSeq([NFKC()])
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        show_progress=True,
        special_tokens=SPECIALS,
        initial_alphabet=ByteLevel.alphabet(),  # alla 256 byte säkrade
    )

    tok.train_from_iterator(data_iterator, trainer=trainer)

    tok.post_processor = TemplateProcessing(
        single="<bos> $A <eos>",
        pair="<bos> $A <eos> <bos> $B <eos>",
        special_tokens=[("<bos>", SPECIALS.index("<bos>")),
                        ("<eos>", SPECIALS.index("<eos>"))]
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pretrained = PreTrainedTokenizerFast(tokenizer_object=tok,
                                         bos_token="<bos>",
                                         eos_token="<eos>")
    pretrained.save_pretrained(str(out_path))
    print(f"Saved tokenizer to {out_path}")


if __name__ == "__main__":
    main()
