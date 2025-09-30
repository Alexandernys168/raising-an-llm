#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

from tokenizers import Tokenizer


def words_in(s: str) -> int:
    return len(re.findall(r"\S+", s))


def iter_lines(path: Path, max_docs: int | None = None):
    c = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            yield s
            c += 1
            if max_docs and c >= max_docs:
                return


def avg_ppw_for_file(tok: Tokenizer, path: Path, max_docs: int | None) -> float:
    pieces = 0
    words = 0
    for s in iter_lines(path, max_docs):
        enc = tok.encode(s, add_special_tokens=False)  # viktigt: inga BOS/EOS i mätning
        pieces += len(enc.ids)
        words += max(words_in(s), 1)
    return (pieces / words) if words else 0.0


def main():
    ap = argparse.ArgumentParser(description="Validate tokenizer: avg pieces/word + smoke tests")
    ap.add_argument("--tokenizer", required=True, help="Path till HF Tokenizers JSON")
    ap.add_argument("--sample", nargs="+", required=True,
                    help="En eller flera .train-filer (paths eller globbar)")
    ap.add_argument("--out", required=True, help="Path till reports/tokenizer_stats.json")
    ap.add_argument("--max-docs", type=int, default=100_000,
                    help="Max rader per fil för validering (None för alla)")
    ap.add_argument("--roundtrip-sample", default="Hello lower world! 🚀 Numbers: 12345.",
                    help="Sträng för rundturstest")
    args = ap.parse_args()

    # expandera globbar
    files: List[Path] = []
    for pat in args.sample:
        matches = list(Path().glob(pat))
        if not matches:
            matches = [Path(pat)]
        files.extend(matches)
    files = [p.resolve() for p in files]

    tok = Tokenizer.from_file(args.tokenizer)

    # smoke: round-trip och unk-koll
    test = args.roundtrip_sample
    enc = tok.encode(test)
    roundtrip_ok = (tok.decode(enc.ids) == test)
    has_unk = any(t == "<unk>" for t in enc.tokens)

    # beräkna ppw per källa + totalt
    by_source: Dict[str, float] = {}
    total_pieces, total_words = 0, 0
    for p in files:
        val = avg_ppw_for_file(tok, p, args.max_docs)
        by_source[p.stem] = round(val, 3)

        # summera till total
        pieces = 0
        words = 0
        for s in iter_lines(p, args.max_docs):
            e = tok.encode(s, add_special_tokens=False)
            pieces += len(e.ids)
            words += max(words_in(s), 1)
        total_pieces += pieces
        total_words += words

    overall = round((total_pieces / total_words) if total_words else 0.0, 3)

    report = {
        "tokenizer_path": str(Path(args.tokenizer).resolve()),
        "roundtrip_ok": roundtrip_ok,
        "contains_unk_in_roundtrip_sample": has_unk,
        "avg_pieces_per_word": overall,
        "by_source": dict(sorted(by_source.items())),
        "max_docs_per_file": args.max_docs,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
