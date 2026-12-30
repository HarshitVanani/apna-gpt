"""Turn a TinyStories text file into a .bin file of token ids.

Run it once for each split:
    python scripts/prepare_data.py --input train.txt --tokenizer tokenizer.json --out data/train.bin
    python scripts/prepare_data.py --input valid.txt --tokenizer tokenizer.json --out data/val.bin
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from apna_gpt.data import prepare_tinystories
from apna_gpt.tokenizer import BPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Tokenize stories into a uint16 .bin file.")
    parser.add_argument(
        "--input", type=Path, required=True, help="stories separated by <|endoftext|>"
    )
    parser.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json")
    parser.add_argument("--out", type=Path, required=True, help="output .bin file")
    parser.add_argument(
        "--workers", type=int, default=1, help="processes that tokenize at once (default: 1)"
    )
    args = parser.parse_args()

    try:
        tokenizer = BPETokenizer.load(args.tokenizer)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: cannot load tokenizer {args.tokenizer}: {error}\n")
    try:
        start = time.monotonic()
        total = prepare_tinystories(args.input, tokenizer, args.out, workers=args.workers)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"wrote {total:,} tokens to {args.out} in {time.monotonic() - start:.1f} seconds")


# Required on Windows: each worker process imports this file again.
if __name__ == "__main__":
    main()
