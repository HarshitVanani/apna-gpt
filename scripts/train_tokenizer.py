"""Learn a BPE tokenizer from the first few MB of a text file.

Example:
    python scripts/train_tokenizer.py --input data/train.txt --out data/tokenizer.json
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from apna_gpt.data import END_OF_TEXT
from apna_gpt.tokenizer import BPETokenizer


def read_sample(path: Path, megabytes: int) -> str:
    """Read the first `megabytes` MB of a UTF-8 text file."""
    with open(path, "rb") as file:
        raw = file.read(megabytes * 1024 * 1024)
    # "ignore" drops the half character that the cut may leave at the end.
    # Windows line endings are turned into \n, as prepare_data.py also does.
    return raw.decode("utf-8-sig", errors="ignore").replace("\r\n", "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 text file")
    parser.add_argument(
        "--sample-mb",
        type=int,
        default=20,
        help="train on the first N MB only, as BPE training in Python is slow (default: 20)",
    )
    parser.add_argument(
        "--vocab-size", type=int, default=8192, help="number of tokens (default: 8192)"
    )
    parser.add_argument("--out", type=Path, required=True, help="where to save tokenizer.json")
    args = parser.parse_args()
    if args.sample_mb < 1:
        parser.error("--sample-mb must be at least 1")

    try:
        text = read_sample(args.input, args.sample_mb)
        print(f"training on {len(text):,} characters of {args.input}", flush=True)
        start = time.monotonic()
        tokenizer = BPETokenizer.train(text, args.vocab_size, [END_OF_TEXT])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        # Write under another name first: an interrupted run must not leave a
        # half-written tokenizer.json that looks finished.
        temp_path = args.out.with_name(args.out.name + ".tmp")
        try:
            tokenizer.save(temp_path)
            os.replace(temp_path, args.out)
        finally:
            temp_path.unlink(missing_ok=True)  # already renamed away if all went well
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(
        f"saved {tokenizer.vocab_size} tokens to {args.out} "
        f"in {time.monotonic() - start:.0f} seconds"
    )


if __name__ == "__main__":
    main()
