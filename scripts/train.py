"""Train a GPT from token files. Running the same command again resumes.

Example:
    python scripts/train.py --preset mini --tokenizer tokenizer.json \
        --data-dir data --out-dir runs/mini
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import torch

from apna_gpt.model import MINI_CONFIG, GPTConfig
from apna_gpt.tokenizer import BPETokenizer
from apna_gpt.train import TrainConfig, TrainingDiverged, train

# Apna GPT Mini on Colab's free T4, meant to fit in about 2 to 4 hours.
# (An estimate, not yet measured. The progress lines show the real speed.)
#   batch_size 64 x grad_accum 2: 128 windows per step. 64 at a time fits easily
#       in the T4's memory, and adding up two batches gives a steadier gradient.
#   max_iters 20000: 20000 x 128 x 256 = about 655 million tokens, roughly one
#       pass over TinyStories.
#   lr 1e-3 -> 1e-4, warmup 1000: usual values for a GPT this small; the warmup
#       is 5% of the run.
#   eval_interval 500: a checkpoint every few minutes, so a disconnect loses
#       little. eval_iters 100: enough batches for a smooth loss curve.
MINI_TRAIN = TrainConfig(
    batch_size=64,
    grad_accum=2,
    max_iters=20_000,
    lr=1e-3,
    min_lr=1e-4,
    warmup_iters=1000,
    eval_interval=500,
    eval_iters=100,
)
# A toy model for tests: seconds on a CPU. It learns nothing useful.
TINY_TRAIN = TrainConfig(
    batch_size=4,
    grad_accum=1,
    max_iters=200,
    lr=1e-3,
    min_lr=1e-4,
    warmup_iters=5,
    eval_interval=10,
    eval_iters=2,
)
TINY_CONFIG = GPTConfig(vocab_size=8192, block_size=16, n_layer=2, n_head=2, n_embd=32)

# mini uses PyTorch's fused attention: the same maths as our own, but faster.
# The vocab_size of a preset is replaced by the tokenizer's.
PRESETS = {
    "mini": (dataclasses.replace(MINI_CONFIG, use_sdpa=True), MINI_TRAIN),
    "tiny": (TINY_CONFIG, TINY_TRAIN),
}


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a GPT.")
    parser.add_argument("--preset", choices=PRESETS, default="mini", help="default: mini")
    parser.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json")
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="folder with train.bin and val.bin"
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="folder for checkpoints and log.csv"
    )
    parser.add_argument("--max-iters", type=positive, help="length of the run in optimizer steps")
    parser.add_argument(
        "--stop-after", type=positive, help="stop early at this step; resume later to finish"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="default: cuda")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="continue from out-dir/last.pt if it exists (default: resume)",
    )
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.exit(1, "error: no CUDA GPU found; use --device cpu, or turn on a GPU\n")

    try:
        tokenizer = BPETokenizer.load(args.tokenizer)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: cannot load tokenizer {args.tokenizer}: {error}\n")

    model_cfg, train_cfg = PRESETS[args.preset]
    model_cfg = dataclasses.replace(model_cfg, vocab_size=tokenizer.vocab_size)
    train_cfg = dataclasses.replace(
        train_cfg, device=args.device, max_iters=args.max_iters or train_cfg.max_iters
    )
    try:
        best = train(
            model_cfg,
            train_cfg,
            args.data_dir / "train.bin",
            args.data_dir / "val.bin",
            args.out_dir,
            resume=args.resume,
            stop_after=args.stop_after,
        )
    except (OSError, ValueError, TrainingDiverged) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"best checkpoint: {best}")


if __name__ == "__main__":
    main()
