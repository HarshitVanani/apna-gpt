"""Train a GPT, saving checkpoints that survive a disconnect.

Free Colab GPUs disconnect without warning, so two things matter here:

* resuming is exact: last.pt holds everything that decides the next step
  (weights, optimizer, loss scaler, iteration and the random states), so a
  stopped and resumed run does the same maths as one that never stopped;
* saving is crash-safe: a checkpoint is written under another name and then
  renamed, so the file on disk is always a complete one.

An "iteration" is one optimizer step.
"""

from __future__ import annotations

import csv
import dataclasses
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from apna_gpt.data import get_batch, load_tokens
from apna_gpt.model import GPT, GPTConfig


@dataclass
class TrainConfig:
    """The numbers that decide how a model is trained."""

    batch_size: int  # sequences per batch
    grad_accum: int  # batches added up before one optimizer step (a bigger effective batch)
    max_iters: int  # length of the whole run, in optimizer steps
    lr: float  # highest learning rate
    min_lr: float  # learning rate at the end of the run
    warmup_iters: int  # steps spent ramping the learning rate up
    weight_decay: float = 0.1  # pull weights towards zero (fights overfitting)
    grad_clip: float = 1.0  # longest gradient allowed, to stop sudden jumps
    eval_interval: int = 500  # measure the loss and save every this many steps
    eval_iters: int = 100  # batches averaged for each measurement
    seed: int = 1337  # same seed, same run
    device: str = "cuda"  # "cuda" or "cpu"
    mixed_precision: bool = True  # use 16-bit maths on the GPU: faster, less memory


class TrainingDiverged(RuntimeError):
    """The loss or the weights became NaN or infinite, so training cannot continue."""


def lr_at(it: int, cfg: TrainConfig) -> float:
    """The learning rate for step `it` (counting from 0)."""
    if it < cfg.warmup_iters:  # straight line up; "+ 1" so the first step is not zero
        return cfg.lr * (it + 1) / cfg.warmup_iters
    if it >= cfg.max_iters:
        return cfg.min_lr
    # Half a cosine wave: progress goes 0 -> 1, the factor goes smoothly 1 -> 0.
    progress = (it - cfg.warmup_iters) / (cfg.max_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (cfg.lr - cfg.min_lr)


def save_checkpoint(
    path: Path,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    it: int,
    model_cfg: GPTConfig,
    train_cfg: TrainConfig,
    best_val: float,
    *,
    scaler: torch.amp.GradScaler | None = None,
    generator: torch.Generator | None = None,
) -> None:
    """Write everything needed to carry on from step `it`, atomically (last.pt).

    `generator` is the one that picks the training batches.
    """
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "iteration": it,  # the next step to run
        # Plain dicts, so reading them does not depend on our classes staying the same.
        "model_cfg": dataclasses.asdict(model_cfg),
        "train_cfg": dataclasses.asdict(train_cfg),
        "best_val": best_val,
        # Random states: dropout uses torch's, batches use the generator.
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "data_rng": generator.get_state() if generator else None,
    }
    _atomic_save(checkpoint, path)


def save_best(path: Path, model: GPT, it: int, model_cfg: GPTConfig, best_val: float) -> None:
    """Write the best model so far (best.pt), atomically.

    Only what generating text needs: without the optimizer and random states the
    file is about a third of the size, so Google Drive does not fill up. It cannot
    be used to resume training; last.pt is for that.
    """
    checkpoint = {
        "model": model.state_dict(),
        "model_cfg": dataclasses.asdict(model_cfg),
        "iter": it,
        "best_val": best_val,
    }
    _atomic_save(checkpoint, path)


def _atomic_save(checkpoint: dict, path: Path) -> None:
    """torch.save that leaves either the old file or the whole new one at `path`."""
    path = Path(path)
    temp_path = path.with_name(path.name + ".tmp")  # same folder, so the rename is atomic
    try:
        with open(temp_path, "wb") as file:
            torch.save(checkpoint, file)
            file.flush()
            os.fsync(file.fileno())  # make sure the bytes are on disk before renaming
        os.replace(temp_path, path)  # the old file or the new one, never half of one
    except BaseException:  # also a Ctrl+C or a stopped notebook cell
        temp_path.unlink(missing_ok=True)
        raise


def load_checkpoint(path: Path, device: str) -> dict:
    """Read a checkpoint (last.pt or best.pt), with its tensors on `device`.

    weights_only=True: only tensors and plain Python values are read, so loading
    a file cannot run code hidden in it.
    """
    return torch.load(path, map_location=device, weights_only=True)


def _restore_rng(checkpoint: dict, generator: torch.Generator) -> None:
    """Put every random number generator back where the checkpoint left it."""
    # .cpu(): map_location may have moved these states to the GPU; they must be on the CPU.
    torch.set_rng_state(checkpoint["torch_rng"].cpu())
    if checkpoint["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
    generator.set_state(checkpoint["data_rng"].cpu())


def _make_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW with weight decay on the weight matrices only."""
    # Embeddings are 2-D too, so they must be named explicitly. The output layer
    # shares its matrix with the token embedding, so it is not decayed either.
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    decayed, plain = [], []
    for param in model.parameters():  # lists the shared matrix only once
        is_matrix = param.dim() == 2 and id(param) not in embeddings
        (decayed if is_matrix else plain).append(param)  # plain: biases, LayerNorm, embeddings
    groups = [
        {"params": decayed, "weight_decay": cfg.weight_decay},
        {"params": plain, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95))


def _amp_settings(device: str, mixed_precision: bool) -> tuple[torch.dtype | None, bool]:
    """Choose the number format: (autocast type, whether a loss scaler is needed)."""
    if not (mixed_precision and device.startswith("cuda")):
        return None, False  # ordinary 32-bit maths
    # Real bf16 hardware starts at compute capability 8. Do not ask
    # torch.cuda.is_bf16_supported(): it also says yes to slow emulated bf16.
    if torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16, False  # wide range of values, so no scaling needed
    return torch.float16, True  # Colab's T4 (capability 7.5) takes this path


def _precision(cfg: TrainConfig) -> tuple[torch.dtype | None, torch.amp.GradScaler | None]:
    """The autocast type and, for fp16, the loss scaler."""
    dtype, needs_scaler = _amp_settings(cfg.device, cfg.mixed_precision)
    # Tiny fp16 gradients would round to zero, so the scaler multiplies the loss up
    # and divides the gradients down again.
    return dtype, torch.amp.GradScaler("cuda") if needs_scaler else None


def _autocast(dtype: torch.dtype | None):
    """A block in which PyTorch runs suitable operations in 16 bits."""
    return torch.autocast("cuda", dtype=dtype) if dtype else nullcontext()


@torch.no_grad()
def _estimate_loss(
    model: GPT,
    data: np.ndarray,
    cfg: TrainConfig,
    generator: torch.Generator,
    dtype: torch.dtype | None,
) -> float:
    """Average the loss over a few random batches, with dropout off."""
    model.eval()
    total = 0.0
    for _ in range(cfg.eval_iters):
        x, y = get_batch(data, model.config.block_size, cfg.batch_size, cfg.device, generator)
        with _autocast(dtype):
            total += model(x, y)[1].item()
    model.train()
    return total / cfg.eval_iters


def _append_log(path: Path, row: list) -> None:
    """Add one line to log.csv, writing the header first if the file is new."""
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(["iter", "train_loss", "val_loss", "lr"])
        writer.writerow(row)


def train(
    model_cfg: GPTConfig,
    train_cfg: TrainConfig,
    train_bin: Path,
    val_bin: Path,
    out_dir: Path,
    resume: bool = True,
    stop_after: int | None = None,
) -> Path:
    """Train a GPT and return the path of the best checkpoint, out_dir/best.pt.

    out_dir also gets last.pt (the newest state, used to resume) and log.csv.
    With resume=True an existing last.pt is continued. `stop_after` stops at that
    step without changing the learning rate schedule, which follows max_iters.
    A progress line is printed at every measurement.
    """
    cfg = train_cfg
    out_dir = Path(out_dir)
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if last_path.exists() and not resume:
        raise FileExistsError(f"{last_path} exists; resume it or choose another folder")

    train_data, val_data = load_tokens(train_bin), load_tokens(val_bin)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed everything before building the model, so its starting weights repeat.
    torch.manual_seed(cfg.seed)  # also seeds the GPU
    generator = torch.Generator().manual_seed(cfg.seed)  # picks the training batches
    model = GPT(model_cfg).to(cfg.device)
    optimizer = _make_optimizer(model, cfg)
    dtype, scaler = _precision(cfg)
    it, best_val = 0, float("inf")

    if last_path.exists():
        # Load onto the CPU; load_state_dict then copies each tensor where it belongs.
        checkpoint = load_checkpoint(last_path, "cpu")
        if checkpoint["model_cfg"] != dataclasses.asdict(model_cfg):
            raise ValueError(
                f"{last_path} has model_cfg {checkpoint['model_cfg']}, "
                f"not {dataclasses.asdict(model_cfg)}"
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler and checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])
        it, best_val = checkpoint["iteration"], checkpoint["best_val"]
        _restore_rng(checkpoint, generator)  # last, as building the model used random numbers
        print(f"resuming from iteration {it}", flush=True)

    end = cfg.max_iters if stop_after is None else min(stop_after, cfg.max_iters)
    if it >= end:
        print(f"already finished: at iteration {it}, asked to run to {end}", flush=True)
    start_it, start_time = it, time.monotonic()
    model.train()
    while it < end:
        lr = lr_at(it, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # --- gradients, added up over grad_accum batches ---
        optimizer.zero_grad(set_to_none=True)
        for _ in range(cfg.grad_accum):
            x, y = get_batch(
                train_data, model_cfg.block_size, cfg.batch_size, cfg.device, generator
            )
            with _autocast(dtype):
                loss = model(x, y)[1]
            if not torch.isfinite(loss):  # stop before the weights are touched
                raise TrainingDiverged(f"iteration {it}: training loss is {loss.item()}")
            loss = loss / cfg.grad_accum  # so the sum of the gradients is their average
            (scaler.scale(loss) if scaler else loss).backward()

        # --- one optimizer step ---
        if scaler:
            scaler.unscale_(optimizer)  # clipping needs the true gradient sizes
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        if scaler:
            scaler.step(optimizer)  # skips the step if a gradient overflowed (normal in fp16)
            scaler.update()  # and then lowers the scale
        else:
            optimizer.step()
        it += 1

        # --- measure and save ---
        if it % cfg.eval_interval == 0 or it == end:
            # A separate generator, seeded by the step: measuring never changes
            # which training batches come next.
            eval_generator = torch.Generator().manual_seed(cfg.seed + it)
            train_loss = _estimate_loss(model, train_data, cfg, eval_generator, dtype)
            val_loss = _estimate_loss(model, val_data, cfg, eval_generator, dtype)
            # The last step could have broken the model with no training loss after
            # it to show that. Check before saving over a good checkpoint.
            if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
                raise TrainingDiverged(
                    f"iteration {it}: train loss is {train_loss}, val loss is {val_loss}"
                )
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise TrainingDiverged(
                    f"iteration {it}: weights are not finite (val loss {val_loss})"
                )
            improved = val_loss < best_val
            best_val = min(best_val, val_loss)
            if improved:
                save_best(best_path, model, it, model_cfg, best_val)
            state = (model, optimizer, it, model_cfg, cfg, best_val)
            save_checkpoint(last_path, *state, scaler=scaler, generator=generator)
            _append_log(out_dir / "log.csv", [it, train_loss, val_loss, lr])
            minutes = (time.monotonic() - start_time) / 60
            minutes_left = minutes / (it - start_it) * (cfg.max_iters - it)
            print(
                f"iter {it}/{cfg.max_iters} | train loss {train_loss:.3f} | "
                f"val loss {val_loss:.3f} | {minutes:.1f} min so far, "
                f"about {minutes_left:.0f} min left",
                flush=True,
            )
    return best_path
