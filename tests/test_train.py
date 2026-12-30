"""Tests for the training loop: schedule, resume, crash safety and divergence."""

import csv
import dataclasses
import math
import os
import pickle

import numpy as np
import pytest
import torch
from conftest import TINY

import apna_gpt.train as train_module
from apna_gpt.generate import generate
from apna_gpt.model import GPT
from apna_gpt.train import (
    TrainConfig,
    TrainingDiverged,
    load_checkpoint,
    lr_at,
    save_checkpoint,
    train,
)

CFG = TrainConfig(
    batch_size=4,
    grad_accum=1,
    max_iters=100,
    lr=1e-3,
    min_lr=1e-4,
    warmup_iters=10,
    eval_interval=50,
    eval_iters=2,
    device="cpu",
    mixed_precision=False,
)


@pytest.fixture
def tiny_bins(tmp_path):
    """The same short repeating sequence as both training and validation data."""
    tokens = np.tile(np.arange(10, dtype=np.uint16), 40)
    paths = tmp_path / "train.bin", tmp_path / "val.bin"
    for path in paths:
        tokens.tofile(path)
    return paths


def assert_same_weights(dir_a, dir_b):
    a = load_checkpoint(dir_a / "last.pt", "cpu")
    b = load_checkpoint(dir_b / "last.pt", "cpu")
    assert a["iteration"] == b["iteration"]
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])


def log_rows(out_dir):
    with open(out_dir / "log.csv", newline="") as file:
        return list(csv.reader(file))


def test_lr_schedule():
    assert lr_at(0, CFG) == pytest.approx(1e-4)  # warmup starts at lr/warmup
    assert lr_at(9, CFG) == pytest.approx(1e-3)  # peak at end of warmup
    assert lr_at(100, CFG) == pytest.approx(1e-4) and lr_at(500, CFG) == pytest.approx(1e-4)
    assert all(lr_at(i, CFG) >= lr_at(i + 1, CFG) for i in range(10, 100))


def test_overfits_tiny_data(tmp_path, tiny_bins):
    best = train(TINY, dataclasses.replace(CFG, max_iters=300), *tiny_bins, tmp_path)
    assert load_checkpoint(best, "cpu")["best_val"] < 0.5  # train==val tiny repeating data


def test_resume_gives_identical_weights(tmp_path, tiny_bins):
    a = train(TINY, dataclasses.replace(CFG, max_iters=20), *tiny_bins, tmp_path / "a")
    train(TINY, dataclasses.replace(CFG, max_iters=20), *tiny_bins, tmp_path / "b", stop_after=10)
    b = train(TINY, dataclasses.replace(CFG, max_iters=20), *tiny_bins, tmp_path / "b", resume=True)
    sa = load_checkpoint(tmp_path / "a" / "last.pt", "cpu")["model"]
    sb = load_checkpoint(tmp_path / "b" / "last.pt", "cpu")["model"]
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert a.name == b.name == "best.pt"


@pytest.mark.parametrize("use_scaler", [False, True])
def test_resume_is_exact_with_dropout_accumulation_and_scaler(
    tmp_path, tiny_bins, monkeypatch, use_scaler
):
    if use_scaler:  # run the fp16 loss-scaling steps on CPU, without fp16 itself
        monkeypatch.setattr(
            train_module, "_precision", lambda cfg: (None, torch.amp.GradScaler("cpu"))
        )
    model_cfg = dataclasses.replace(TINY, dropout=0.2)  # dropout uses the global torch RNG
    cfg = dataclasses.replace(CFG, max_iters=12, grad_accum=2, eval_interval=4)
    train(model_cfg, cfg, *tiny_bins, tmp_path / "a")
    train(model_cfg, cfg, *tiny_bins, tmp_path / "b", stop_after=7)
    torch.manual_seed(999)  # a new Colab session starts with other random states
    train(model_cfg, cfg, *tiny_bins, tmp_path / "b")
    assert_same_weights(tmp_path / "a", tmp_path / "b")
    assert bool(load_checkpoint(tmp_path / "b" / "last.pt", "cpu")["scaler"]) == use_scaler


def test_stop_after_and_log(tmp_path, tiny_bins):
    cfg = dataclasses.replace(CFG, max_iters=20, eval_interval=4)
    train(TINY, cfg, *tiny_bins, tmp_path, stop_after=6)
    assert load_checkpoint(tmp_path / "last.pt", "cpu")["iteration"] == 6
    train(TINY, cfg, *tiny_bins, tmp_path)
    rows = log_rows(tmp_path)
    assert rows[0] == ["iter", "train_loss", "val_loss", "lr"]  # written only once
    assert [int(row[0]) for row in rows[1:]] == [4, 6, 8, 12, 16, 20]
    assert float(rows[2][3]) == pytest.approx(lr_at(5, cfg))  # schedule ignores stop_after
    assert all(math.isfinite(float(x)) for row in rows[1:] for x in row[1:])


def test_finished_run_is_left_alone(tmp_path, tiny_bins):
    cfg = dataclasses.replace(CFG, max_iters=5)
    train(TINY, cfg, *tiny_bins, tmp_path)
    before = (tmp_path / "last.pt").read_bytes()
    assert train(TINY, cfg, *tiny_bins, tmp_path) == tmp_path / "best.pt"
    assert (tmp_path / "last.pt").read_bytes() == before


def test_checkpoint_contents(tmp_path, tiny_bins):
    cfg = dataclasses.replace(CFG, max_iters=3)
    train(TINY, cfg, *tiny_bins, tmp_path)
    ckpt = load_checkpoint(tmp_path / "last.pt", "cpu")
    assert ckpt["model_cfg"] == dataclasses.asdict(TINY)
    assert ckpt["train_cfg"] == dataclasses.asdict(cfg)
    assert ckpt.keys() == {
        "model",
        "optimizer",
        "scaler",
        "iteration",
        "model_cfg",
        "train_cfg",
        "best_val",
        "torch_rng",
        "cuda_rng",
        "data_rng",
    }


def test_best_checkpoint_has_only_what_generation_needs(tmp_path, tiny_bins):
    best = train(TINY, dataclasses.replace(CFG, max_iters=3), *tiny_bins, tmp_path)
    ckpt = load_checkpoint(best, "cpu")
    # No optimizer, scaler or random states: those triple the file and fill Drive.
    assert ckpt.keys() == {"model", "model_cfg", "iter", "best_val"}
    assert ckpt["iter"] == 3 and math.isfinite(ckpt["best_val"])
    assert best.stat().st_size < (tmp_path / "last.pt").stat().st_size / 2
    model = GPT(type(TINY)(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    assert len(list(generate(model, [1, 2], 4, temperature=0))) == 4


class _RunsCode:
    def __reduce__(self):
        return os.getcwd, ()  # harmless, but stands for any function a file could call


def test_loading_a_checkpoint_cannot_run_code(tmp_path):
    torch.save({"model": _RunsCode()}, tmp_path / "evil.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(tmp_path / "evil.pt", "cpu")


def test_weight_decay_only_on_linear_weights():
    model = GPT(TINY)
    decayed, plain = train_module._make_optimizer(model, CFG).param_groups
    names = {id(p): name for name, p in model.named_parameters()}
    assert decayed["weight_decay"] == 0.1 and plain["weight_decay"] == 0.0
    assert all(p.dim() == 2 for p in decayed["params"])
    assert not any("wte" in names[id(p)] or "wpe" in names[id(p)] for p in decayed["params"])
    assert len(decayed["params"]) + len(plain["params"]) == len(names)
    assert decayed["betas"] == (0.9, 0.95)


def test_interrupted_save_keeps_old_checkpoint(tmp_path, monkeypatch, tiny_bins):
    train(TINY, dataclasses.replace(CFG, max_iters=10), *tiny_bins, tmp_path)
    before = (tmp_path / "last.pt").read_bytes()
    monkeypatch.setattr(torch, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        train(TINY, dataclasses.replace(CFG, max_iters=20), *tiny_bins, tmp_path)
    assert (tmp_path / "last.pt").read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_half_written_save_is_cleaned_up(tmp_path, monkeypatch):
    model = GPT(TINY)
    optimizer = train_module._make_optimizer(model, CFG)
    path = tmp_path / "last.pt"
    path.write_bytes(b"old good checkpoint")

    def die_midway(obj, file, *args, **kwargs):
        file.write(b"half")
        raise KeyboardInterrupt  # not an Exception subclass, like a stopped Colab cell

    monkeypatch.setattr(torch, "save", die_midway)
    with pytest.raises(KeyboardInterrupt):
        save_checkpoint(path, model, optimizer, 1, TINY, CFG, 1.0)
    assert path.read_bytes() == b"old good checkpoint"
    assert not list(tmp_path.glob("*.tmp"))


def test_nan_loss_stops_and_keeps_last_good(tmp_path, tiny_bins):
    with pytest.raises(TrainingDiverged):
        train(TINY, dataclasses.replace(CFG, lr=1e9, max_iters=50), *tiny_bins, tmp_path)
    if (tmp_path / "last.pt").exists():
        sd = load_checkpoint(tmp_path / "last.pt", "cpu")["model"]
        assert all(torch.isfinite(v).all() for v in sd.values())


def test_divergence_after_a_save_keeps_that_checkpoint(tmp_path, tiny_bins):
    train(TINY, dataclasses.replace(CFG, max_iters=10), *tiny_bins, tmp_path)
    before = (tmp_path / "last.pt").read_bytes()
    with pytest.raises(TrainingDiverged, match=r"iteration \d+.*(nan|inf)"):
        train(TINY, dataclasses.replace(CFG, lr=1e9, max_iters=50), *tiny_bins, tmp_path)
    assert (tmp_path / "last.pt").read_bytes() == before


@pytest.mark.parametrize("poison", ["eval_loss", "weights"])
def test_broken_model_is_never_saved(tmp_path, tiny_bins, monkeypatch, poison):
    """The last update can break the model with no later training loss to show it."""
    if poison == "eval_loss":
        monkeypatch.setattr(train_module, "_estimate_loss", lambda *a, **k: float("nan"))
    else:  # an unused token's embedding: the loss stays finite, the weights do not
        real_step = torch.optim.AdamW.step

        def bad_step(self, *args, **kwargs):
            real_step(self, *args, **kwargs)
            with torch.no_grad():
                self.param_groups[1]["params"][0][-1] = float("nan")

        monkeypatch.setattr(torch.optim.AdamW, "step", bad_step)
    with pytest.raises(TrainingDiverged):
        train(TINY, dataclasses.replace(CFG, max_iters=1), *tiny_bins, tmp_path)
    assert not list(tmp_path.glob("*.pt"))


def test_refuses_to_overwrite_or_mix_runs(tmp_path, tiny_bins):
    cfg = dataclasses.replace(CFG, max_iters=2)
    train(TINY, cfg, *tiny_bins, tmp_path)
    before = (tmp_path / "last.pt").read_bytes()
    with pytest.raises(FileExistsError):
        train(TINY, cfg, *tiny_bins, tmp_path, resume=False)
    with pytest.raises(ValueError, match="model_cfg"):
        train(dataclasses.replace(TINY, n_layer=1), cfg, *tiny_bins, tmp_path)
    assert (tmp_path / "last.pt").read_bytes() == before


@pytest.mark.parametrize(
    "capability, expected",
    [((7, 5), (torch.float16, True)), ((8, 0), (torch.bfloat16, False))],  # T4, then A100
)
def test_amp_settings_follow_gpu_capability(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    # A T4 reports emulated bf16 as "supported", which must not be what decides.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert train_module._amp_settings("cuda", True) == expected


def test_no_amp_on_cpu_or_when_switched_off():
    assert train_module._amp_settings("cpu", True) == (None, False)
    assert train_module._amp_settings("cuda", False) == (None, False)


@pytest.mark.parametrize("capability, scaled", [((7, 5), True), ((8, 0), False)])
def test_precision_builds_a_scaler_only_for_fp16(monkeypatch, capability, scaled):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.amp, "GradScaler", lambda device: f"scaler for {device}")
    gpu = dataclasses.replace(CFG, device="cuda", mixed_precision=True)
    assert train_module._precision(gpu)[1] == ("scaler for cuda" if scaled else None)
