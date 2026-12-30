"""Run the command-line scripts as a user would, and check the Colab notebook file."""

import csv
import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from apna_gpt.model import MINI_CONFIG

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
FIXTURE = ROOT / "tests" / "fixtures" / "tiny_stories.txt"
NOTEBOOK = ROOT / "notebooks" / "01_train_mini.ipynb"
NAMES = ["train_tokenizer.py", "prepare_data.py", "train.py"]


def run(name, *args):
    command = [sys.executable, str(SCRIPTS / name), *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True, timeout=300)


def ok(name, *args):
    result = run(name, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def log_iters(out_dir):
    with open(out_dir / "log.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
    assert rows[0] == ["iter", "train_loss", "val_loss", "lr"]
    return [int(row[0]) for row in rows[1:]]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """A tokenizer and both token files, made by the first two scripts."""
    folder = tmp_path_factory.mktemp("prepared")
    tokenizer = folder / "tokenizer.json"
    ok("train_tokenizer.py", "--input", FIXTURE, "--vocab-size", 300, "--out", tokenizer)
    for split in ("train", "val"):
        out = folder / f"{split}.bin"
        ok("prepare_data.py", "--input", FIXTURE, "--tokenizer", tokenizer, "--out", out)
    return folder


def train_args(prepared, out_dir):
    return [
        "--preset", "tiny", "--tokenizer", prepared / "tokenizer.json",
        "--data-dir", prepared, "--out-dir", out_dir, "--device", "cpu",
    ]  # fmt: skip


@pytest.mark.parametrize("name", NAMES)
def test_help(name):
    assert "usage:" in ok(name, "--help").stdout


def test_full_pipeline(prepared, tmp_path):
    result = ok("train.py", *train_args(prepared, tmp_path), "--max-iters", 20)
    assert (tmp_path / "best.pt").exists()
    assert log_iters(tmp_path)[-1] == 20
    assert "iter 20/20" in result.stdout  # a long run must show that it is alive


def test_stop_then_resume(prepared, tmp_path):
    args = [*train_args(prepared, tmp_path), "--max-iters", 20]
    ok("train.py", *args, "--stop-after", 10)
    result = ok("train.py", *args)
    assert "resuming from iteration 10" in result.stdout
    assert log_iters(tmp_path) == [10, 20]
    assert "already finished" in ok("train.py", *args).stdout


def test_no_resume_refuses_to_overwrite(prepared, tmp_path):
    args = [*train_args(prepared, tmp_path), "--max-iters", 10]
    ok("train.py", *args)
    result = run("train.py", *args, "--no-resume")
    assert result.returncode != 0
    assert "error:" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize(
    "name, args",
    [
        ("train_tokenizer.py", ["--input", "missing.txt", "--out", "t.json"]),
        ("train_tokenizer.py", ["--input", FIXTURE, "--out", "t.json", "--sample-mb", 0]),
        ("train_tokenizer.py", ["--input", FIXTURE, "--out", "t.json", "--vocab-size", 8192]),
        ("prepare_data.py", ["--input", FIXTURE, "--tokenizer", "no.json", "--out", "a.bin"]),
        (
            "train.py",
            ["--tokenizer", "no.json", "--data-dir", ".", "--out-dir", "o", "--device", "cpu"],
        ),
    ],
)
def test_errors_are_clear(name, args, tmp_path):
    command = [sys.executable, str(SCRIPTS / name), *map(str, args)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert result.returncode != 0
    assert "error:" in result.stderr and "Traceback" not in result.stderr


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"cli_{Path(name).stem}", SCRIPTS / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_failed_tokenizer_save_leaves_no_tmp_file(tmp_path, monkeypatch, error):
    cli = load_script("train_tokenizer.py")

    def die_midway(self, path):
        Path(path).write_text("half", encoding="utf-8")
        raise error("disk full")

    monkeypatch.setattr(cli.BPETokenizer, "save", die_midway)
    out = tmp_path / "t.json"
    args = ["--input", str(FIXTURE), "--vocab-size", "265", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", ["train_tokenizer.py", *args])
    with pytest.raises(SystemExit if error is OSError else error):
        cli.main()
    assert not list(tmp_path.iterdir())


def test_sample_cut_inside_a_character(tmp_path):
    # "é" takes two bytes; put one across the 1 MB cut.
    line = b"the cat sat on the mat. "
    text = (line * (1024 * 1024 // len(line) + 1))[: 1024 * 1024 - 1] + "é".encode()
    source = tmp_path / "big.txt"
    source.write_bytes(text)
    out = tmp_path / "t.json"
    ok("train_tokenizer.py", "--input", source, "--sample-mb", 1, "--vocab-size", 265, "--out", out)
    assert out.exists()


def test_notebook_is_clean():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert {"nbformat_minor", "metadata", "cells"} <= notebook.keys()
    cells = notebook["cells"]
    assert cells[0]["cell_type"] == "markdown"
    assert "CDLA-Sharing-1.0" in "".join(cells[0]["source"])
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None
        assert cells[i - 1]["cell_type"] == "markdown"  # every step is explained
        compile("".join(cell["source"]), f"cell {i}", "exec")


def test_mini_preset_is_mini_config_with_fused_attention():
    cli = load_script("train.py")
    assert cli.PRESETS["mini"][0] == dataclasses.replace(MINI_CONFIG, use_sdpa=True)
    assert not MINI_CONFIG.use_sdpa and not cli.PRESETS["tiny"][0].use_sdpa


def notebook_cell(marker):
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    (found,) = [source for source in sources if marker in source]
    return found


@pytest.mark.parametrize("resumed", [True, False])
def test_notebook_gpu_test_notices_a_failed_resume(resumed, tmp_path):
    smoke_dir = tmp_path / "smoke"
    calls = []

    def fake_script(name, *args):
        calls.append(args)
        smoke_dir.mkdir(exist_ok=True)
        # With eval_interval 500 the log looks the same whether or not the
        # second run resumed: one row when each run ends.
        with open(smoke_dir / "log.csv", "a", encoding="utf-8") as file:
            file.write("iter\n30\n" if len(calls) == 1 else "60\n")
        return "resuming from iteration 30\n" if resumed and len(calls) == 2 else ""

    cell = notebook_cell("shutil.rmtree(SMOKE_DIR")
    names = {"script": fake_script, "SMOKE_DIR": smoke_dir, "TOKENIZER": "t", "TOKEN_DIR": "d"}
    if resumed:
        exec(cell, names)
    else:
        with pytest.raises(AssertionError, match="resume"):
            exec(cell, names)


def test_notebook_run_streams_and_returns_output(capsys):
    settings = notebook_cell("def run(*command):")
    functions = settings[settings.index("def run(*command):") :]
    names = {"subprocess": subprocess, "sys": sys, "REPO_DIR": ROOT}
    exec(functions, names)
    output = names["script"]("train.py", "--help")
    assert "usage:" in output
    assert "usage:" in capsys.readouterr().out
    with pytest.raises(RuntimeError):
        names["run"](sys.executable, "-c", "raise SystemExit(1)")


def test_notebook_stops_without_a_gpu(monkeypatch):
    def no_nvidia_smi(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", no_nvidia_smi)
    with pytest.raises(RuntimeError, match="Runtime → Change runtime type → T4 GPU"):
        exec(notebook_cell("nvidia-smi"), {})
