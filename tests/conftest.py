"""Settings and fixtures shared by the tests."""

import os
from pathlib import Path

import pytest

from apna_gpt.model import GPTConfig

# A model small enough to build and run in milliseconds on a CPU.
TINY = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32)


@pytest.fixture(scope="session")
def gpt2_cache_dir() -> Path:
    """Where the slow tests keep the real GPT-2 files, so each downloads only once.

    Set APNA_GPT_CACHE to choose the folder; CI caches the default one.
    """
    chosen = os.environ.get("APNA_GPT_CACHE")
    return Path(chosen) if chosen else Path.home() / ".cache" / "apna-gpt"
