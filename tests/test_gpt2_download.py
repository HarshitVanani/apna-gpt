"""Downloading GPT-2's weights (offline: the network is replaced by a fake)."""

import hashlib
import io

import pytest

from apna_gpt import _download, load_gpt2
from apna_gpt.load_gpt2 import fetch_gpt2_weights

FAKE = b"not really weights" * 100_000  # bigger than one download chunk (1 MiB)


class BrokenStream(io.BytesIO):
    """A download whose connection drops after the first chunk."""

    def read(self, size=-1):
        if self.tell():
            raise ConnectionResetError("connection lost")
        return super().read(size)


@pytest.fixture
def fake_weights(monkeypatch):
    """Serve a fake model.safetensors and pin its hash. Returns the requested URLs."""
    requested = []

    def urlopen(url, timeout):
        requested.append(url)
        return io.BytesIO(FAKE)

    monkeypatch.setattr(load_gpt2, "GPT2_WEIGHTS_SHA256", hashlib.sha256(FAKE).hexdigest())
    monkeypatch.setattr(_download.urllib.request, "urlopen", urlopen)
    return requested


def test_downloads_from_the_pinned_revision_once(fake_weights, tmp_path):
    path = fetch_gpt2_weights(tmp_path / "new")
    assert path == tmp_path / "new" / "model.safetensors"
    assert path.read_bytes() == FAKE
    assert fake_weights == [
        "https://huggingface.co/openai-community/gpt2/resolve/"
        "607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors"
    ]
    fetch_gpt2_weights(tmp_path / "new")
    assert len(fake_weights) == 1  # a good cached file is not downloaded again


def test_replaces_a_damaged_cached_file(fake_weights, tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"damaged")
    assert fetch_gpt2_weights(tmp_path).read_bytes() == FAKE


def test_wrong_hash_is_rejected_and_leaves_nothing(fake_weights, monkeypatch, tmp_path):
    monkeypatch.setattr(load_gpt2, "GPT2_WEIGHTS_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_gpt2_weights(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_interrupted_download_leaves_nothing(fake_weights, monkeypatch, tmp_path):
    monkeypatch.setattr(
        _download.urllib.request, "urlopen", lambda url, timeout: BrokenStream(FAKE)
    )
    with pytest.raises(ConnectionResetError):
        fetch_gpt2_weights(tmp_path)
    assert list(tmp_path.iterdir()) == []
