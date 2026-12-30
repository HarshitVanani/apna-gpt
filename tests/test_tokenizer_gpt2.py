"""GPT-2's tokenizer files loaded into our BPETokenizer.

tiktoken is the reference implementation: our ids must be exactly the same.
The tests marked `slow` download the real files; the others run offline.
"""

import hashlib
import io
import random

import pytest
import tiktoken

from apna_gpt import _download, tokenizer
from apna_gpt.tokenizer import BPETokenizer, StreamDecoder, fetch_gpt2_tokenizer_files

TEXTS = ["Hello, world!", "  leading spaces", "I'm here—don't panic.", "नमस्ते 🙂",
         "<|endoftext|> as text", "numbers 1234567", "x" * 500, ""]
EOT = "<|endoftext|>"


@pytest.fixture(scope="module")
def gpt2(gpt2_cache_dir):
    files = fetch_gpt2_tokenizer_files(gpt2_cache_dir)
    return BPETokenizer.from_gpt2(*files), tiktoken.get_encoding("gpt2")


@pytest.mark.slow
def test_matches_tiktoken_gpt2(gpt2_cache_dir):
    enc, bpe = fetch_gpt2_tokenizer_files(gpt2_cache_dir)
    ours = BPETokenizer.from_gpt2(enc, bpe)
    ref = tiktoken.get_encoding("gpt2")
    for s in TEXTS:
        assert ours.encode(s) == ref.encode(s, disallowed_special=())
        assert ours.decode(ours.encode(s)) == s
    assert ours.vocab_size == 50257 and ours.special_ids["<|endoftext|>"] == 50256


@pytest.mark.slow
def test_every_id_stands_for_the_same_bytes(gpt2):
    ours, ref = gpt2
    assert sorted(ours.vocab) == list(range(50257))
    assert all(ours.vocab[i] == ref.decode_single_token_bytes(i) for i in range(50257))
    assert len(ours.merges) == 50000  # 50257 = 256 bytes + 50000 merges + 1 special


@pytest.mark.slow
def test_matches_tiktoken_on_random_text(gpt2):
    ours, ref = gpt2
    rng = random.Random(0)
    # Pieces that stress the split pattern: contractions, odd whitespace, several scripts.
    pieces = [*"aeinst' .,!?-_0123456789\n\t\r", "  ", "'s", "'ll", "the", "ing", "\xa0",
              "\u3000", "\u2028", "\x1c", "\x85", "é", "e\u0301", "ß", "中", "ん", "ક", "न",
              "्", "🙂", "\u200d", EOT]
    for _ in range(3000):
        s = "".join(rng.choices(pieces, k=rng.randint(1, 30)))
        assert ours.encode(s) == ref.encode(s, disallowed_special=()), repr(s)


@pytest.mark.slow
def test_special_token_streaming_and_save_load(gpt2, tmp_path):
    ours, ref = gpt2
    text = f"Hi{EOT}નમસ્તે 🙂"
    ids = ours.encode(text, allowed_special="all")
    assert ids == ref.encode(text, allowed_special="all")
    stream = StreamDecoder(ours)
    assert "".join([stream.push(i) for i in ids] + [stream.flush()]) == text

    ours.save(tmp_path / "t.json")
    again = BPETokenizer.load(tmp_path / "t.json")
    assert again.encode(text, allowed_special="all") == ids
    assert again.vocab == ours.vocab and list(again.merges) == list(ours.merges)


# --- Downloading (offline: the network is replaced by a fake) ---


@pytest.fixture
def fake_hub(monkeypatch):
    """Serve two tiny fake files and pin their hashes. Returns the requested URLs."""
    served = {"vocab.json": b'{"a": 0}', "merges.txt": b"#version: 0.2\n"}
    pinned = {
        local: (remote, hashlib.sha256(served[remote]).hexdigest())
        for local, (remote, _) in tokenizer.GPT2_FILES.items()
    }
    requested = []

    def urlopen(url, timeout):
        requested.append(url)
        return io.BytesIO(served[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(tokenizer, "GPT2_FILES", pinned)
    monkeypatch.setattr(_download.urllib.request, "urlopen", urlopen)
    return requested


def test_fetch_downloads_from_the_gpt2_repo_once(fake_hub, tmp_path):
    cache = tmp_path / "new" / "dir"
    enc, bpe = fetch_gpt2_tokenizer_files(cache)
    assert (enc, bpe) == (cache / "encoder.json", cache / "vocab.bpe")
    assert enc.read_bytes() == b'{"a": 0}' and bpe.read_bytes() == b"#version: 0.2\n"
    # A commit id, not "main", so the files behind these URLs can never change.
    base = (
        "https://huggingface.co/openai-community/gpt2/resolve/"
        "607a30d783dfa663caf39e06633721c8d4cfcd7e/"
    )
    assert fake_hub == [base + "vocab.json", base + "merges.txt"]

    fetch_gpt2_tokenizer_files(cache)
    assert len(fake_hub) == 2  # good cached files are not downloaded again


def test_fetch_replaces_a_damaged_cached_file(fake_hub, tmp_path):
    (tmp_path / "encoder.json").write_bytes(b"half a downl")
    enc, _ = fetch_gpt2_tokenizer_files(tmp_path)
    assert enc.read_bytes() == b'{"a": 0}'


def test_fetch_rejects_a_wrong_hash_and_leaves_nothing(fake_hub, monkeypatch, tmp_path):
    wrong = {local: (remote, "0" * 64) for local, (remote, _) in tokenizer.GPT2_FILES.items()}
    monkeypatch.setattr(tokenizer, "GPT2_FILES", wrong)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_gpt2_tokenizer_files(tmp_path)
    assert list(tmp_path.iterdir()) == []
