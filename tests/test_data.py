"""Tests for turning TinyStories text into token files and training batches."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from apna_gpt.data import get_batch, load_tokens, prepare_tinystories
from apna_gpt.tokenizer import BPETokenizer

EOT = "<|endoftext|>"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tiny_stories.txt"
# read_text turns \r\n into \n, so this also works on a Windows checkout.
SOURCE_STORIES = [
    s.strip() for s in FIXTURE.read_text(encoding="utf-8").split(f"\n{EOT}\n") if s.strip()
]


@pytest.fixture(scope="module")
def small_tok() -> BPETokenizer:
    return BPETokenizer.train(FIXTURE.read_text(encoding="utf-8"), 300, [EOT])


@pytest.fixture
def gpt2_sized_fake_tok():
    return SimpleNamespace(vocab_size=70000)


def prepared(tmp_path, tok, text: str, workers: int = 1) -> list[str]:
    """Prepare `text` (written byte for byte) and return the decoded stories."""
    source = tmp_path / "in.txt"
    source.write_bytes(text.encode("utf-8"))
    prepare_tinystories(source, tok, tmp_path / "out.bin", workers=workers)
    # Split on the special token's id, not on decoded text: a story may contain
    # the same characters as plain text.
    stories, ids = [], []
    for i in load_tokens(tmp_path / "out.bin").tolist():
        if i == tok.special_ids[EOT]:
            stories.append(tok.decode(ids))
            ids = []
        else:
            ids.append(i)
    assert ids == []  # every story, the last one too, ends with the separator token
    return stories


def test_fixture_has_20_stories():
    assert len(SOURCE_STORIES) == 20


def test_prepare_writes_stories_with_separators(tmp_path, small_tok):
    n = prepare_tinystories(FIXTURE, small_tok, tmp_path / "t.bin")
    arr = load_tokens(tmp_path / "t.bin")
    eot = small_tok.special_ids[EOT]
    assert len(arr) == n and arr.dtype == np.uint16
    assert (arr == eot).sum() == 20 and arr[-1] == eot


def test_decoded_stories_match_source(tmp_path, small_tok):
    prepare_tinystories(FIXTURE, small_tok, tmp_path / "t.bin")
    text = small_tok.decode([int(i) for i in load_tokens(tmp_path / "t.bin")])
    assert [s.strip() for s in text.split(EOT) if s.strip()] == SOURCE_STORIES


def test_workers_give_same_file(tmp_path, small_tok):
    prepare_tinystories(FIXTURE, small_tok, tmp_path / "a.bin", workers=1)
    prepare_tinystories(FIXTURE, small_tok, tmp_path / "b.bin", workers=2)
    assert (tmp_path / "a.bin").read_bytes() == (tmp_path / "b.bin").read_bytes()


@pytest.mark.parametrize("workers", [1, 2])
def test_many_stories_stay_in_order(tmp_path, small_tok, workers):
    # More stories than one round of work, so several rounds have to join up in order.
    stories = [f"story number {i}." for i in range(3000)]
    text = "".join(f"{s}\n{EOT}\n" for s in stories)
    assert prepared(tmp_path, small_tok, text, workers) == stories


@pytest.mark.parametrize(
    "text",
    [
        f"One.\nTwo.\n{EOT}\nThree.\n{EOT}\n",
        f"One.\r\nTwo.\r\n{EOT}\r\nThree.\r\n{EOT}\r\n",  # Windows line endings
        f"One.\nTwo.\n{EOT}\nThree.",  # no final separator or newline
        f"\ufeffOne.\nTwo.\n{EOT}\nThree.\n",  # byte order mark, as Notepad can add
        f"{EOT}\n\n{EOT}\nOne.\nTwo.\n{EOT}\n  \n{EOT}\n{EOT}\nThree.\n{EOT}\n\n",  # empty stories
    ],
    ids=["plain", "crlf", "no-final-separator", "bom", "empty-stories"],
)
def test_story_splitting(tmp_path, small_tok, text):
    assert prepared(tmp_path, small_tok, text) == ["One.\nTwo.", "Three."]


def test_separator_text_inside_a_line_is_plain_text(tmp_path, small_tok):
    story = f"He typed {EOT} on the keyboard."
    assert prepared(tmp_path, small_tok, story + "\n") == [story]
    # Only the separator that we appended is the special token.
    arr = load_tokens(tmp_path / "out.bin")
    assert (arr == small_tok.special_ids[EOT]).sum() == 1


def test_big_vocab_rejected(tmp_path, gpt2_sized_fake_tok):
    with pytest.raises(ValueError, match="65536"):
        prepare_tinystories(FIXTURE, gpt2_sized_fake_tok, tmp_path / "x.bin")
    assert list(tmp_path.iterdir()) == []


def test_largest_uint16_vocab_is_accepted(tmp_path):
    # 65536 tokens have ids 0..65535, which is exactly what uint16 can hold.
    tok = SimpleNamespace(vocab_size=65536, special_ids={EOT: 65535}, encode=lambda s: [65534])
    n = prepare_tinystories(FIXTURE, tok, tmp_path / "t.bin")
    assert n == 40 and load_tokens(tmp_path / "t.bin")[:2].tolist() == [65534, 65535]
    tok.vocab_size = 65537
    with pytest.raises(ValueError):
        prepare_tinystories(FIXTURE, tok, tmp_path / "u.bin")


def test_tokenizer_without_separator_token_rejected(tmp_path):
    tok = BPETokenizer.train("abc " * 10, 257, [])
    with pytest.raises(ValueError, match="endoftext"):
        prepare_tinystories(FIXTURE, tok, tmp_path / "t.bin")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("workers", [1, 2])
def test_failure_keeps_old_output_and_removes_temp_file(tmp_path, small_tok, workers):
    source = tmp_path / "bad.txt"
    # Enough good stories that some output is written before the bad bytes are reached.
    source.write_bytes(f"fine.\n{EOT}\n".encode() * 5000 + b"\xff\xfe broken\n")
    out = tmp_path / "t.bin"
    out.write_bytes(b"old data")
    with pytest.raises(UnicodeDecodeError):
        prepare_tinystories(source, small_tok, out, workers=workers)
    assert out.read_bytes() == b"old data"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.txt", "t.bin"]


def test_input_with_no_stories_rejected(tmp_path, small_tok):
    source = tmp_path / "empty.txt"
    source.write_text(f"\n{EOT}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no stories"):
        prepare_tinystories(source, small_tok, tmp_path / "t.bin")
    assert [p.name for p in tmp_path.iterdir()] == ["empty.txt"]


def test_output_folder_is_created(tmp_path, small_tok):
    out = tmp_path / "data" / "train.bin"
    prepare_tinystories(str(FIXTURE), small_tok, str(out))  # plain strings work too
    assert out.is_file()


def test_batch_targets_are_shifted_inputs():
    data = np.arange(1000, dtype=np.uint16)
    g = torch.Generator().manual_seed(0)
    x, y = get_batch(data, 16, 4, "cpu", g)
    assert x.shape == y.shape == (4, 16) and torch.equal(x[:, 1:], y[:, :-1])
    assert x.dtype == y.dtype == torch.int64
    # On 0, 1, 2, ... every target is its input plus one.
    assert torch.equal(y, x + 1)


def test_batches_cover_every_start_and_stay_inside_the_data():
    data = np.arange(65530, 65536, dtype=np.uint16)  # large values must not turn negative
    g = torch.Generator().manual_seed(0)
    x, y = get_batch(data, 3, 200, "cpu", g)
    assert sorted(set(x[:, 0].tolist())) == [65530, 65531, 65532]
    assert y.max() == 65535


def test_batches_follow_the_generator():
    data = np.arange(1000, dtype=np.uint16)

    def draw(seed):
        return get_batch(data, 16, 4, "cpu", torch.Generator().manual_seed(seed))[0]

    assert torch.equal(draw(1), draw(1))
    assert not torch.equal(draw(1), draw(2))


def test_batch_from_memmap(tmp_path, small_tok):
    prepare_tinystories(FIXTURE, small_tok, tmp_path / "t.bin")
    data = load_tokens(tmp_path / "t.bin")
    x, y = get_batch(data, len(data) - 1, 2, "cpu", torch.Generator().manual_seed(0))
    assert x[0].tolist() == data[:-1].tolist() and y[1].tolist() == data[1:].tolist()


@pytest.mark.parametrize("length", [0, 15, 16])
def test_too_little_data_for_a_batch(length):
    data = np.zeros(length, dtype=np.uint16)
    with pytest.raises(ValueError, match="block_size"):
        get_batch(data, 16, 4, "cpu", torch.Generator())
