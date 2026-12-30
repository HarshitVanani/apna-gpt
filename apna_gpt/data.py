"""Turn the TinyStories text into token files, and cut training batches from them.

Training needs the text as token ids. Tokenizing is slow and the answer never
changes, so it is done once and saved as a `.bin` file: the raw ids, 2 bytes
each, one after another with no header. Training then memory-maps that file and
picks random windows out of it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from itertools import batched
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from apna_gpt.tokenizer import BPETokenizer

END_OF_TEXT = "<|endoftext|>"  # on its own line it separates the stories

CHUNKSIZE = 64  # stories sent to a worker at a time; one at a time wastes time on messages
ROUND_CHUNKS = 4  # chunks per worker read ahead; this is what limits memory use


def _read_stories(path: Path) -> Iterator[str]:
    """Yield the stories of a TinyStoriesV2 file one at a time.

    The file is read line by line because the real one is about 2 GB.
    """
    lines: list[str] = []
    # "utf-8-sig" drops the invisible mark some Windows editors put at the start.
    # Text mode also turns Windows' \r\n line endings into \n.
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            if line.rstrip("\n") == END_OF_TEXT:
                story = "".join(lines).strip()
                if story:
                    yield story
                lines = []
            else:
                lines.append(line)
    story = "".join(lines).strip()  # the last story may have no separator after it
    if story:
        yield story


# Each worker process keeps its own copy of the tokenizer here. It is sent once,
# when the process starts, instead of along with every story. These functions are
# at module level because Windows can only send such functions to a new process.
_worker_tokenizer: BPETokenizer | None = None


def _start_worker(tokenizer: BPETokenizer) -> None:
    global _worker_tokenizer
    _worker_tokenizer = tokenizer


def _encode_in_worker(story: str) -> list[int]:
    return _worker_tokenizer.encode(story)


def _encode_stories(
    stories: Iterator[str], tokenizer: BPETokenizer, workers: int
) -> Iterator[list[int]]:
    """Yield the token ids of each story, in the order of the stories."""
    if workers == 1:
        yield from map(tokenizer.encode, stories)
        return
    with Pool(workers, initializer=_start_worker, initargs=(tokenizer,)) as pool:
        # imap does not wait for us: given the whole file, finished stories could
        # pile up in memory. So it gets one limited round of stories at a time.
        for round_ in batched(stories, workers * CHUNKSIZE * ROUND_CHUNKS):
            # imap (not imap_unordered) returns results in input order, so the
            # file is the same whatever the number of workers.
            yield from pool.imap(_encode_in_worker, round_, chunksize=CHUNKSIZE)


def prepare_tinystories(
    input_txt: Path, tokenizer: BPETokenizer, out_path: Path, workers: int = 1
) -> int:
    """Tokenize `input_txt` into `out_path` and return the number of tokens.

    Each story is followed by the <|endoftext|> id, so the model can learn where
    a story ends. With workers > 1, call this from under
    `if __name__ == "__main__":`, which Windows requires for multiprocessing.
    """
    # uint16 holds 0..65535. A bigger id would not fit, so fail before writing.
    if tokenizer.vocab_size > 65536:
        raise ValueError(
            f"vocab_size is {tokenizer.vocab_size}, but uint16 files hold at most 65536 ids"
        )
    if END_OF_TEXT not in tokenizer.special_ids:
        raise ValueError(f"the tokenizer has no {END_OF_TEXT} special token")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, not {workers}")
    end_id = tokenizer.special_ids[END_OF_TEXT]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Write under another name and rename at the end. A run that is interrupted
    # then never leaves a half-written file that looks finished.
    temp_path = out_path.with_name(out_path.name + ".tmp")
    total = 0
    try:
        with open(temp_path, "wb") as out:
            for ids in _encode_stories(_read_stories(Path(input_txt)), tokenizer, workers):
                ids.append(end_id)
                out.write(np.array(ids, dtype=np.uint16).tobytes())
                total += len(ids)
        if total == 0:
            raise ValueError(f"no stories found in {input_txt}")
        os.replace(temp_path, out_path)  # atomic: the old file or the new one, never half
    finally:
        temp_path.unlink(missing_ok=True)  # already gone if the rename happened
    return total


def load_tokens(path: Path) -> np.memmap:
    """Open a token file without reading it into memory.

    A memory map looks like an array, but the operating system fetches only the
    parts that are actually used.
    """
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(
    data: np.ndarray,
    block_size: int,
    batch_size: int,
    device: str,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut `batch_size` random windows out of `data`.

    Returns (inputs, targets), both (batch_size, block_size). The target at each
    position is the token that comes next, which is what the model must predict.
    """
    if len(data) <= block_size:
        raise ValueError(
            f"data has {len(data)} tokens; it needs more than block_size ({block_size})"
        )
    # randint excludes the upper limit, so the last start is len - block_size - 1:
    # its window of block_size + 1 tokens ends exactly on the last token.
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    # One window of block_size + 1 gives both inputs and targets. PyTorch needs
    # int64 to look up embeddings, so convert from uint16 here.
    windows = np.stack([data[i : i + block_size + 1].astype(np.int64) for i in starts.tolist()])
    tokens = torch.from_numpy(windows)
    x, y = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
    if device.startswith("cuda"):
        # Pinned (page-locked) memory lets the copy to the GPU run in the background.
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y
