"""Byte-level BPE (byte pair encoding) tokenizer, written from scratch.

A model works on numbers, not text, so a tokenizer turns text into token ids.

1. Text is stored as UTF-8 bytes, so there are only 256 starting symbols and
   any text in any language can be represented.
2. Training repeatedly finds the most frequent pair of neighbouring tokens and
   merges it into a new token. Common words end up as a single token.
3. Encoding new text replays those merges in the order they were learned.

As in GPT-2, text is first cut into word-like chunks and merges never cross a
chunk boundary.

GPT-2's own tokenizer files can be loaded too (`fetch_gpt2_tokenizer_files`
and `BPETokenizer.from_gpt2`).
"""

from __future__ import annotations

import codecs
import hashlib
import json
import urllib.request
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Literal

import regex  # unlike the built-in `re`, it understands \p{L} (letter) and \p{N} (number)

# GPT-2's pre-tokenization pattern. In order: English contractions, words,
# numbers, punctuation and other symbols, then whitespace. The optional leading
# space keeps " the" together as one chunk.
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

Pair = tuple[int, int]

# GPT-2's tokenizer files. The Hugging Face repo calls them vocab.json and merges.txt;
# they are byte for byte OpenAI's encoder.json and vocab.bpe, the names used here.
GPT2_BASE_URL = "https://huggingface.co/openai-community/gpt2/resolve/main/"
# local name -> (name in the repo, SHA-256 of the genuine file)
GPT2_FILES = {
    "encoder.json": (
        "vocab.json",
        "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    ),
    "vocab.bpe": (
        "merges.txt",
        "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    ),
}
GPT2_END_OF_TEXT = "<|endoftext|>"


def fetch_gpt2_tokenizer_files(cache_dir: Path) -> tuple[Path, Path]:
    """Return the paths of GPT-2's encoder.json and vocab.bpe, downloading if needed.

    Every file is checked against its pinned SHA-256, including one that is already
    in `cache_dir`, so a damaged or altered file is never used.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for local_name, (remote_name, sha256) in GPT2_FILES.items():
        path = cache_dir / local_name
        paths.append(path)
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
            continue
        with urllib.request.urlopen(GPT2_BASE_URL + remote_name, timeout=60) as response:
            data = response.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != sha256:
            raise ValueError(f"{remote_name}: SHA-256 is {actual}, expected {sha256}")
        # Write under a temporary name first: an interrupted write must not leave
        # a half file under the real name.
        temporary = path.with_name(path.name + ".part")
        temporary.write_bytes(data)
        temporary.replace(path)
    return paths[0], paths[1]


def _gpt2_char_to_byte() -> dict[str, int]:
    """Invert GPT-2's `bytes_to_unicode` table.

    GPT-2 writes tokens as text, so it gives each of the 256 bytes a printable
    character. Bytes that are already printable stand for themselves. The other
    68 (space, newline, control bytes, ...) get the characters from U+0100 up,
    in order: that is why a space shows up as "Ġ" (U+0120).
    """
    printable = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAC + 1), *range(0xAE, 0xFF + 1)]
    table = {chr(b): b for b in printable}
    others = (b for b in range(256) if b not in printable)
    for n, b in enumerate(others):
        table[chr(256 + n)] = b
    return table


def _merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`, left to right."""
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _learn_merges(chunk_counts: Counter[str], num_merges: int) -> dict[Pair, int]:
    """Learn `num_merges` merges from a {chunk: how often it appears} table.

    Each distinct chunk is processed once and weighted by its count. Pair counts
    are updated only for the chunks a merge changes, instead of being recounted
    over the whole text every time.
    """
    words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
    freqs = list(chunk_counts.values())
    pair_counts: Counter[Pair] = Counter()
    where: defaultdict[Pair, set[int]] = defaultdict(set)  # pair -> words that may hold it

    for w, ids in enumerate(words):
        for pair in pairwise(ids):
            pair_counts[pair] += freqs[w]
            where[pair].add(w)

    merges: dict[Pair, int] = {}
    while len(merges) < num_merges:
        if not pair_counts:
            raise ValueError(
                f"training text is too small: only {len(merges)} of {num_merges} "
                "merges are possible; use more text or a smaller vocab_size"
            )
        # Most frequent pair; on a tie the smallest (a, b), so runs are repeatable.
        best = min(pair_counts, key=lambda p: (-pair_counts[p], p))
        new_id = 256 + len(merges)
        merges[best] = new_id

        for w in where.pop(best):
            old = words[w]
            new = _merge(old, best, new_id)
            if len(new) == len(old):  # stale entry: an earlier merge removed the pair
                continue
            for pair in pairwise(old):
                pair_counts[pair] -= freqs[w]
                if pair_counts[pair] == 0:
                    del pair_counts[pair]
            for pair in pairwise(new):
                pair_counts[pair] += freqs[w]
                where[pair].add(w)
            words[w] = new
    return merges


class BPETokenizer:
    """Turns text into token ids and back.

    Attributes:
        merges: (left id, right id) -> merged id. Insertion order is the rank:
            merges listed earlier are applied first.
        vocab: token id -> the bytes it stands for (special tokens included).
        special_ids: special token text -> id.
    """

    def __init__(
        self,
        merges: dict[Pair, int],
        vocab: dict[int, bytes],
        special_ids: dict[str, int],
    ) -> None:
        self.merges = merges
        self.vocab = vocab
        self.special_ids = special_ids
        self._ranks = {pair: rank for rank, pair in enumerate(merges)}
        # Byte value -> id of the single-byte token. Looked up rather than assumed
        # to be 0-255, because GPT-2's files number these tokens differently.
        specials = set(special_ids.values())
        self._byte_ids = {v[0]: i for i, v in vocab.items() if len(v) == 1 and i not in specials}
        self._cache: dict[str, list[int]] = {}  # chunk -> ids; words repeat a lot

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int, special_tokens: list[str]) -> BPETokenizer:
        """Learn a vocabulary of exactly `vocab_size` tokens from `text`.

        The ids are: 0-255 raw bytes, then the learned merges, then the special
        tokens at the very end.
        """
        if "" in special_tokens or len(set(special_tokens)) != len(special_tokens):
            raise ValueError("special tokens must be non-empty and unique")
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError(
                f"vocab_size must be at least {256 + len(special_tokens)} "
                "(256 bytes plus the special tokens)"
            )

        # Cut the special tokens out so that no merges are wasted on them.
        parts = [text]
        if special_tokens:
            parts = regex.split("|".join(map(regex.escape, special_tokens)), text)
        chunk_counts: Counter[str] = Counter()
        for part in parts:
            chunk_counts.update(regex.findall(GPT2_SPLIT_PATTERN, part))

        merges = _learn_merges(chunk_counts, num_merges)

        vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in merges.items():
            vocab[new_id] = vocab[a] + vocab[b]
        special_ids = {}
        for token in special_tokens:
            special_ids[token] = len(vocab)
            vocab[len(vocab)] = token.encode("utf-8")
        return cls(merges, vocab, special_ids)

    @classmethod
    def from_gpt2(cls, encoder_json: Path, vocab_bpe: Path) -> BPETokenizer:
        """Build GPT-2's tokenizer from its two files, keeping GPT-2's token ids.

        encoder.json maps token text -> id. vocab.bpe lists the merges, one
        "left right" pair per line, earliest first.
        """
        encoder = json.loads(Path(encoder_json).read_text(encoding="utf-8"))
        char_to_byte = _gpt2_char_to_byte()

        vocab = {}
        for token, i in sorted(encoder.items(), key=lambda item: item[1]):
            if token == GPT2_END_OF_TEXT:  # written as plain text, not as byte characters
                vocab[i] = token.encode("utf-8")
            else:
                vocab[i] = bytes(char_to_byte[c] for c in token)

        merges = {}
        lines = Path(vocab_bpe).read_text(encoding="utf-8").split("\n")
        for line in lines[1:]:  # the first line is a "#version" header
            if line:
                left, right = line.split()
                merges[encoder[left], encoder[right]] = encoder[left + right]

        return cls(merges, vocab, {GPT2_END_OF_TEXT: encoder[GPT2_END_OF_TEXT]})

    def encode(
        self, text: str, allowed_special: Literal["none", "all"] | set[str] = "none"
    ) -> list[int]:
        """Turn `text` into token ids.

        By default a special token written inside `text` is encoded as ordinary
        characters, so text typed by a user can never end the model's turn.
        Pass "all" or a set of token strings to turn them into special ids.
        """
        if allowed_special == "none":
            allowed: set[str] = set()
        elif allowed_special == "all":
            allowed = set(self.special_ids)
        elif isinstance(allowed_special, set) and allowed_special <= self.special_ids.keys():
            allowed = allowed_special
        else:
            raise ValueError(
                f'allowed_special must be "none", "all" or a set of known special tokens, '
                f"not {allowed_special!r}"
            )
        if not allowed:
            return self._encode_ordinary(text)

        # The capturing group makes split() keep the special tokens. Longest first,
        # in case one special token is the start of another.
        pattern = "|".join(map(regex.escape, sorted(allowed, key=len, reverse=True)))
        ids: list[int] = []
        for i, part in enumerate(regex.split(f"({pattern})", text)):
            if i % 2:  # odd positions are the captured special tokens
                ids.append(self.special_ids[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in regex.findall(GPT2_SPLIT_PATTERN, text):
            cached = self._cache.get(chunk)
            if cached is None:
                cached = self._cache[chunk] = self._encode_chunk(chunk)
            ids.extend(cached)
        return ids

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = [self._byte_ids[b] for b in chunk.encode("utf-8")]
        while len(ids) > 1:
            # Of all neighbouring pairs, apply the merge that was learned first.
            pair = min(pairwise(ids), key=lambda p: self._ranks.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def decode_bytes(self, ids: list[int]) -> bytes:
        return b"".join(self.vocab[i] for i in ids)

    def decode(self, ids: list[int]) -> str:
        """Turn ids back into text. Invalid UTF-8 becomes U+FFFD instead of an error."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        data = {
            # A list, not an object, because the order of the merges matters.
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
            # JSON cannot hold raw bytes, so each token is written in hexadecimal.
            "vocab": {str(i): token.hex() for i, token in self.vocab.items()},
            "special_ids": self.special_ids,
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            merges={(a, b): new_id for a, b, new_id in data["merges"]},
            vocab={int(i): bytes.fromhex(token) for i, token in data["vocab"].items()},
            special_ids=data["special_ids"],
        )


class StreamDecoder:
    """Decodes one token at a time, for text that appears while it is generated.

    One character (Hindi, Gujarati, emoji) can take several bytes that land in
    different tokens. Incomplete bytes are held back until the rest arrives, so
    a half character is never shown.
    """

    def __init__(self, tokenizer: BPETokenizer) -> None:
        self.tokenizer = tokenizer
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token_id: int) -> str:
        """Add a token and return the characters it completed (may be "")."""
        return self._decoder.decode(self.tokenizer.decode_bytes([token_id]))

    def flush(self) -> str:
        """Return whatever is left at the end of the stream, and reset."""
        return self._decoder.decode(b"", final=True)
