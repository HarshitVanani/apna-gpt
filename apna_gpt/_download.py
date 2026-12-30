"""Download GPT-2's files from Hugging Face and check they are the genuine ones.

Used by the tokenizer (encoder.json, vocab.bpe) and the weight loader
(model.safetensors).
"""

from __future__ import annotations

import hashlib
import tempfile
import urllib.request
from pathlib import Path

# The exact commit of the Hugging Face repo. "main" can move; a commit id cannot.
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
GPT2_BASE_URL = f"https://huggingface.co/openai-community/gpt2/resolve/{GPT2_REVISION}/"

CHUNK = 1 << 20  # 1 MiB: files are handled in pieces, never held whole in memory


def _sha256_of(path: Path) -> str:
    """The SHA-256 fingerprint of a file, as hexadecimal text."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download_verified(remote_name: str, path: Path, sha256: str) -> Path:
    """Make `path` hold the repo file `remote_name`, and prove it by its SHA-256.

    A file already at `path` is reused only if its hash is right. Otherwise it is
    downloaded again. Raises ValueError if the download does not match.
    """
    if path.is_file() and _sha256_of(path) == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)

    # Write under a temporary ".part" name first, so that an interrupted or wrong
    # download never appears under the real name. The name is unique, so two
    # programs sharing a cache folder cannot write into each other's file.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name, suffix=".part", delete=False
    ) as out:
        temporary = Path(out.name)
    try:
        digest = hashlib.sha256()
        url = GPT2_BASE_URL + remote_name
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as out:
            while chunk := response.read(CHUNK):
                digest.update(chunk)  # hash while saving: one pass over the data
                out.write(chunk)
        actual = digest.hexdigest()
        if actual != sha256:
            raise ValueError(f"{remote_name}: SHA-256 is {actual}, expected {sha256}")
        temporary.replace(path)  # atomic: the real name appears complete or not at all
    finally:
        temporary.unlink(missing_ok=True)  # already gone if the rename happened
    return path
