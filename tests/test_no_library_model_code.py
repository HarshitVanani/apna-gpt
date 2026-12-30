"""The point of this project is hand-written code, so reference libraries stay in tests."""

import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "apna_gpt"
FORBIDDEN = re.compile(r"\b(import\s+transformers|from\s+transformers|tiktoken)\b")


def test_package_never_uses_reference_libraries():
    files = sorted(PACKAGE.rglob("*.py"))
    assert files, f"no source files found in {PACKAGE}"
    offenders = [f.name for f in files if FORBIDDEN.search(f.read_text(encoding="utf-8"))]
    assert offenders == []
