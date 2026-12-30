"""The point of this project is hand-written code, so reference libraries stay in tests."""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "apna_gpt"
FORBIDDEN = {"transformers", "tiktoken"}


def forbidden_imports(source: str) -> list[str]:
    """Return the forbidden modules that `source` imports.

    The code is parsed rather than searched as text, so comments and docstrings
    may name the libraries, and no spelling of an import slips through.
    """
    names = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:  # 0: not a relative import
            names.append(node.module)
        elif isinstance(node, ast.Call):
            # import_module("x"), importlib.import_module("x") or __import__("x")
            function = getattr(node.func, "attr", getattr(node.func, "id", None))
            if function in ("import_module", "__import__"):
                arguments = node.args + [keyword.value for keyword in node.keywords]
                names += [
                    a.value
                    for a in arguments
                    if isinstance(a, ast.Constant) and isinstance(a.value, str)
                ]
    return [name for name in names if name.split(".")[0] in FORBIDDEN]


@pytest.mark.parametrize(
    "source",
    [
        "import transformers",
        "import torch, transformers",
        "import tiktoken as tk",
        "from transformers.models import gpt2",
        "def f():\n    from tiktoken import get_encoding",
        "import importlib\nimportlib.import_module('transformers')",
        "from importlib import import_module\nimport_module(name='tiktoken.core')",
        "__import__('tiktoken')",
    ],
)
def test_checker_catches_every_way_of_importing(source):
    assert forbidden_imports(source)


@pytest.mark.parametrize(
    "source",
    [
        '"""Matches tiktoken and transformers exactly."""',
        "# import transformers\nimport torch",
        "name = 'transformers'",
        "import transformers_like",
        "from . import tokenizer",
    ],
)
def test_checker_allows_mentions_that_import_nothing(source):
    assert forbidden_imports(source) == []


def test_package_never_uses_reference_libraries():
    files = sorted(PACKAGE.rglob("*.py"))
    assert files, f"no source files found in {PACKAGE}"
    offenders = [f.name for f in files if forbidden_imports(f.read_text(encoding="utf-8"))]
    assert offenders == []
