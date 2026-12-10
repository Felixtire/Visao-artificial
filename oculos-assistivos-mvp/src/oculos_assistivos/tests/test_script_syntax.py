"""Regression: compile-check every Python script and source file."""
import pathlib
import py_compile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]  # oculos-assistivos-mvp/
PY_FILES = sorted(
    p
    for p in ROOT.rglob("*.py")
    if ".venv" not in p.parts
    and "__pycache__" not in p.parts
    and ".git" not in p.parts
)


@pytest.mark.parametrize("path", PY_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_script_compiles(path: pathlib.Path) -> None:
    py_compile.compile(str(path), doraise=True)
