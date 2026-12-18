"""The leaf modules under the twin and the studies (D2041, D2042): atomic writes, and a study
that loads no twin code."""
import subprocess
import sys

import pytest

from nagasim import fileio


def test_staged_replaces_on_success_and_cleans_on_failure(tmp_path):
    target = tmp_path / "out.bin"
    target.write_bytes(b"old")
    with fileio.staged(target) as tmp:
        tmp.write_bytes(b"new")
    assert target.read_bytes() == b"new" and [p.name for p in tmp_path.iterdir()] == ["out.bin"]
    with pytest.raises(RuntimeError), fileio.staged(target) as tmp:
        tmp.write_bytes(b"half")
        raise RuntimeError
    assert target.read_bytes() == b"new" and [p.name for p in tmp_path.iterdir()] == ["out.bin"]


def test_write_text_and_json_are_whole_or_unchanged(tmp_path):
    target = tmp_path / "a" / "x.json"
    fileio.write_json(target, {"n": 1})
    with pytest.raises(OSError):
        fileio.write_json(target, {"n": float("nan")})
    assert target.read_text(encoding="utf-8") == '{"n": 1}'
    assert fileio.parse_interval("15m") == 900.0


@pytest.mark.parametrize("module", ["study", "studypackage", "studysensitivity", "studywriteup"])
def test_study_modules_load_no_twin_code(module):
    code = (f"import sys, nagasim.{module}; "
            "bad = [m for m in ('nagasim.twin', 'nagasim.plant', 'nagasim.score', 'nagasim.live') "
            "if m in sys.modules]; sys.exit(1 if bad else 0)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


def test_study_page_and_writeup_import_without_lazy_imports():
    """D2043: the write-up builds on `studybase` only; the page builds on both (no cycle)."""
    import ast
    from pathlib import Path

    import nagasim
    root = Path(nagasim.__file__).parent
    assert "studypage" not in (root / "studywriteup.py").read_text(encoding="utf-8")
    for name in ("studypage", "studywriteup", "studybase"):
        tree = ast.parse((root / f"{name}.py").read_text(encoding="utf-8"))
        late = [n for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) for n in ast.walk(f)
                if isinstance(n, (ast.Import, ast.ImportFrom))
                and ("studywriteup" in ast.dump(n) or "studypage" in ast.dump(n))]
        assert not late, name
