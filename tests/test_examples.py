from pathlib import Path
import runpy

import pytest

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").rglob("exam_*.py"))


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda path: path.stem)
def test_example(example, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(example), run_name="__main__")
