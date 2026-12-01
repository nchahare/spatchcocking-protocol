"""The shipped notebooks: each .ipynb matches its paired .py and has no outputs.

The notebooks are shipped twice, as .ipynb to open directly and as .py to read
and diff. An edit to one that is not synced to the other would leave readers
running different code depending on which file they opened, so this fails as
soon as the two differ, cell by cell.
"""
from pathlib import Path

import pytest

jupytext = pytest.importorskip("jupytext")

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
PAIRS = sorted(NOTEBOOKS.glob("[0-9][0-9]_*.py"))


def _cells(notebook):
    return [(c.cell_type, c.source.strip()) for c in notebook.cells]


def test_every_notebook_is_shipped():
    assert PAIRS, "no notebooks found"
    missing = [p.name for p in PAIRS if not p.with_suffix(".ipynb").exists()]
    assert not missing, f"no .ipynb for {missing}; run: jupytext --sync notebooks/*.py"


@pytest.mark.parametrize("py", PAIRS, ids=lambda p: p.stem)
def test_ipynb_matches_py(py):
    from_py = jupytext.read(py)
    from_ipynb = jupytext.read(py.with_suffix(".ipynb"))
    assert _cells(from_ipynb) == _cells(from_py), (
        f"{py.stem}.ipynb and {py.name} differ; run: jupytext --sync {py.as_posix()}")


@pytest.mark.parametrize("py", PAIRS, ids=lambda p: p.stem)
def test_ipynb_has_no_outputs(py):
    nb = jupytext.read(py.with_suffix(".ipynb"))
    with_output = [i for i, c in enumerate(nb.cells)
                   if c.cell_type == "code" and (c.get("outputs") or c.get("execution_count"))]
    assert not with_output, f"{py.stem}.ipynb has outputs in cells {with_output}; clear them"


@pytest.mark.parametrize("py", PAIRS, ids=lambda p: p.stem)
def test_names_its_protocol_steps(py):
    first = jupytext.read(py).cells[0].source
    assert "**Protocol step" in first, f"{py.name} does not say which protocol steps it covers"
