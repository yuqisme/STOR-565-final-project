"""Checks for the Figure 3 helpers; all data here is synthetic."""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from failure_figure import inside_normal, path_length_from_score, top_k_mask


def test_top_k_mask_picks_highest_and_breaks_ties_by_row():
    mask = top_k_mask(np.array([0.1, 0.9, 0.5, 0.9]), k=2)
    assert mask.tolist() == [False, True, False, True]
    mask = top_k_mask(np.array([1.0, 1.0, 1.0]), k=1)
    assert mask.tolist() == [True, False, False]


def test_inside_normal_uses_only_normal_rows():
    X = pd.DataFrame({"V14": np.r_[np.linspace(-1, 1, 101), [0.0, -9.0]],
                      "V12": np.r_[np.linspace(-1, 1, 101), [0.0, 0.0]]})
    normal = np.r_[np.ones(101, bool), [False, False]]
    rows = np.r_[np.zeros(101, bool), [True, True]]
    assert inside_normal(X, normal, rows).tolist() == [True, False]


def test_path_length_inverts_the_score():
    psi = 4096
    c = path_length_from_score(0.5, psi)
    assert abs(c - 15.79) < 0.01
    for h in (3.0, 10.0, 17.0):
        s = 2 ** (-h / c)
        assert abs(path_length_from_score(s, psi) - h) < 1e-9


def test_script_never_touches_test_data():
    tree = ast.parse((SRC / "failure_figure.py").read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert "load_test" not in names
    assert "test.csv" not in (SRC / "failure_figure.py").read_text()
