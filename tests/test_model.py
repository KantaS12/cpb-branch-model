"""Tests for the office jobs model: the design matrix, the scores and the saved results."""
import numpy as np
import pandas as pd
import pytest

import model as M


def test_design_logs_job_counts_fills_gaps_and_adds_indicators():
    df = pd.DataFrame({"age_yrs": [1.0, np.nan, 3.0], "jobs_10min": [0.0, np.e - 1, 0.0],
                       M.OFFICE: [0.0, 0.0, np.e ** 2 - 1], "bank": ["A", "B", "A"],
                       "county": ["001", "003", "003"]})
    x = M.design(df, ["A"])
    assert x["jobs_10min"].tolist() == pytest.approx([0, 1, 0])
    assert x[M.OFFICE].tolist() == pytest.approx([0, 0, 2])
    assert x["age_yrs"].tolist() == [1, 2, 3]
    assert x["bank=A"].tolist() == [1, 0, 1]
    assert x["county=003"].tolist() == [0, 1, 1]
    assert M.base_cols(x) == ["age_yrs", "bank=A", *[f"county={c}" for c in M.COUNTIES]]


def test_pairwise_accuracy_counts_pairs_in_the_right_order():
    y = np.array([1.0, 2.0, 3.0])
    assert M.pairwise_accuracy(y, np.array([1.0, 2.0, 3.0])) == 1
    assert M.pairwise_accuracy(y, np.array([3.0, 2.0, 1.0])) == 0
    assert M.pairwise_accuracy(y, np.array([1.0, 3.0, 2.0])) == pytest.approx(2 / 3)


def test_r2_gain_ci_is_zero_for_the_same_predictions():
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    p = y + rng.normal(0, 0.5, 40)
    assert M.r2_gain_ci(y, p, p, n_boot=20).tolist() == [0, 0]


@pytest.mark.skipif(not (M.OUT / "cv_results.csv").exists(), reason="run src/model.py first")
def test_saved_cv_results():
    res = pd.read_csv(M.OUT / "cv_results.csv").set_index("model")
    assert res.loc[M.BASELINE, "R2_log"] == pytest.approx(0.305, abs=1e-3)
    assert res.loc[M.PRIMARY, "R2_log"] == pytest.approx(0.498, abs=1e-3)
