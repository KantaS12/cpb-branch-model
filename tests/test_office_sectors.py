"""Tests for the office jobs versus sectors test: the paired bootstrap and the saved results."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

import office_sectors as O


def test_paired_diffs_matches_r2_score_on_each_resample():
    rng = np.random.default_rng(1)
    y = rng.normal(size=50)
    a, b = y + rng.normal(0, 0.5, 50), y + rng.normal(0, 0.8, 50)
    d = O.paired_diffs(y, a, {"b": b}, n_boot=5, seed=3)["b"]
    idx = np.random.default_rng(3).integers(0, 50, (5, 50))
    want = [r2_score(y[i], a[i]) - r2_score(y[i], b[i]) for i in idx]
    assert np.allclose(d, want)


@pytest.mark.skipif(not (O.OUT / "sectors.csv").exists(), reason="run src/office_sectors.py first")
def test_saved_results():
    res = pd.read_csv(O.OUT / "sectors.csv").set_index("key")
    assert len(res) == 23 and set(O.SECTORS) <= set(res.index)
    assert res.loc["baseline", "R2"] == pytest.approx(0.305, abs=1e-3)
    assert res.loc["office", "R2"] == pytest.approx(0.498, abs=1e-3)
    assert (res.loc[list(O.SECTORS), "office_minus_hi_bonf"] > 0).all()
