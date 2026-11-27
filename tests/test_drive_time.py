"""Tests for the drive-time radius test: the per-radius sums, the verdict and the saved results."""
import numpy as np
import pandas as pd
import pytest

import drive_time as D


def test_radius_sums_counts_tracts_within_each_drive_time():
    mins = np.array([[3.0, 10.0, 40.0], [8.0, 12.0, 25.0]])
    jobs = pd.DataFrame({"office": [1.0, 10.0, 100.0], "all": [2.0, 20.0, 200.0]})
    s = D.radius_sums(mins, jobs, radii=(5, 10, 30))
    assert list(s.columns) == ["office_5", "office_10", "office_30", "all_5", "all_10", "all_30"]
    assert s.office_5.tolist() == [1, 0]
    assert s.office_10.tolist() == [11, 1]
    assert s.office_30.tolist() == [11, 111]
    assert s.all_10.tolist() == [22, 2]


def _office(r2, lo_bonf):
    return pd.DataFrame({"job": "office", "minutes": D.MINUTES, "R2": r2, "lo_bonf": lo_bonf})


def test_verdict_tiers():
    flat = [0.0] * len(D.MINUTES)
    assert D.verdict(_office([0.40, 0.50, 0.49, 0.48, 0.47, 0.46], flat)) == D.TIERS[0]
    assert D.verdict(_office([0.40, 0.50, 0.51, 0.48, 0.47, 0.46], flat)) == D.TIERS[1]
    assert D.verdict(_office([0.40, 0.50, 0.55, 0.48, 0.47, 0.46],
                             [0, 0, 0.01, 0, 0, 0])) == D.TIERS[2]


@pytest.mark.skipif(not (D.OUT / "radii.csv").exists(), reason="run src/drive_time.py first")
def test_saved_results():
    res = pd.read_csv(D.OUT / "radii.csv").set_index("key")
    assert len(res) == 1 + 2 * len(D.MINUTES)
    assert res.loc["baseline", "R2"] == pytest.approx(0.305, abs=1e-3)
    assert res.loc["office_10", "R2"] == pytest.approx(0.498, abs=1e-3)
    assert res.loc["all_10", "R2"] == pytest.approx(0.475, abs=1e-3)
    ten = res[res.minutes == D.REF]
    assert (ten[["diff_vs_10", "lo_bonf", "hi_bonf"]] == 0).all().all()
    rest = res[res.job != "none"]
    assert ((rest.lo_bonf <= rest.lo95) & (rest.hi95 <= rest.hi_bonf)).all()
    assert (rest.groupby("job").seeds_best.sum() == 5).all()
