"""Tests for the office model comparison and sensitivity run: helpers, variants and saved results."""
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold

import model as M
import office_only as OO


@pytest.fixture(name="toy")
def fixture_toy():
    """Small random branch table and target."""
    rng = np.random.default_rng(0)
    n = 60
    t = pd.DataFrame({"bank": rng.choice(["A", "A", "A", "B", "C"], n), "county": "003",
                      "age_yrs": rng.uniform(1, 40, n), "lat": rng.uniform(21.2, 21.6, n),
                      "lon": rng.uniform(-158.2, -157.7, n), OO.OFFICE: rng.integers(0, 9000, n)})
    return t, rng.normal(size=n)


def test_spatial_folds_reproduce_the_original_cv_predict(toy):
    t, y = toy
    x = M.design(t, ["A"])
    groups = KMeans(M.N_AREAS, n_init=10, random_state=2).fit_predict(t[["lat", "lon"]])
    want = np.zeros(len(y))
    for tr, te in GroupKFold(M.N_FOLDS).split(x, y, groups):
        want[te] = M.ridge().fit(x.iloc[tr], y[tr]).predict(x.iloc[te])
    assert np.allclose(M.cv_predict(M.ridge, x, y, t[["lat", "lon"]], 2), want)


def test_variant_changes_one_choice(toy):
    t, _ = toy
    x = M.design(t, M.bank_list(t))
    assert OO.variant(t, x, "areas", 12)[1] == (12, M.N_FOLDS)
    assert OO.variant(t, x, "folds", 5)[1] == (M.N_AREAS, 5)
    xb, split = OO.variant(t, x, "min_bank", 1)
    assert split == (M.N_AREAS, M.N_FOLDS)
    assert sorted(c for c in xb if c.startswith("bank=")) == ["bank=A", "bank=B", "bank=C"]
    raw = OO.variant(t, x, "office", "raw")[0]
    assert np.array_equal(raw[OO.OFFICE], t[OO.OFFICE]) and np.allclose(np.expm1(x[OO.OFFICE]), t[OO.OFFICE])


def test_robustness_names_failing_settings():
    sens = pd.DataFrame({"choice": ["areas", "cutoff"], "setting": ["12", "2015"],
                         "passes": [True, False]})
    assert OO.robustness(sens) == "the office gain depends on cutoff = 2015"
    assert OO.robustness(sens.assign(passes=True)).endswith("robust to every fixed choice")


SAVED = OO.OUT / "model_comparison.csv"


@pytest.mark.skipif(not SAVED.exists(), reason="run src/office_only.py first")
def test_saved_results():
    sens = pd.read_csv(OO.OUT / "sensitivity.csv")
    ref = sens[sens.reference & (sens.choice != "cutoff")]
    assert len(sens) == sum(map(len, OO.SETTINGS.values())) and len(ref) == 4
    assert np.allclose(ref.R2_office, 0.498, atol=1e-3) and np.allclose(ref.R2_baseline, 0.305, atol=1e-3)
    assert (sens.lo <= sens.gain).all() and (sens.gain <= sens.hi).all()
    res = pd.read_csv(SAVED).set_index("model")
    assert res.loc["Ridge", "r2"] == pytest.approx(0.498, abs=1e-3)
    assert not set(OO.UNTUNED) & set(res.index) and "XGBoost (tuned)" in res.index
