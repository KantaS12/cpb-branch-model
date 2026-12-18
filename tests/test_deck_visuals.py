"""Checks for the slide 7 test set map."""
import numpy as np
import pandas as pd
import shapely
from sklearn.model_selection import GroupKFold

import deck_visuals as V
import model as M


def branches(n=201, seed=0):
    """Random branch points over the main islands."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"lat": rng.uniform(19.0, 22.2, n), "lon": rng.uniform(-160.0, -155.0, n)})


def test_every_neighborhood_gets_the_test_set_of_its_fold():
    t = branches()
    km, sets = V.test_sets(t, 0)
    assert sorted(sets) == list(range(M.N_AREAS))
    assert set(sets.values()) == set(range(1, M.N_FOLDS + 1))
    folds = list(GroupKFold(M.N_FOLDS).split(t, groups=km.labels_))
    for k, (_, test) in enumerate(folds):
        assert {sets[int(a)] for a in km.labels_[test]} == {k + 1}


def test_labels_move_off_branch_dots():
    square = shapely.box(0, 0, 10, 10)
    p = shapely.Point(5, 5)
    q = V.clear_point(square, p, np.array([[5.2, 5.0]]))
    assert square.contains(q) and np.hypot(q.x - 5.2, q.y - 5.0) >= 2.0
    assert V.clear_point(square, p, np.array([[0.0, 0.0]])) == p


def test_inset_skips_oahu_and_small_neighborhoods():
    geo = {0: shapely.box(-20, 10, -10, 20), 1: shapely.box(100, -100, 140, -60), 2: shapely.box(100, 0, 110, 10)}
    spots = V.label_spots(geo, {0: 1, 1: 2, 2: 3}, V.ISLANDS_BOX)
    assert [k for k, _ in spots] == [2]
