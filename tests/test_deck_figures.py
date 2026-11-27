"""Checks for the talk's preprocessing and parameter search figures."""
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import pytest

import deck_figures as D
import features as F


def test_drive_bands_match_the_legend():
    minutes = np.array([0.5, 5.0, 5.01, 10.0, 12.0, 15.0, 15.5, np.inf])
    assert D.drive_band(minutes).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert len(D.BAND_LABELS) == len(D.BAND_COLORS) == len(D.BAND_EDGES) + 1


def test_spread_separates_tries_in_the_same_cell():
    res = pd.DataFrame({"a": [3, 3, 3, 1], "b": [5, 5, 5, 5], "r2": [0.2, 0.1, 0.3, 0.0]})
    px = D.spread(res, "a", ["a", "b"])
    assert px.iloc[:3].nunique() == 3 and px.iloc[:3].mean() == pytest.approx(3)
    assert px.iloc[3] == 1
    assert px.iloc[1] < px.iloc[0] < px.iloc[2]


def test_figures_save_at_slide_size(tmp_path):
    for size in (D.SMALL, D.WIDE):
        fig = D.new_fig(size, "Title")
        fig.add_subplot().plot([0, 1], [0, 1])
        h, w = mpimg.imread(D.save(fig, "f.png", tmp_path)).shape[:2]
        assert (w, h) == (round(size[0] * D.DPI), round(size[1] * D.DPI))


@pytest.mark.skipif(not (F.RAW / "fdic_sod_hi.csv").exists(),
                    reason="needs the raw FDIC file in data/, which git does not track")
def test_filter_steps_add_up_to_the_training_branches():
    b = F.load_branches(2026)
    steps = D.filter_steps(b)
    assert steps.to_dict() == {"Main offices": 6, "In-store": 7, "Limited service": 3, "Zero deposits": 0}
    assert len(b) - steps.sum() == b["train_ok"].sum() == 201
