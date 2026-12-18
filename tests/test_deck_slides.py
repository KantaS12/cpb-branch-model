"""Checks that every number and table row on slides 3, 5 and 8 to 13 of the final deck matches the committed results."""
import matplotlib.image as mpimg
import pandas as pd
import pytest

import deck_slides as S
import deck_theme as T
import features as F
import model as M

SLIDE3 = [
    ("Accuracy gain", "Extra variation in deposits explained (R²)", "At least +0.05, interval above 0"),
    ("Second model", "LightGBM also gains from office jobs", "95% interval above 0"),
    ("Job type", "Office jobs against the other 20 sectors", "Highest R² of all 21 job types"),
]
SLIDE5 = [
    ("Branch deposits, 1994 to 2026", "FDIC", "Target, bank, branch age, competitors"),
    ("CPB deposits, 2020 to 2026", "CPB", "CPB trends against predictions"),
    ("ACS 5-year, 2019 to 2023", "Census", "Residents, income and homes nearby"),
    ("LODES workplace jobs, 2022", "Census", "Jobs near each branch or site"),
    ("Credit union branches, 2026", "NCUA", "164 credit union competitors"),
    ("Tract centers, Gazetteer", "Census", "Placing tracts and candidate sites"),
    ("Hawaii road network", "OpenStreetMap", "Drive times"),
]
SLIDE8 = {"rounds": 8, "test_branches": 25, "maps": 5, "backtest_year": 2010, "new_branches": 30}
SLIDE9 = [
    ("Ridge (chosen)", "Penalty, 30 values from 0.01 to 1,000", "Grid search, leave-one-out"),
    ("Lasso, Elastic Net", "Penalty (100 values), L1 share 0.1 to 0.9", "Grid search, 5-fold cross-validation"),
    ("Random forest", "Trees, depth, leaf size, features per split", "40 random tries, 4 neighborhood folds"),
    ("XGBoost", "Trees, learning rate, depth, sampling, L1, L2", "40 random tries, 4 neighborhood folds"),
    ("CatBoost", "Trees, learning rate, depth, L2, sampling", "40 random tries, 4 neighborhood folds"),
    ("K-nearest neighbors", "Neighbors: 5, 10, 15, 20 or 30", "Grid search, 5-fold cross-validation"),
]
SLIDE10 = [
    ("Ridge", "0.50", "0.12"), ("Elastic Net", "0.49", "0.14"), ("Linear regression", "0.49", "0.14"),
    ("Lasso", "0.49", "0.14"), ("Tuned random forest", "0.46", "0.07"), ("Tuned CatBoost", "0.44", "0.05"),
    ("Tuned XGBoost", "0.43", "0.14"), ("K-nearest neighbors", "0.39", "−0.09"), ("Baseline", "0.30", "0.09"),
]
SLIDE11 = {"baseline": "0.30", "office": "0.50", "gain": "+0.19", "min_gain": "+0.05"}
SLIDE12 = {5: "0.49", 10: "0.50", 15: "0.48", 20: "0.45", 25: "0.41", 30: "0.38"}
SLIDE13_TIED = [
    ("Education", "0.51"), ("Finance and insurance", "0.49"), ("Health care", "0.48"), ("Information", "0.50"),
    ("Management", "0.48"), ("Manufacturing", "0.48"), ("Office jobs", "0.50"), ("Other services", "0.50"),
    ("Professional services", "0.50"), ("Real estate", "0.49"), ("Retail trade", "0.48"), ("Wholesale trade", "0.50"),
]
SLIDE13_BELOW = [
    ("Transportation", "0.47"), ("Admin and support", "0.46"), ("Construction", "0.46"), ("Hotels and food", "0.46"),
    ("Arts and recreation", "0.45"), ("Public administration", "0.45"), ("Utilities", "0.43"), ("Agriculture", "0.41"),
    ("No job feature", "0.30"), ("Mining", "0.28"),
]


def test_shown_rounds_to_two_decimals_with_a_true_minus():
    assert [S.shown(v) for v in (0.4976, -0.085, 0.1347)] == ["0.50", "−0.09", "0.13"]
    assert S.shown(0.1926, sign=True) == "+0.19"


def test_slide3_measures():
    assert list(S.slide3_rows().itertuples(index=False, name=None)) == SLIDE3


def test_slide5_sources():
    rows = S.slide5_rows()
    assert list(rows.iloc[:, :3].itertuples(index=False, name=None)) == SLIDE5
    assert rows.loc[rows["In this repository"], "Source"].tolist() == ["FDIC", "Census", "Census", "OpenStreetMap"]


@pytest.mark.skipif(not (F.RAW / "fdic_sod_hi.csv").exists(),
                    reason="needs the raw FDIC file in data/, which git does not track")
def test_slide5_deposit_years_match_the_fdic_file():
    years = pd.read_csv(F.RAW / "fdic_sod_hi.csv")["YEAR"]
    assert (years.min(), years.max()) == (S.FIRST_SOD_YEAR, M.YEAR)


def test_slide8_rounds_and_back_test():
    assert S.slide8_numbers() == SLIDE8


def test_slide9_settings():
    assert list(S.slide9_rows().itertuples(index=False, name=None)) == SLIDE9


def test_slide10_model_bars():
    rows = S.slide10_rows()
    assert [(r.model, S.shown(r.unseen), S.shown(r.new)) for r in rows.itertuples()] == SLIDE10
    assert rows["linear"].tolist() == [True] * 4 + [False] * 5


def test_slide11_lift():
    n = S.slide11_numbers()
    assert {k: S.shown(n[k], sign=k.endswith("gain")) for k in SLIDE11} == SLIDE11
    assert n["lightgbm_agrees"]


def test_slide12_drive_times():
    rows, base = S.slide12_rows()
    assert dict(zip(rows["minutes"], rows["r2"].map(S.shown))) == SLIDE12
    assert S.shown(base) == "0.30"
    assert rows.loc[rows["best"], "minutes"].tolist() == [5, 10]
    assert ((rows["lo"] <= rows["r2"]) & (rows["r2"] <= rows["hi"])).all()


def test_slide13_job_types():
    rows = S.slide13_rows()
    tied, below = rows[rows["tied"]], rows[~rows["tied"]]
    assert list(zip(tied["job"], tied["r2"].map(S.shown))) == SLIDE13_TIED
    assert list(zip(below["job"], below["r2"].map(S.shown))) == SLIDE13_BELOW
    assert ((rows["lo"] <= rows["r2"]) & (rows["r2"] <= rows["hi"])).all()


def test_slides_render_at_the_deck_size(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT", tmp_path)
    for make in (S.slide8, S.slide10, S.slide11, S.slide12, S.slide13):
        path, _ = make()
        assert mpimg.imread(path).shape[:2] == (900, 1600)


def test_missing_fonts_fall_back_to_the_default():
    assert T.font_or_fallback("No Such Font") == T.FALLBACK_FONT
