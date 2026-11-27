"""Build the model inputs for every Hawaii bank branch: bank, county, age and jobs within a short drive."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DRIVE_MIN = 10
SECTORS = [f"CNS{i:02d}" for i in range(1, 21)]
OFFICE = ["CNS09", "CNS10", "CNS11", "CNS12", "CNS13"]


def haversine_km(lat1, lon1, lat2, lon2):
    """Pairwise great-circle distance matrix in km."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(a, float)) for a in (lat1, lon1, lat2, lon2))
    dlat = lat2[None, :] - lat1[:, None]
    dlon = lon2[None, :] - lon1[:, None]
    a = (np.sin(dlat / 2) ** 2
         + np.cos(lat1)[:, None] * np.cos(lat2)[None, :] * np.sin(dlon / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def load_tracts():
    """Census tract centers with LODES workplace jobs in each sector, in total and in office sectors."""
    cen = pd.read_csv(RAW / "tract_centroids_hi.csv", dtype={"GEOID": str})
    sec = pd.read_csv(RAW / "lodes_sectors_tract_hi.csv", dtype={"GEOID": str})
    t = cen[["GEOID", "INTPTLAT", "INTPTLONG"]].merge(sec[["GEOID", *SECTORS]], on="GEOID", how="left")
    t[SECTORS] = t[SECTORS].fillna(0)
    t["jobs"] = t[SECTORS].sum(1)
    t["jobs_office"] = t[OFFICE].sum(1)
    t["county"] = t["GEOID"].str[2:5]
    return t.rename(columns={"INTPTLAT": "lat", "INTPTLONG": "lon"})


def load_branches(year):
    """Load one year of FDIC branches, flagging rows usable for training."""
    b = pd.read_csv(RAW / "fdic_sod_hi.csv")
    b = b[b["YEAR"] == year].copy()
    b = b.rename(columns={"SIMS_LATITUDE": "lat", "SIMS_LONGITUDE": "lon",
                          "NAMEFULL": "bank", "NAMEBR": "branch", "DEPSUMBR": "deposits"})
    est = pd.to_datetime(b["SIMS_ESTABLISHED_DATE"], format="%m/%d/%Y", errors="coerce")
    b["age_yrs"] = (pd.Timestamp(f"{year}-06-30") - est).dt.days / 365.25
    b["train_ok"] = (b["BKMO"] == 0) & (b["BRSERTYP"] == 11) & (b["deposits"] > 0)
    return b.reset_index(drop=True)


def drive_jobs(sites, tracts, roads):
    """All jobs and office jobs in the tracts within a DRIVE_MIN minute drive of each site."""
    near = (roads.minutes(sites, tracts) <= DRIVE_MIN).astype(float)
    return pd.DataFrame({f"{c}_{DRIVE_MIN}min": near @ tracts[c].to_numpy() for c in ["jobs", "jobs_office"]},
                        index=sites.index)


def training_table(year, roads):
    """One row per usable branch: bank, county of the nearest tract, age, drive-time jobs, log deposits."""
    tracts, br = load_tracts(), load_branches(year)
    near = haversine_km(br["lat"], br["lon"], tracts["lat"], tracts["lon"]).argmin(1)
    t = br.assign(county=tracts["county"].to_numpy()[near]).join(drive_jobs(br, tracts, roads))
    t = t[t["train_ok"]].reset_index(drop=True)
    t["log_dep"] = np.log(t["deposits"])
    return t, tracts, br
