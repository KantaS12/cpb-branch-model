"""Download the public Hawaii data for the branch deposit model into data/raw."""
import hashlib
import io
import gzip
import zipfile
from pathlib import Path

import pandas as pd
import requests

from roads import PBF

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FONTS = ROOT / "data" / "fonts"
OSM_URL = ("https://github.com/KantaS12/cpb-branch-model/releases/download/osm-hawaii-2026-11-04/"
           "hawaii-2026-11-04.osm.pbf")
OSM_SHA256 = "37eff4a572ab932cdc653b8bf9031cbceaba6e6f902e3a0e4fd23a0cd380c9c9"
FONTS_URL = "https://raw.githubusercontent.com/google/fonts/ff5f6bca9517e1875f133deba6cc680c1212a936/ofl"
FONT_SHA256 = {
    "barlow/Barlow-Regular.ttf": "95aa02c7c43096e0dd44d787ba6216864a67157e402adab59b35572e0c1577ea",
    "barlow/Barlow-SemiBold.ttf": "86577cb32f8abe3673db53ca0f4221e6856751a4f6730c867e00f720f8bb1fc5",
    "barlow/Barlow-Bold.ttf": "84e6a4d61e7c3e21f3c50ea6a4f7e5303a3467864c038be6ea3759bab8d547f9",
    "dmserifdisplay/DMSerifDisplay-Regular.ttf": "8cc3643535edf039aa5d95440a8542735e9197e4f4b8d9303e980fefbf5ab616",
}
SOD_FIELDS = [
    "YEAR", "CERT", "NAMEFULL", "UNINUMBR", "BRNUM", "NAMEBR", "ADDRESBR", "CITYBR",
    "ZIPBR", "CNTYNAMB", "DEPSUMBR", "BKMO", "BRSERTYP", "SIMS_LATITUDE",
    "SIMS_LONGITUDE", "SIMS_ESTABLISHED_DATE", "SIMS_ACQUIRED_DATE",
]
GAZ_YEAR = 2023
LODES_YEAR = 2022
LODES_SECTORS = [f"CNS{i:02d}" for i in range(1, 21)]
TRACTS_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_15_tract_500k.zip"


def get(url, **kw):
    """GET a URL and raise on HTTP errors."""
    r = requests.get(url, timeout=120, **kw)
    r.raise_for_status()
    return r


def fetch_sod():
    """Fetch every Hawaii branch-year from FDIC Summary of Deposits."""
    rows, offset = [], 0
    while True:
        j = get("https://api.fdic.gov/banks/sod", params={
            "filters": "STALPBR:HI", "fields": ",".join(SOD_FIELDS),
            "limit": 10000, "offset": offset, "format": "json",
        }).json()
        rows += [d["data"] for d in j["data"]]
        offset += len(j["data"])
        if not j["data"] or offset >= j["meta"]["total"]:
            break
    df = pd.DataFrame(rows).drop(columns=["ID"], errors="ignore")
    df.to_csv(RAW / "fdic_sod_hi.csv", index=False)
    return df


def fetch_gazetteer():
    """Fetch tract centroid coordinates."""
    url = (f"https://www2.census.gov/geo/docs/maps-data/data/gazetteer/"
           f"{GAZ_YEAR}_Gazetteer/{GAZ_YEAR}_gaz_tracts_15.txt")
    df = pd.read_csv(io.StringIO(get(url).text), sep="\t", dtype={"GEOID": str})
    df.columns = df.columns.str.strip()
    df.to_csv(RAW / "tract_centroids_hi.csv", index=False)
    return df


def fetch_lodes():
    """Fetch LODES workplace jobs and sum each of the 20 industry sectors by 2020 tract."""
    url = f"https://lehd.ces.census.gov/data/lodes/LODES8/hi/wac/hi_wac_S000_JT00_{LODES_YEAR}.csv.gz"
    wac = pd.read_csv(io.BytesIO(gzip.decompress(get(url).content)), dtype={"w_geocode": str})
    wac["GEOID"] = wac["w_geocode"].str[:11]
    sec = wac.groupby("GEOID")[LODES_SECTORS].sum().reset_index()
    sec.to_csv(RAW / "lodes_sectors_tract_hi.csv", index=False)
    return sec


def check_sha256(content, expected, name):
    """Raise if the bytes do not have the expected SHA-256."""
    got = hashlib.sha256(content).hexdigest()
    if got != expected:
        raise ValueError(f"{name} has SHA-256 {got}, expected {expected}")
    return content


def fetch_pinned(url, path, sha256):
    """Download a file unless a copy with the expected SHA-256 is already there, and verify it."""
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path.read_bytes()
    content = check_sha256(get(url).content, sha256, url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return content


def fetch_osm():
    """Download the pinned 4 November 2026 OpenStreetMap extract for Hawaii and verify its SHA-256."""
    return fetch_pinned(OSM_URL, PBF, OSM_SHA256)


def fetch_fonts():
    """Download the deck fonts (Barlow, DM Serif Display) from google/fonts at a fixed commit."""
    return [fetch_pinned(f"{FONTS_URL}/{name}", FONTS / Path(name).name, sha)
            for name, sha in FONT_SHA256.items()]


def fetch_tract_shapes():
    """Fetch Census cartographic tract boundaries for Hawaii, used by the preprocessing figures."""
    out = RAW / "census"
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(get(TRACTS_URL).content)) as z:
        z.extractall(out)
    return sorted(p.name for p in out.glob("cb_2023_15_tract_500k.*"))


def main():
    """Download all sources."""
    RAW.mkdir(parents=True, exist_ok=True)
    for name, fn in [("FDIC SOD", fetch_sod), ("Tract centers", fetch_gazetteer), ("LODES", fetch_lodes),
                     ("OSM bytes", fetch_osm), ("Tract shapes", fetch_tract_shapes), ("Font files", fetch_fonts)]:
        print(f"{name}: {len(fn())} rows")


if __name__ == "__main__":
    main()
