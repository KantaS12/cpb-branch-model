"""Download the public Hawaii data for the branch deposit model into data/raw."""
import io
import gzip
import zipfile
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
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


def fetch_osm():
    """Download the Geofabrik OpenStreetMap extract for Hawaii."""
    content = get("https://download.geofabrik.de/north-america/us/hawaii-latest.osm.pbf").content
    (RAW / "hawaii-latest.osm.pbf").write_bytes(content)
    return content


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
                     ("OSM bytes", fetch_osm), ("Tract shapes", fetch_tract_shapes)]:
        print(f"{name}: {len(fn())} rows")


if __name__ == "__main__":
    main()
