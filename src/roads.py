"""Drive times between points in Hawaii on the OpenStreetMap road network."""
from pathlib import Path

import igraph as ig
import numpy as np
import osmium
from scipy.spatial import cKDTree

PBF = Path(__file__).resolve().parents[1] / "data" / "raw" / "hawaii-2026-11-04.osm.pbf"
SPEED_KMH = {
    "motorway": 80, "trunk": 65, "primary": 55, "secondary": 50, "tertiary": 40,
    "motorway_link": 45, "trunk_link": 40, "primary_link": 40, "secondary_link": 35,
    "tertiary_link": 30, "unclassified": 35, "residential": 30, "living_street": 15,
}
MIN_COMPONENT = 200


def _xy(lat, lon):
    """Planar coordinates in km for nearest-node snapping."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return np.c_[np.radians(lat) * 6371.0, np.radians(lon) * 6371.0 * np.cos(np.radians(20.8))]


def _drive_ways(path):
    """Yield (speed km/h, [(ref, lat, lon), ...]) for every drivable way."""
    fp = osmium.FileProcessor(str(path), osmium.osm.NODE | osmium.osm.WAY).with_locations()
    for obj in fp:
        if not obj.is_way():
            continue
        speed = SPEED_KMH.get(obj.tags.get("highway"))
        if speed is not None:
            yield speed, [(n.ref, n.lat, n.lon) for n in obj.nodes if n.location.valid()]


def build_graph(path=PBF):
    """Undirected drive graph weighted by travel minutes, plus node coordinates."""
    ids, coords, edges, w = {}, [], [], []
    for speed, pts in _drive_ways(path):
        for ref, la, lo in pts:
            if ref not in ids:
                ids[ref] = len(coords)
                coords.append((la, lo))
        xy = _xy([p[1] for p in pts], [p[2] for p in pts])
        km = np.hypot(*np.diff(xy, axis=0).T)
        edges += [(ids[a[0]], ids[b[0]]) for a, b in zip(pts, pts[1:])]
        w += list(km / speed * 60)
    g = ig.Graph(n=len(coords), edges=edges, directed=False)
    g.es["w"] = w
    coords = np.array(coords)
    return g, coords[:, 0], coords[:, 1]


class Roads:
    """Drive-time lookups from any point to a fixed set of target points."""

    def __init__(self, targets):
        self.g, lat, lon = build_graph()
        comp = np.array(self.g.connected_components().membership)
        big = np.flatnonzero(np.bincount(comp)[comp] >= MIN_COMPONENT)
        self._tree, self._big = cKDTree(_xy(lat[big], lon[big])), big
        self._targets = np.unique(self.snap(targets["lat"], targets["lon"]))
        self._col = {n: i for i, n in enumerate(self._targets)}
        self._cache = {}

    def snap(self, lat, lon):
        """Nearest graph node in a large component for each point."""
        return self._big[self._tree.query(_xy(lat, lon))[1]]

    def minutes(self, src, dst):
        """Drive-time matrix in minutes from src rows to dst rows (dst must be within targets)."""
        s, d = self.snap(src["lat"], src["lon"]), self.snap(dst["lat"], dst["lon"])
        new = [n for n in np.unique(s) if n not in self._cache]
        if new:
            rows = self.g.distances(source=new, target=self._targets.tolist(), weights="w")
            self._cache.update(zip(new, np.asarray(rows, np.float32)))
        cols = np.array([self._col[n] for n in d])
        return np.stack([self._cache[n][cols] for n in s])
