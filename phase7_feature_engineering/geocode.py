"""Geocode listings to their street inside the old ward (units of 30/06/2025) -> street_latitude, street_longitude

Uses the address only, never the price and never the original coordinates.  A listing without a clear match stays missing.
"""
import collections
import os
import pickle
import sys

import pandas as pd
from pyproj import Transformer
from shapely.ops import nearest_points, transform, unary_union
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "phase3_integration"))
from address_text import norm  # noqa: E402
from admin_units import Reference, bare  # noqa: E402
from streets import split_street  # noqa: E402

TO_M = Transformer.from_crs("EPSG:4326", "EPSG:32648", always_xy=True).transform      # UTM zone 48N, metres
TO_DEG = Transformer.from_crs("EPSG:32648", "EPSG:4326", always_xy=True).transform


def street_name(text):
    """The name rules of Phase 3, so that map and listing names are written alike.  A named alley is not the street."""
    name, alley, _ = split_street(text.replace(".", " "))
    return None if alley else name


class StreetMap:
    def __init__(self):
        with open(os.path.join(HERE, "out", "osm_map.pkl"), "rb") as f:
            m = pickle.load(f)
        self.ref = Reference()
        districts = [(bare(n), g) for level, n, g in m["units"] if level == "6"]
        tree = STRtree([g for _, g in districts])
        self.ward = {}                                            # code of 30/06/2025 -> boundary in metres
        for level, n, g in m["units"]:
            if level == "8":
                for i in tree.query(g.representative_point(), predicate="within"):
                    code = self.ref.current.get((districts[i][0], bare(n)))
                    if code:
                        self.ward[code] = transform(TO_M, g)
        ways = collections.defaultdict(list)
        for names, _, g in m["streets"]:
            g = transform(TO_M, g)
            for n in {street_name(part) for text in names.values() for part in text.split(";")} - {None}:
                ways[n].append(g)
        self.street = {n: unary_union(g) for n, g in ways.items()}
        t = pd.read_csv(os.path.join(HERE, "..", "phase3_integration", "reference", "old_to_new_units.csv"), dtype=str)
        parts = t.groupby("ward_old_code").ward_new_code.nunique()
        self.split_wards = set(parts.index[parts > 1])            # old wards divided between several new wards
        self.old_of_new = t.groupby("ward_new_code").ward_old_code.agg(set).to_dict()
        self.cache = {}

    def blocks(self, r):
        """Areas in which the listing can lie.  Old wards that went completely into the new ward form one block;
        an old ward divided between new wards is a block of its own, because the map has no boundary of its parts."""
        if r.ward_new_status == "conflict":
            return [], "address conflict"
        if isinstance(r.ward_old_code, str):
            return [{r.ward_old_code}], "old ward"
        old = self.ref.match(r.district_old, r.ward_old, r.ward_new)["old_codes"]       # a ward changed before 30/06/2025
        new = self.old_of_new.get(r.ward_new_code, set())
        if old:
            return [{c} for c in ((old & new) or old)], "old ward changed before 30/06/2025"
        whole = new - self.split_wards
        return ([whole] if whole else []) + [{c} for c in new & self.split_wards], "new ward only"

    def locate(self, r):
        """-> latitude, longitude, result, area used, farthest distance (m) from the point to the street inside the area"""
        none = (None, None)
        blocks, area = self.blocks(r)
        if not isinstance(r.street_key, str):
            return *none, "no street name", area, None
        if not blocks:
            return *none, "no usable ward", area, None
        name = r.street_key.split(" | ")[-1]
        key = (name, tuple(sorted(tuple(sorted(b)) for b in blocks)))
        if key not in self.cache:
            self.cache[key] = self._search(name, blocks)
        return *self.cache[key][:3], area, self.cache[key][3]

    def _search(self, name, blocks):
        street = self.street.get(name)
        if street is None:
            return None, None, "street name not on the map", None
        found = [g for g in (street.intersection(unary_union([self.ward[c] for c in b])) for b in blocks) if g.length > 0]
        if not found:
            return None, None, "street not in this ward on the map", None
        if len(found) > 1:
            return None, None, "street in several possible areas", None
        p = nearest_points(found[0], found[0].centroid)[0]        # the point of the street nearest to its centre of gravity
        lon, lat = TO_DEG(p.x, p.y)
        return lat, lon, "matched", p.hausdorff_distance(found[0])


def geocode(data):
    m = StreetMap()
    out = pd.DataFrame([m.locate(r) for r in data.itertuples()], index=data.index,
                       columns=["street_latitude", "street_longitude", "geocode_result", "geocode_area", "street_reach_m"])
    return out.astype({"street_latitude": float, "street_longitude": float, "street_reach_m": float})
