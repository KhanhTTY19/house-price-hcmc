"""Read streets and old ward boundaries from the OpenStreetMap extract of 01/01/2025 (Geofabrik) -> out/osm_map.pkl

Run from the repository folder:  python phase7_feature_engineering/osm_map.py
"""
import os
import pickle

import osmium
import shapely.wkb
from shapely.geometry import box

HERE = os.path.dirname(os.path.abspath(__file__))
PBF = os.path.join(HERE, "out", "vietnam-250101.osm.pbf")      # https://download.geofabrik.de/asia/vietnam-250101.osm.pbf
OUT = os.path.join(HERE, "out", "osm_map.pkl")
# boxes of the new TP.HCM and Côn Đảo used in Phase 1 for the original coordinates
BOXES = box(106.3, 10.3, 107.7, 11.6).union(box(106.0, 8.5, 106.8, 8.85))
NAME_TAGS = ("name", "name:vi", "alt_name", "old_name", "official_name", "ref")


def main():
    wkb, streets, units = osmium.geom.WKBFactory(), [], []
    for o in osmium.FileProcessor(PBF).with_locations().with_areas(osmium.filter.TagFilter(("boundary", "administrative"))):
        if o.is_way() and "highway" in o.tags and any(t in o.tags for t in NAME_TAGS) and len(o.nodes) > 1:
            try:
                g = shapely.wkb.loads(wkb.create_linestring(o), hex=True)
            except (osmium.InvalidLocationError, RuntimeError):
                continue
            if g.intersects(BOXES):
                streets.append(({t: o.tags[t] for t in NAME_TAGS if t in o.tags}, o.tags["highway"], g))
        elif o.is_area() and o.tags.get("boundary") == "administrative" and o.tags.get("admin_level") in ("4", "6", "8"):
            try:
                g = shapely.wkb.loads(wkb.create_multipolygon(o), hex=True)
            except RuntimeError:
                continue
            if g.intersects(BOXES):
                units.append((o.tags["admin_level"], o.tags.get("name", ""), g.buffer(0)))
    with open(OUT, "wb") as f:
        pickle.dump({"streets": streets, "units": units}, f)
    print(len(streets), "named ways,", len(units), "administrative areas")


if __name__ == "__main__":
    main()
