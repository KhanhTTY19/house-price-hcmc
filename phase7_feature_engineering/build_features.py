"""Phase 7: the new features that do not use the price -> out/features_development.csv, tables/geocoding_*.csv

Run from the repository folder after osm_map.py:  python phase7_feature_engineering/build_features.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "phase4_splitting"))
from geocode import geocode  # noqa: E402
from split import read_development  # noqa: E402


def distance_km(lat1, lon1, lat2, lon2):
    a, b, c, d = (np.radians(x.astype(float)) for x in (lat1, lon1, lat2, lon2))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((a - c) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((b - d) / 2) ** 2))


def main():
    d = read_development()
    g = geocode(d)
    features = pd.DataFrame({"record_id": d.record_id, "estimated_floor_area_m2": d.land_area_m2 * d.floors}).join(g)
    features.to_csv(os.path.join(HERE, "out", "features_development.csv"), index=False, encoding="utf-8")

    tables = os.path.join(HERE, "tables")
    os.makedirs(tables, exist_ok=True)
    pd.crosstab(g.geocode_result, d.source, margins=True, margins_name="all").to_csv(os.path.join(tables, "geocoding_result.csv"))
    pd.crosstab(g.geocode_area, g.geocode_result, margins=True, margins_name="all").to_csv(os.path.join(tables, "geocoding_by_area_used.csv"))
    both = g.street_latitude.notna() & d.latitude_raw.notna()
    km = distance_km(g.street_latitude, g.street_longitude, d.latitude_raw, d.longitude_raw)[both]
    q = [.25, .5, .75, .9]
    pd.concat({"distance to the original point (km), " + k: v.describe(percentiles=q) for k, v in km.groupby(d.coord_raw_origin)}
              | {"farthest part of the street inside the area (km)": (g.street_reach_m / 1000).describe(percentiles=q)},
              axis=1).T.round(2).to_csv(os.path.join(tables, "geocoding_precision.csv"))


if __name__ == "__main__":
    main()
