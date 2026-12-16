"""One listing typed in the demo -> the 36 features of the model, with the same programs that prepared the training data.

Phase 1 readers for the title and the description, Phase 3 names for the street, Phase 7 features.  As in the cleaning of
Nhà Tốt, a value given in a field is kept and the text only fills the empty ones; what nobody states stays missing.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for folder in ("phase10_modeling", "phase7_feature_engineering", "phase3_integration", "02_clean_raw"):
    sys.path.insert(0, os.path.join(ROOT, folder))
import extra_fields as X  # noqa: E402
import inference as I  # noqa: E402
import textparse as tp  # noqa: E402
from clean_nhatot import fill_sides  # noqa: E402
from streets import split_street  # noqa: E402

FROM_TEXT = {"floors": tp.floors, "legal_status": tp.legal, "road_width_m": tp.road_width, "direction": tp.direction, "furnishing": tp.furnish_level,
             "condition": tp.condition, "completion_cert": tp.completion, "has_elevator": tp.elevator, "has_rooftop": tp.rooftop,
             "has_mezzanine": tp.mezzanine, "corner_or_two_fronts": tp.corner}


def empty(v):
    return v is None or v is pd.NA or v != v


def read_listing(form, title, description):
    """form: attribute -> value or None  ->  (all attributes, names of those read from the text)"""
    text, h = tp.norm(title, description), dict(form)
    for name, reader in FROM_TEXT.items():
        if empty(h.get(name)):
            h[name] = reader(text)[0]
    if empty(form.get("furnishing")):
        h["furnishing"] = tp.FURNISH2.get(h["furnishing"])
    for name, reader in (("bedrooms", tp.bedrooms), ("toilets", tp.toilets)):
        if empty(h.get(name)):
            h[name] = reader(text)
    h["car_access"] = {"yes": True, "no": False}.get(tp.car_access(text)[1])
    one = lambda v: pd.Series([np.nan if empty(v) else v])
    W, L, _ = fill_sides(one(h["land_area_m2"]), one(h.get("width_m")), one(h.get("length_m")), pd.Series([tp.dims(text)]))
    h["width_m"], h["length_m"] = W[0], L[0]
    six, _ = X.derive(pd.Series([text]), one(h["house_type_std"]), one(h["land_area_m2"]), one(h["floors"]).astype(float), pd.Series([h["car_access"]], dtype=object))
    h.update({name: six[name][0] for name in six if not name.endswith("_src")})
    return h, [name for name, v in h.items() if not empty(v) and empty(form.get(name))]


def street_key(text, district, old_wards):
    """Street typed by the user -> (key as in Phase 3, message).  A numbered street exists in many wards, so its key holds the old ward."""
    name = split_street(text)[0]
    if name is None:
        return None, f"“{text}” is not a street name. The estimate uses only the ward and its former district."
    if re.fullmatch(r"số \d+[a-z]?", name):
        if len(old_wards) != 1:
            return None, "A numbered street needs its old ward. Please choose the street from the list."
        return f"{district} | {next(iter(old_wards))} | {name}", None
    return f"{district} | {name}", None


def features(h, streets, old_wards):
    """-> table with one row for inference.predict, result of the street search on the map.  The coordinates of the website stay missing."""
    x = pd.DataFrame([{**dict.fromkeys(I.FEATURES[28] + I.P.GEOGRAPHIC), **h}])[I.FEATURES[28] + I.P.GEOGRAPHIC]
    for c in x:
        x[c] = x[c].astype(object if c in I.P.CATEGORICAL else "boolean" if c in I.P.BOOLEAN else float)
    x["estimated_floor_area_m2"] = x.land_area_m2 * x.floors
    key, ward = h["street_key"], h["ward_new_code"]
    old_ward = key.split(" | ")[1] if key and key.count("|") == 2 else next(iter(old_wards)) if len(old_wards) == 1 else None
    lat, lon, found, *_ = streets.locate(pd.Series({"street_key": key, "ward_old_code": old_ward, "ward_new_code": ward, "district_old": h["district_old_ref"],
                                                    "ward_old": None, "ward_new": streets.ref.new_name.get(ward), "ward_new_status": None}))
    if lat is not None:
        x["street_latitude"], x["street_longitude"] = lat, lon
    return x, found
