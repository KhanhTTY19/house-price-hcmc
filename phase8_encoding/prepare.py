"""Phase 8: prepare the 39 candidate features for LightGBM, XGBoost and CatBoost, and transform the target.

    data = load_development()
    for train, held_out in group_folds(data):                              # the five shared outer folds
        F_train, F_held = fold_features(data.iloc[train], data.iloc[held_out])   # all 39 features; once per outer fold
        X_train, X_held = for_model("lightgbm", F_train[FEATURE_SETS[name]], F_held[FEATURE_SETS[name]])
        y_train = to_log(data.price_vnd.iloc[train])                       # predictions: to_vnd(model.predict(X_held))
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for folder in ("phase4_splitting", "phase7_feature_engineering"):
    sys.path.insert(0, os.path.join(HERE, "..", folder))
import area_prices  # noqa: E402
from folds import group_folds  # noqa: E402,F401
from split import read_development  # noqa: E402

NUMERICAL = ["land_area_m2", "width_m", "length_m", "floor_area_m2", "floors", "bedrooms", "toilets", "road_width_m", "dist_to_frontage_m",
             "estimated_floor_area_m2"]
CATEGORICAL = ["house_type_std", "plot_shape", "legal_status", "direction", "furnishing", "condition", "district_old_ref", "ward_new_code", "street_key"]
BOOLEAN = ["completion_cert", "has_elevator", "has_rooftop", "has_mezzanine", "car_parking_in_house", "car_access", "wide_access",
           "corner_or_two_fronts", "alley_through"]
DATETIME = ["first_posted_at", "last_refreshed_at", "posted_at"]
AREA_PRICES = ["district_log_price_m2", "ward_log_price_m2", "street_log_price_m2", "street_house_group_count"]
GEOGRAPHIC = ["street_latitude", "street_longitude", "latitude_raw", "longitude_raw"]

BASELINE = NUMERICAL + CATEGORICAL + BOOLEAN + DATETIME
FEATURE_SETS = {"Baseline": BASELINE,
                "Baseline + Area-level Price Features": BASELINE + AREA_PRICES,
                "Baseline + Area-level Price Features + Geographic Features": BASELINE + AREA_PRICES + GEOGRAPHIC}
NOT_STATED = "not stated"                                          # CatBoost only: text for a missing category


def load_development():
    """Development with the price-free features of Phase 7, joined by record_id."""
    new = pd.read_csv(os.path.join(HERE, "..", "phase7_feature_engineering", "out", "features_development.csv"), dtype={"record_id": str},
                      usecols=["record_id", "estimated_floor_area_m2", "street_latitude", "street_longitude"])
    d = read_development()
    if set(d.record_id) != set(new.record_id):
        raise ValueError("the two files do not have the same listings")
    return d.merge(new, on="record_id", how="left", validate="one_to_one")


def fold_features(train, held_out):
    """The 39 candidates of one outer fold.  Area prices: out-of-fold in the training part; from the whole training part for the held-out part."""
    prices_train, prices_held, _ = area_prices.features(train, held_out)
    names = BASELINE + GEOGRAPHIC
    return train[names].join(prices_train), held_out[names].join(prices_held)


def for_model(model, train, held_out):
    """Column types for one library ("lightgbm", "xgboost" or "catboost").  Categories are learned from the training part."""
    train, held_out = train.copy(), held_out.copy()
    for c in train.columns:
        if c in CATEGORICAL and model == "catboost":
            for part in (train, held_out):
                part[c] = part[c].astype(object).where(part[c].notna(), NOT_STATED).astype(str)
        elif c in CATEGORICAL:
            known = pd.CategoricalDtype(sorted(train[c].dropna().unique()))
            train[c], held_out[c] = train[c].astype(known), held_out[c].astype(known)       # a new category becomes missing
        elif c in DATETIME:                                        # days since 1970-01-01: only a change of unit, the order stays
            for part in (train, held_out):
                part[c] = (part[c] - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
        else:                                                      # numbers; True = 1, False = 0, not stated = missing
            train[c], held_out[c] = (part[c].astype("Float64").to_numpy(dtype=float, na_value=np.nan) for part in (train, held_out))
    return train, held_out


def to_log(price_vnd):
    return np.log(price_vnd)


def to_vnd(predicted_log):
    return np.exp(predicted_log)
