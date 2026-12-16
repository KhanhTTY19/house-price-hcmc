"""Phase 10: the saved final model and how to use it on new listings.

    bundle = load()
    price_vnd = predict(bundle, add_price_free_features(listings))         # listings: columns of the integrated table (Phase 3), no price needed

The bundle holds what was learned from Development: three models (28, 32 and 36 features; the last one is the final model),
the area-price encoder, the category lists and the median price.  Geocoding also needs the map of Phase 7.
"""
import os

import numpy as np
import pandas as pd

import models as M
import area_prices  # noqa: E402  (phase7 is importable through models)
from models import P

BUNDLE = os.path.join(M.OUT, "final_model", "model.pkl")


def load(path=BUNDLE):
    return pd.read_pickle(path)


def add_price_free_features(listings):
    """estimated_floor_area_m2, street_latitude, street_longitude, made as in Phase 7"""
    from geocode import geocode
    return listings.assign(estimated_floor_area_m2=listings.land_area_m2 * listings.floors).join(geocode(listings)[["street_latitude", "street_longitude"]])


def model_input(bundle, data, n=36):
    """Area prices and categories come from the training data only; an unknown category becomes missing."""
    prices = area_prices.transform(bundle["area_prices"], data[list(area_prices.AREAS.values())])
    X = data[[c for c in M.FEATURES[n] if c not in prices]].join(prices)[M.FEATURES[n]]
    for c in X:
        X[c] = X[c].astype(pd.CategoricalDtype(bundle["categories"][c])) if c in P.CATEGORICAL else X[c].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    return X


def predict(bundle, data, n=36):
    """Asking price in VND"""
    return P.to_vnd(bundle["models"][n].predict(model_input(bundle, data, n)))
