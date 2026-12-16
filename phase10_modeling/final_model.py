"""Phase 10: train a chosen model on all Development listings and evaluate it on the Holdout Test.

Run from the repository folder after compare.py, with MODEL = first or final:
    python phase10_modeling/final_model.py MODEL rehearse     first outer fold only: must repeat the saved cross-validation predictions
    python phase10_modeling/final_model.py MODEL train        all Development -> out/MODEL_model/model.pkl
    python phase10_modeling/final_model.py MODEL test         reads the Holdout Test -> out/MODEL_model/test_predictions.csv (not repeated if it exists)
The Holdout Test was used twice: first for the best model of the grid search ("first"), then for the best model of the random search
("final").  Each setting was fixed on Development before its Test evaluation.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import inference as I
import models as M
from models import P


def config(which):
    with open(os.path.join(M.TABLES, f"{which}_model.json")) as f:
        return json.load(f)


def path(which, name):
    return os.path.join(M.OUT, f"{which}_model", name)


def train(d, c):
    """The setting of one model with 28, 32 and 36 features.  Out-of-fold area prices for the training listings; the saved encoder is
    learned from all of them."""
    assert c["model"] == "lightgbm"                                    # both chosen models; another library needs its own category handling
    oof = I.area_prices.features(d, d.head(1))[0]
    F = d[P.BASELINE + P.GEOGRAPHIC].join(oof)
    models, categories = {}, {}
    for n, cols in M.FEATURES.items():
        X, _ = P.for_model(c["model"], F[cols], F[cols].head(1))
        models[n] = M.fit(c["model"], c["parameters"], c["trees"], X, P.to_log(d.price_vnd))
        assert models[n].booster_.num_trees() == c["trees"]
        categories |= {x: list(X[x].cat.categories) for x in X if x in P.CATEGORICAL}
    return {"models": models, "features": M.FEATURES, "setting": c, "area_prices": I.area_prices.fit(d), "categories": categories,
            "median_price_vnd": float(d.price_vnd.median()), "listings": len(d)}


def rehearse(c):
    d = P.load_development()
    stored = d[["estimated_floor_area_m2", "street_latitude", "street_longitude"]]
    again = I.add_price_free_features(d.drop(columns=list(stored)))[list(stored)]
    print("price-free features as in Phase 7:", {x: bool(np.allclose(stored[x].astype(float), again[x].astype(float), equal_nan=True, atol=1e-9)) for x in stored})
    a, b = next(iter(P.group_folds(d)))
    bundle = train(d.iloc[a], c)
    for n in M.FEATURES:
        z = np.load(M.run_file(c["search"], c["model"], c["setting"], n, 1))
        assert (z["price"] == d.price_vnd.to_numpy()[b]).all()
        print(n, "features | largest relative difference to the saved predictions:", np.abs(I.predict(bundle, d.iloc[b], n) / z[str(c["trees"])] - 1).max())


def main(which, step):
    c = config(which)
    os.makedirs(path(which, ""), exist_ok=True)
    if step == "rehearse":
        return rehearse(c)
    if step == "train":
        return pd.to_pickle(train(P.load_development(), c), path(which, "model.pkl"))
    if os.path.exists(path(which, "test_predictions.csv")):
        return print("already evaluated:", path(which, "test_predictions.csv"))
    from split import TEST, read_text, typed
    bundle, t = I.load(path(which, "model.pkl")), typed(read_text(TEST))
    X = I.add_price_free_features(t.drop(columns="price_vnd"))
    out = t[["record_id", "price_vnd"]].assign(median_predictor=bundle["median_price_vnd"], **{str(n): I.predict(bundle, X, n) for n in M.FEATURES})
    out["street_house_group_count"] = I.model_input(bundle, X)["street_house_group_count"]
    out.to_csv(path(which, "test_predictions.csv"), index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
