"""Phase 10: permutation importance (increase of the MAPE, as in Phase 9) of the final model, per feature and per group.

The model is trained again on the five outer folds.  Run from the repository folder after compare.py:  python phase10_modeling/importance.py
-> tables/importance.csv, figures/fig_10_3
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import models as M
from final_model import config
from models import P

REPEATS = 5
GROUPS = {"Location": ["district_old_ref", "ward_new_code", "street_key", *P.AREA_PRICES, *P.GEOGRAPHIC],
          "Land": ["land_area_m2", "width_m", "length_m"],
          "Building size": ["floors", "floor_area_m2", "bedrooms", "toilets"],
          "Type, legal status and condition": ["house_type_std", "legal_status", "completion_cert", "condition", "furnishing"],
          "Plot and access": ["plot_shape", "direction", "road_width_m", "dist_to_frontage_m", "car_access", "wide_access", "corner_or_two_fronts", "alley_through"],
          "Amenities": ["has_elevator", "has_rooftop", "has_mezzanine", "car_parking_in_house"]}


def shuffled(V, columns, order, recalculate):
    """The same order for all columns of a group, so their values stay together.  The estimated floor area follows land area and floors."""
    S = V.copy()
    for c in columns:
        S[c] = V[c].iloc[order].set_axis(V.index)
    if recalculate and {"land_area_m2", "floors"} & set(columns):
        S["estimated_floor_area_m2"] = S["land_area_m2"] * S["floors"]
    return S


def one_fold(c, k):
    F, H, y, price = M.fold(k)
    cols = M.FEATURES[c["features"]]
    X, V = P.for_model(c["model"], F[cols], H[cols])
    m = M.fit(c["model"], c["parameters"], c["trees"], X, P.to_log(y), threads=6)
    saved = np.load(M.run_file(c["search"], c["model"], c["setting"], c["features"], k))[str(c["trees"])]
    assert np.allclose(M.predict(c["model"], m, V, c["trees"]), saved, rtol=1e-6), "not the model of the search"
    mape = lambda t: (np.abs(M.predict(c["model"], m, t, c["trees"]) / price.to_numpy() - 1) * 100).mean()
    base, rows = mape(V), []
    items = [("feature", f, [f], False) for f in cols] + [("group", g, [f for f in fs if f in cols], True) for g, fs in GROUPS.items()]
    for i, (kind, name, columns, recalculate) in enumerate(items):
        for r in range(REPEATS):
            order = np.random.default_rng([M.SEED, k, i, r]).permutation(len(V))
            rows.append((kind, name, k, r + 1, mape(shuffled(V, columns, order, recalculate)) - base))
    return rows


def figure(t):
    M.style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.1], "wspace": .8})
    for a, (kind, title) in zip(ax, (("group", "Groups shuffled together"), ("feature", "Single features (15 highest)"))):
        x = t.loc[kind].head(15)[::-1]
        a.barh(x.index, x["mean"], color="#257de0", height=.6)
        for j, v in enumerate(x["mean"]):
            a.text(v, j, f" {v:.1f}", va="center", fontsize=8, color="#333")
        a.set_title(title, fontsize=10); a.set_xlabel("increase of MAPE (points)"); a.grid(axis="y", visible=False)
    M.save(fig, "fig_10_3_importance")


def main():
    c = config("final")
    cols = M.FEATURES[c["features"]]
    assert sorted(x for g in GROUPS.values() for x in g if x in cols) == sorted(set(cols) - {"estimated_floor_area_m2"})
    rows = [r for fold in Parallel(n_jobs=5)(delayed(one_fold)(c, k) for k in M.FOLDS) for r in fold]
    t = pd.DataFrame(rows, columns=["kind", "name", "fold", "repeat", "MAPE_increase"]).groupby(["kind", "name", "fold"]).MAPE_increase.mean().unstack()
    t.columns = [f"fold_{k}" for k in t]
    t.insert(0, "SD", t.std(axis=1, ddof=1)); t.insert(0, "mean", t.drop(columns="SD").mean(axis=1))
    t = t.sort_values(["kind", "mean"], ascending=[True, False])
    t.to_csv(os.path.join(M.TABLES, "importance.csv"))
    figure(t)
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
