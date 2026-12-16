"""Technical checks of Phase 8 on the first outer fold and on small examples -> tables/.  No accuracy is calculated.

Run from the repository folder:  python phase8_encoding/check.py
"""
import os

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

import prepare as P

HERE = os.path.dirname(os.path.abspath(__file__))


def models(trees):
    """Small models for compatibility only."""
    return {"lightgbm": LGBMRegressor(n_estimators=trees, verbose=-1, n_jobs=4, random_state=0),
            "xgboost": XGBRegressor(n_estimators=trees, enable_categorical=True, tree_method="hist", n_jobs=4, random_state=0),
            "catboost": CatBoostRegressor(iterations=trees, verbose=0, thread_count=4, random_seed=0, allow_writing_files=False)}


def fit(name, model, X, y):
    return model.fit(X, y, cat_features=[c for c in X if c in P.CATEGORICAL]) if name == "catboost" else model.fit(X, y)


def main():
    rows = []
    add = lambda check, passed, value="": rows.append((check, bool(passed), value))
    d = P.load_development()
    original = P.read_development()
    add("join by record_id: same listings, order and prices as development.csv", d.record_id.equals(original.record_id) and d.price_vnd.equals(original.price_vnd), len(d))
    sizes = [len(v) for v in P.FEATURE_SETS.values()]
    full = list(P.FEATURE_SETS.values())[-1]
    add("feature sets have 31, 35 and 39 different columns", sizes == [31, 35, 39] and len(set(full)) == 39, str(sizes))
    columns = pd.read_csv(os.path.join(HERE, "..", "phase3_integration", "data_dictionary.csv"))
    allowed = set(columns.column[columns.category.eq("candidate")])
    new = {"estimated_floor_area_m2", "street_latitude", "street_longitude", *P.AREA_PRICES}
    add("columns are exactly the 32 candidates and the 7 new features (no target, id or metadata)", set(full) == allowed | new)

    a, b = next(P.group_folds(d))
    train, held = d.iloc[a], d.iloc[b]
    F, H = P.fold_features(train, held)
    add("rows and order of the fold are kept", F.index.equals(train.index) and H.index.equals(held.index), f"{len(F)} / {len(H)}")
    add("no house group in both parts", not set(train.house_group_id) & set(held.house_group_id))
    y = P.to_log(train.price_vnd)
    add("exp(ln(price)) gives the price back (relative difference)", np.allclose(P.to_vnd(y), train.price_vnd, rtol=1e-12, atol=0), f"{(P.to_vnd(y) / train.price_vnd - 1).abs().max():.1e}")

    flags = [c for c in full if c in P.BOOLEAN]
    numbers = [c for c in full if c not in P.CATEGORICAL + P.BOOLEAN + P.DATETIME]
    for name, model in models(10).items():
        X, V = P.for_model(name, F[full], H[full])
        same = all(np.array_equal(p[c].to_numpy(float), q[c].to_numpy(float), equal_nan=True) for p, q in ((X, F), (V, H)) for c in numbers)
        add(f"{name}: numbers unchanged, missing kept", same)
        add(f"{name}: True = 1, False = 0, not stated = missing", all((p[c].eq(1).equals(q[c].eq(True).fillna(False).astype(bool))) and p[c].eq(0).equals(q[c].eq(False).fillna(False).astype(bool))
                                                                      and p[c].isna().equals(q[c].isna()) for p, q in ((X, F), (V, H)) for c in flags))
        if name == "catboost":
            ok = all((p[c].eq(P.NOT_STATED).equals(q[c].isna())) and p[c][q[c].notna()].eq(q[c][q[c].notna()]).all() for p, q in ((X, F), (V, H)) for c in P.CATEGORICAL)
            add(f"{name}: missing category is '{P.NOT_STATED}', all other names unchanged", ok)
        else:
            known = {c: set(F[c].dropna()) for c in P.CATEGORICAL}
            ok = all(list(X[c].cat.categories) == list(V[c].cat.categories) and set(X[c].cat.categories) == known[c]
                     and V[c].isna().equals(~H[c].isin(known[c])) and V[c].dropna().astype(str).eq(H[c][V[c].notna()]).all() for c in P.CATEGORICAL)
            add(f"{name}: categories come from the training part only and are the same in both parts; new ones are missing", ok,
                f"new streets: {(H.street_key.notna() & V.street_key.isna()).sum()} held-out listings")
        fit(name, model, X, y)
        p = model.predict(V)
        add(f"{name}: trains and predicts with all 39 features", len(p) == len(H) and np.isfinite(P.to_vnd(p)).all())
        order = np.random.default_rng(0).permutation(len(V))
        part = P.for_model(name, F[full], H[full].iloc[order[:50]])[1]
        add(f"{name}: same prediction for a listing in another order and a smaller table", np.allclose(model.predict(part), p[order[:50]], rtol=1e-6))

    # small example: can each model separate the states of a true/false attribute?  (y depends on this column only)
    n = 3000
    for label, values in (("True / False / not stated", [True, False, None]), ("True / not stated", [True, None])):
        s = pd.Series([values[i % len(values)] for i in range(n)], dtype="boolean")
        t = pd.DataFrame({"car_access": s})
        target = s.map({True: 3.0, False: 1.0}).astype(float).fillna(-2.0)
        for name, model in models(200).items():
            X, _ = P.for_model(name, t, t)
            p = fit(name, model, X, target).predict(X)
            add(f"{name}: example {label}: each state gets its own value", np.abs(p - target).max() < 0.5)
    # small example: a category that the training part does not have, and a missing one
    t = pd.DataFrame({"legal_status": ["a", "b", None] * 500})
    h = pd.DataFrame({"legal_status": ["a", "b", None, "new"]})
    for name, model in models(50).items():
        X, V = P.for_model(name, t, h)
        p = fit(name, model, X, pd.Series([1.0, 2.0, 6.0] * 500)).predict(V)
        value = "treated as a missing category" if np.isclose(p[2], p[3]) else "different from a missing category"
        add(f"{name}: example new category: prediction works", np.isfinite(p).all(), value)

    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    r = pd.DataFrame(rows, columns=["check", "passed", "value"])
    r.to_csv(os.path.join(HERE, "tables", "technical_checks.csv"), index=False)
    print(r.to_string())

    kinds = {c: k for k, cs in (("numerical", P.NUMERICAL + P.AREA_PRICES + P.GEOGRAPHIC), ("categorical", P.CATEGORICAL), ("boolean", P.BOOLEAN), ("datetime", P.DATETIME)) for c in cs}
    use = {"numerical": ("number, missing = NaN",) * 3, "boolean": ("True = 1, False = 0, not stated = NaN",) * 3, "datetime": ("days since 1970-01-01, missing = NaN",) * 3,
           "categorical": ("category of the training part; missing and new = NaN",) * 2 + (f"text; missing = '{P.NOT_STATED}'; new text is kept",)}
    part = {c: "Area-level Price Features" if c in P.AREA_PRICES else "Geographic Features" if c in P.GEOGRAPHIC else "Baseline" for c in full}
    allf = pd.concat([F, H])
    pd.DataFrame([(c, part[c], kinds[c], "Phase 7" if c in new else "listing attribute", allf[c].nunique() if kinds[c] in ("categorical", "boolean") else "", round(allf[c].isna().mean() * 100, 1), *use[kinds[c]])
                  for c in full], columns=["feature", "feature_set_part", "type", "origin", "different_values", "missing_pct", "lightgbm", "xgboost", "catboost"]
                 ).to_csv(os.path.join(HERE, "tables", "feature_types.csv"), index=False)


if __name__ == "__main__":
    main()
