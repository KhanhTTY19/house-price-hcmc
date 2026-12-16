"""Phase 9: permutation importance of the 31 Baseline features on the five shared outer folds, then one confirmation run.

Run from the repository folder:  python phase9_feature_selection/select_features.py
"""
import os
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "phase8_encoding"))
import prepare as P  # noqa: E402

REPEATS, SEED = 5, 42                                              # 5 repeats: default of scikit-learn
JOBS, THREADS = 5, 3                                               # models at the same time, threads per model
TABLES = os.path.join(HERE, "tables")


def train(name, X, y):
    """Default settings of each library; nothing is tuned."""
    if name == "catboost":
        return CatBoostRegressor(random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=THREADS).fit(X, y, cat_features=[c for c in X if c in P.CATEGORICAL])
    model = LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=THREADS) if name == "lightgbm" else XGBRegressor(random_state=SEED, n_jobs=THREADS, enable_categorical=True, tree_method="hist")
    return model.fit(X, y)


def errors(model, X, price):
    """MAPE and MdAPE (%) on the price in VND"""
    e = np.abs(P.to_vnd(model.predict(X)) / price.to_numpy() - 1) * 100
    return e.mean(), np.median(e)


def one(d, features, importance, k, a, b, name):
    """Train one model on one outer fold; with importance: shuffle each feature of the held-out part."""
    X, V = P.for_model(name, d[features].iloc[a], d[features].iloc[b])
    price = d.price_vnd.iloc[b]
    model = train(name, X, P.to_log(d.price_vnd.iloc[a]))
    mape, mdape = errors(model, V, price)
    drops = []
    for j, c in enumerate(features if importance else []):
        for r in range(REPEATS):                                   # the same shuffles for the three models
            order = np.random.default_rng([SEED, k, j, r]).permutation(len(V))
            S = V.copy()
            S[c] = V[c].iloc[order].set_axis(V.index)
            drops.append((k, name, c, r + 1, errors(model, S, price)[0] - mape))
    return (k, name, len(features), mape, mdape), drops


def run(d, features, importance):
    done = Parallel(n_jobs=JOBS)(delayed(one)(d, features, importance, k, a, b, name)
                                 for k, (a, b) in enumerate(P.group_folds(d), 1) for name in ("catboost", "xgboost", "lightgbm"))
    return (pd.DataFrame([s for s, _ in done], columns=["outer_fold", "model", "features", "MAPE", "MdAPE"]),
            pd.DataFrame([x for _, drops in done for x in drops], columns=["outer_fold", "model", "feature", "repeat", "MAPE_increase"]))


def main():
    d = P.load_development()
    before, drops = run(d, P.BASELINE, importance=True)
    by_fold = drops.groupby(["feature", "model", "outer_fold"]).MAPE_increase.mean()
    by_fold.unstack(["model", "outer_fold"]).loc[P.BASELINE].to_csv(os.path.join(TABLES, "permutation_importance_by_fold.csv"))
    mean = by_fold.groupby(level=["feature", "model"]).mean().unstack("model")[["lightgbm", "xgboost", "catboost"]]
    candidates = [c for c in P.BASELINE if (mean.loc[c] <= 0).all()]
    print("candidates for removal:", candidates, flush=True)

    removed = []
    if candidates:
        after, _ = run(d, [c for c in P.BASELINE if c not in candidates], importance=False)
        both = pd.concat([before.assign(run="31 features"), after.assign(run="without the candidates")])
        both.to_csv(os.path.join(TABLES, "confirmation_by_fold.csv"), index=False)
        m = both.groupby(["model", "run"])[["MAPE", "MdAPE"]].mean().unstack("run")
        change = pd.DataFrame({e: m[e]["without the candidates"] - m[e]["31 features"] for e in ("MAPE", "MdAPE")})
        m.columns = [f"{e}, {r}" for e, r in m.columns]
        m.join(change.add_suffix(" change")).to_csv(os.path.join(TABLES, "confirmation.csv"))
        print(m.join(change.add_suffix(" change")).T.to_string())
        removed = candidates if (change <= 0).all().all() else []
    else:
        before.to_csv(os.path.join(TABLES, "scores_by_fold.csv"), index=False)
    out = mean.assign(candidate_for_removal=mean.index.isin(candidates), selected=~mean.index.isin(removed)).loc[P.BASELINE]
    out.to_csv(os.path.join(TABLES, "baseline_features.csv"))
    print(out.round(3).to_string(), "\nselected:", int(out.selected.sum()))


if __name__ == "__main__":
    main()
