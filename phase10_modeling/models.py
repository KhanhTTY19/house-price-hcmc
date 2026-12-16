"""Shared by the programs of Phase 10: folds, the three libraries, saved runs, metrics and figure style."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "phase9_feature_selection"))
from final_features import FINAL_FEATURE_SETS  # noqa: E402  (also makes phase7 and phase8 importable)
import prepare as P  # noqa: E402

OUT, TABLES, FIGURES = (os.path.join(HERE, f) for f in ("out", "tables", "figures"))
SEED, FOLDS = 42, range(1, 6)
MODELS = ("lightgbm", "xgboost", "catboost")
FEATURES = {len(columns): columns for columns in FINAL_FEATURE_SETS.values()}             # 28, 32 and 36 features
NAME = {len(columns): name for name, columns in FINAL_FEATURE_SETS.items()}
METRICS = ["MdAPE", "MAPE", "MAE", "RMSE", "R2"]

LABEL = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost"}
SHORT = {28: "Baseline (28)", 32: "+ Area-level Price (32)", 36: "+ Geographic (36)"}
COLOR = {28: "#8a8a85", 32: "#257de0", 36: "#f47230"}


def build(model, params, trees, threads):
    """Everything that is not in params stays at the default of the library."""
    if model == "lightgbm":
        return LGBMRegressor(n_estimators=trees, random_state=SEED, n_jobs=threads, verbose=-1, **params)
    if model == "xgboost":
        return XGBRegressor(n_estimators=trees, random_state=SEED, n_jobs=threads, enable_categorical=True, tree_method="hist", **params)
    return CatBoostRegressor(iterations=trees, random_seed=SEED, thread_count=threads, verbose=0, allow_writing_files=False, **params)


def fit(model, params, trees, X, y, threads=2):
    m = build(model, params, trees, threads)
    return m.fit(X, y, cat_features=[c for c in X if c in P.CATEGORICAL]) if model == "catboost" else m.fit(X, y)


def predict(model, fitted, X, trees):
    """Prediction in VND with the first trees of the model"""
    part = {"lightgbm": {"num_iteration": trees}, "xgboost": {"iteration_range": (0, trees)}, "catboost": {"ntree_end": trees}}[model]
    return P.to_vnd(fitted.predict(X, **part))


def metrics(price, predicted):
    """On the price in VND; MAE and RMSE in billion VND"""
    e = predicted - price
    ape = np.abs(e) / price * 100
    return {"MdAPE": np.median(ape), "MAPE": ape.mean(), "MAE": np.abs(e).mean() / 1e9, "RMSE": np.sqrt((e ** 2).mean()) / 1e9,
            "R2": 1 - (e ** 2).sum() / ((price - price.mean()) ** 2).sum()}


def summary(by_fold, keys):
    """Mean and SD of the five outer folds"""
    g = by_fold.groupby(keys, sort=False)[METRICS]
    return g.mean().join(g.std(ddof=1).add_suffix(" SD")).reset_index()


def fold(k):
    """-> features of the training part, features of the held-out part, price of both"""
    return pd.read_pickle(os.path.join(OUT, f"fold_{k}.pkl"))


def prepare_folds():
    """All features of the five outer folds, with the area prices made once for every model, feature set and setting"""
    d = P.load_development()

    def one(k, a, b):
        path = os.path.join(OUT, f"fold_{k}.pkl")
        if not os.path.exists(path):
            pd.to_pickle((*P.fold_features(d.iloc[a], d.iloc[b]), d.price_vnd.iloc[a], d.price_vnd.iloc[b]), path)
    os.makedirs(OUT, exist_ok=True)
    Parallel(n_jobs=5)(delayed(one)(k, a, b) for k, (a, b) in enumerate(P.group_folds(d), 1))


def run_file(search, model, setting, n, k):
    return os.path.join(OUT, search, f"{model}__{setting}__{n}__fold{k}.npz")


def run(search, model, setting, params, trees, n, k):
    """One setting, feature set and fold: the held-out predictions for every number of trees are saved, so an interrupted search
    can continue.  -> one row of metrics per number of trees"""
    path = run_file(search, model, setting, n, k)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        F, H, price, held = fold(k)
        X, V = P.for_model(model, F[FEATURES[n]], H[FEATURES[n]])
        m = fit(model, params, max(trees), X, P.to_log(price))
        np.savez(path + ".part.npz", price=held.to_numpy(), **{str(t): predict(model, m, V, t) for t in trees})
        os.replace(path + ".part.npz", path)
    z = np.load(path)
    return [{"model": model, "setting": setting, "features": n, "trees": t, "fold": k, **metrics(z["price"], z[str(t)])} for t in trees]


def run_all(search, todo, jobs):
    """todo: (model, setting, params, trees, features, fold)"""
    return pd.DataFrame([row for rows in Parallel(n_jobs=jobs, batch_size=1, verbose=5)(delayed(run)(search, *t) for t in todo) for row in rows])


def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e6e6e2", "grid.linewidth": .7})


def save(fig, name):
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{e}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
