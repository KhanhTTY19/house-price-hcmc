"""Phase 10, first search: library defaults and a small grid, on the five outer folds and the three feature sets.

Run from the repository folder:  python phase10_modeling/grid_search.py [JOBS]
-> tables/median_predictor_by_fold.csv, grid_search_by_fold.csv, grid_search.csv
"""
import os
import sys

import numpy as np
import pandas as pd

import models as M

SIZE = {"lightgbm": "num_leaves", "xgboost": "max_depth", "catboost": "depth"}
GRID = {"lightgbm": (31, 127), "xgboost": (4, 8), "catboost": (4, 8)}
LEARNING_RATES, TREES = (0.03, 0.1), (100, 500, 1000)
DEFAULT_TREES = {"lightgbm": 100, "xgboost": 100, "catboost": 1000}


def settings(model):
    """name -> parameters.  LightGBM's default (31 leaves, learning rate 0.1) is already in the grid."""
    grid = {f"{SIZE[model]}={s}, learning_rate={lr}": {SIZE[model]: s, "learning_rate": lr} for s in GRID[model] for lr in LEARNING_RATES}
    return grid if model == "lightgbm" else {"default": {}, **grid}


def default_name(model):
    return "num_leaves=31, learning_rate=0.1" if model == "lightgbm" else "default"


def main():
    M.prepare_folds()
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    runs = M.run_all("grid_search", [(m, s, p, TREES, n, k) for m in M.MODELS for n in M.FEATURES for s, p in settings(m).items() for k in M.FOLDS], jobs)
    runs.to_csv(os.path.join(M.TABLES, "grid_search_by_fold.csv"), index=False)
    t = M.summary(runs, ["model", "features", "setting", "trees"])
    t.insert(4, "library_default", [s == default_name(m) and n == DEFAULT_TREES[m] for m, s, n in zip(t.model, t.setting, t.trees)])
    t.insert(5, "in_grid", t.setting != "default")
    t.to_csv(os.path.join(M.TABLES, "grid_search.csv"), index=False)

    prices = [M.fold(k)[2:] for k in M.FOLDS]                          # median predictor: always the median price of the training part
    pd.DataFrame([{"model": "median predictor", "fold": k, **M.metrics(held.to_numpy(), np.full(len(held), np.median(train)))}
                  for k, (train, held) in zip(M.FOLDS, prices)]).to_csv(os.path.join(M.TABLES, "median_predictor_by_fold.csv"), index=False)
    print(t[t.library_default].round(3).to_string())
    print(t.loc[t[t.in_grid].groupby(["model", "features"]).MdAPE.idxmin()].round(3).to_string())


if __name__ == "__main__":
    main()
