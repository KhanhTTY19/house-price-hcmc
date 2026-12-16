"""Phase 10, second search: random settings in a wider space, same five outer folds (Development only).

1. Every setting is tried on the 28 Baseline features.  Rule: lowest mean MdAPE of the five folds.
2. The best setting of each library is kept unchanged and used with 28, 32 and 36 features, so a difference comes from the features only.
Run from the repository folder after grid_search.py:
    python phase10_modeling/random_search.py [JOBS]       -> tables/random_search.csv, random_search_feature_sets_by_fold.csv
    python phase10_modeling/random_search.py 36 [JOBS]    -> tables/random_search_36_features.csv (the same settings on the 36 features)
The 36-feature run was made first, with a time limit of three hours; the number of settings per library comes from it.
"""
import json
import os
import sys

import numpy as np

import models as M

TREES = (500, 1000, 2000, 3000)
SETTINGS = {"lightgbm": 46, "xgboost": 44, "catboost": 44}
SPACE = {
    "lightgbm": {"objective": ["regression", "regression_l1"], "num_leaves": [63, 127, 255, 511], "learning_rate": [.01, .02, .03, .05],
                 "min_child_samples": [5, 10, 20, 40], "colsample_bytree": [.5, .7, 1.0], "subsample": [.7, .85, 1.0], "subsample_freq": [1],
                 "reg_lambda": [0, 1, 5, 10], "cat_smooth": [5, 10, 30]},
    "xgboost": {"objective": ["reg:squarederror", "reg:absoluteerror"], "max_depth": [6, 8, 10, 12], "learning_rate": [.01, .02, .03, .05],
                "min_child_weight": [1, 3, 5, 10], "colsample_bytree": [.5, .7, 1.0], "subsample": [.7, .85, 1.0], "reg_lambda": [1, 5, 10]},
    "catboost": {"loss_function": ["RMSE", "MAE"], "depth": [6, 8, 10], "learning_rate": [.03, .05, .1], "l2_leaf_reg": [1, 3, 10],
                 "random_strength": [0, 1, 2], "bagging_temperature": [0, 1]},
}


def draw(model):
    """Different random settings; the same list in every run"""
    rng, seen, out = np.random.default_rng(M.SEED), set(), []
    while len(out) < SETTINGS[model]:
        s = {k: v[rng.integers(len(v))] for k, v in SPACE[model].items()}
        if (key := json.dumps(s)) not in seen:
            seen.add(key)
            out.append(s)
    return out


LISTS = {m: draw(m) for m in M.MODELS}


def search(n, jobs):
    """Every setting on one feature set -> table, best first"""
    r = M.run_all("random_search", [(m, f"{i:03d}", p, TREES, n, k) for m in M.MODELS for i, p in enumerate(LISTS[m]) for k in M.FOLDS], jobs)
    r["parameters"] = [json.dumps(LISTS[m][int(i)]) for m, i in zip(r.model, r.setting)]
    return M.summary(r, ["model", "setting", "features", "trees", "parameters"]).sort_values("MdAPE")


def main():
    n = 36 if sys.argv[1:2] == ["36"] else 28
    jobs = [int(a) for a in sys.argv[1:] if a != "36"]
    jobs = jobs[0] if jobs else 10
    t = search(n, jobs)
    t.to_csv(os.path.join(M.TABLES, "random_search.csv" if n == 28 else "random_search_36_features.csv"), index=False)
    best = t.groupby("model").head(1)
    print(best[["model", "setting", "trees", "MdAPE", "parameters"]].to_string(), flush=True)
    if n == 28:
        s = M.run_all("random_search", [(b.model, b.setting, json.loads(b.parameters), TREES, n, k) for b in best.itertuples() for n in M.FEATURES for k in M.FOLDS], jobs)
        s = s.merge(best[["model", "trees", "parameters"]], on=["model", "trees"])
        s.to_csv(os.path.join(M.TABLES, "random_search_feature_sets_by_fold.csv"), index=False)
        print(M.summary(s, ["model", "features"]).round(3).to_string())


if __name__ == "__main__":
    main()
