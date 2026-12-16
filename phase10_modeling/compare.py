"""Phase 10: comparison of the models and feature sets, and the two models that were evaluated on the Holdout Test (no training).

Run from the repository folder after grid_search.py and random_search.py:  python phase10_modeling/compare.py
-> tables/model_comparison.csv, feature_group_changes.csv, first_model.json, final_model.json, figures/fig_10_1, fig_10_2
Rule, fixed before the searches: the lowest mean MdAPE of the five outer folds.
"""
import json
import os

import matplotlib.pyplot as plt
import pandas as pd

import models as M
from grid_search import settings

STAGES = ("default settings", "grid search", "random search")
QUESTIONS = (("RQ2: area-level price features", 28, 32), ("RQ3: geographic features", 32, 36))


def read(name):
    return pd.read_csv(os.path.join(M.TABLES, name), dtype={"setting": str})


def stages():
    """The chosen setting of each library and feature set, by fold"""
    runs, t = read("grid_search_by_fold.csv"), read("grid_search.csv")
    keys = ["model", "features", "setting", "trees"]
    best = t.loc[t[t.in_grid].groupby(["model", "features"], sort=False).MdAPE.idxmin()]
    chosen = {"default settings": runs.merge(t.loc[t.library_default, keys], on=keys), "grid search": runs.merge(best[keys], on=keys),
              "random search": read("random_search_feature_sets_by_fold.csv")}
    return pd.concat([x.assign(stage=s) for s, x in chosen.items()], ignore_index=True)


def feature_group_changes(by_fold):
    """Change of the MdAPE in every fold when a feature group is added"""
    w = by_fold.pivot(index=["stage", "model", "fold"], columns="features", values="MdAPE")
    rows = []
    for stage in STAGES:
        for question, a, b in QUESTIONS:
            for m in M.MODELS:
                x = (w[b] - w[a]).loc[stage, m]
                rows.append({"stage": stage, "question": question, "model": m, "mean_change": x.mean(), "SD_of_change": x.std(ddof=1),
                             "folds_with_lower_MdAPE": int((x < 0).sum()), **{f"fold_{k}": v for k, v in x.items()}})
    return pd.DataFrame(rows)


def figures(by_fold, changes, median):
    M.style()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for a, stage in zip(ax, STAGES):
        for i, n in enumerate(M.FEATURES):
            for j, m in enumerate(M.MODELS):
                v = by_fold[(by_fold.stage == stage) & (by_fold.model == m) & (by_fold.features == n)].MdAPE
                x = j + (i - 1) * .3
                a.scatter([x] * 5, v, s=14, color=M.COLOR[n], alpha=.45, linewidth=0)
                a.plot([x - .09, x + .09], [v.mean()] * 2, color=M.COLOR[n], lw=3, label=M.SHORT[n] if j == 0 else None)
                a.text(x, v.max() + .12, f"{v.mean():.2f}", ha="center", fontsize=7, color="#333")
        a.set_xticks(range(3), [M.LABEL[m] for m in M.MODELS]); a.set_title(stage.capitalize()); a.grid(axis="x", visible=False)
    ax[0].set_ylabel("MdAPE (%)"); ax[2].legend(frameon=False, fontsize=8)
    fig.text(.5, -.03, f"Line: mean of the five outer folds. Dots: folds. The axis does not start at 0. Median predictor: {median:.1f} %.", ha="center", fontsize=8.5, color="#555")
    M.save(fig, "fig_10_1_model_comparison")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for a, (q, _, _) in zip(ax, QUESTIONS):
        for s, (stage, color) in enumerate(zip(STAGES, ("#8a8a85", "#257de0", "#f47230"))):
            t = changes[(changes.question == q) & (changes.stage == stage)].set_index("model")
            for j, m in enumerate(M.MODELS):
                x = j + (s - 1) * .25
                a.scatter([x] * 5, t.loc[m, [f"fold_{k}" for k in M.FOLDS]], s=18, color=color, alpha=.5, linewidth=0)
                a.plot([x - .08, x + .08], [t.loc[m, "mean_change"]] * 2, color=color, lw=3, label=stage if j == 0 else None)
        a.axhline(0, color="#333", lw=1); a.set_xticks(range(3), [M.LABEL[m] for m in M.MODELS]); a.set_title(q, fontsize=10); a.grid(axis="x", visible=False)
    ax[0].set_ylabel("change of MdAPE (points)"); ax[1].legend(frameon=False, fontsize=8)
    fig.text(.5, -.04, "Below 0: the added features lower the error. Line: mean. Dots: the five outer folds.", ha="center", fontsize=8.5, color="#555")
    M.save(fig, "fig_10_2_feature_groups")


def main():
    by_fold = stages()
    median = read("median_predictor_by_fold.csv")
    t = M.summary(by_fold, ["stage", "model", "features", "setting", "trees"])
    pd.concat([M.summary(median, ["model"]).assign(stage="reference"), t])[["stage", "model", "features", "setting", "trees", *M.METRICS, *[m + " SD" for m in M.METRICS]]
              ].astype({"features": "Int64", "trees": "Int64"}).to_csv(os.path.join(M.TABLES, "model_comparison.csv"), index=False)
    changes = feature_group_changes(by_fold)
    changes.to_csv(os.path.join(M.TABLES, "feature_group_changes.csv"), index=False)
    figures(by_fold, changes, median.MdAPE.mean())

    parameters = by_fold.drop_duplicates(["model", "setting"]).set_index(["model", "setting"]).parameters
    for name, part in (("first_model", ("default settings", "grid search")), ("final_model", ("random search",))):
        b = t[t.stage.isin(part)].sort_values("MdAPE", kind="stable").iloc[0]
        p = json.loads(parameters[b.model, b.setting]) if name == "final_model" else settings(b.model)[b.setting]
        with open(os.path.join(M.TABLES, name + ".json"), "w") as f:
            json.dump({"model": b.model, "features": int(b.features), "search": "grid_search" if name == "first_model" else "random_search", "setting": b.setting,
                       "parameters": p, "trees": int(b.trees)}, f, indent=1)
    print(t[["stage", "model", "features", "setting", "trees", *M.METRICS]].round(3).to_string())
    print(changes.round(3).to_string())


if __name__ == "__main__":
    main()
