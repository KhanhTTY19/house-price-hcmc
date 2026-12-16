"""Phase 10: tables and figures of both Holdout Test evaluations from the saved predictions (no training).

Run from the repository folder after final_model.py (first and final):  python phase10_modeling/holdout.py
-> tables/holdout_results.csv, holdout_feature_group_changes.csv, holdout_within.csv, holdout_error_analysis.csv, figures/fig_10_5, fig_10_6
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

import models as M
from compare import QUESTIONS
from errors import error_table, within
from final_model import config, path
from split import TEST, read_text, typed

STAGE = {"first": "grid search", "final": "random search"}


def figures(results, r, n):
    M.style()
    t = results[results.final_model == "final"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": .25})
    for a, m in zip(ax, ("MdAPE", "MAPE")):
        for i, f in enumerate(M.FEATURES):
            c, h = (t[(t.features == f) & t.evaluation.str.startswith(e)].iloc[0] for e in ("Development", "Holdout"))
            a.bar(i - .2, c[m], .36, yerr=c[m + " SD"], color=M.COLOR[f], alpha=.45, error_kw={"lw": 1, "ecolor": "#555"}, capsize=3)
            a.bar(i + .2, h[m], .36, color=M.COLOR[f])
            a.text(i - .2, c[m] + c[m + " SD"] + .25, f"{c[m]:.2f}", ha="center", fontsize=9); a.text(i + .2, h[m] + .25, f"{h[m]:.2f}", ha="center", fontsize=9, fontweight="bold")
        a.set_xticks(range(3), [s.replace(" (", "\n(") for s in M.SHORT.values()], fontsize=9); a.set_ylabel(m + " (%)"); a.grid(axis="x", visible=False)
    fig.text(.5, -.07, f"Final LightGBM. Light bars: Development, mean and SD of 5 outer folds. Dark bars: Holdout Test ({len(r):,} listings).", ha="center", fontsize=8.5, color="#555")
    M.save(fig, "fig_10_5_holdout_vs_cv")
    fig, a = plt.subplots(figsize=(5.6, 5.2))
    x, y = r.price_vnd / 1e9, r[str(n)] / 1e9
    lim = [min(x.min(), y.min()) * .9, max(x.max(), y.max()) * 1.1]
    h = a.hexbin(x, y, xscale="log", yscale="log", gridsize=55, cmap="Blues", bins="log", mincnt=1, linewidths=0)
    a.plot(lim, lim, color="#b45309", lw=1.2, label="predicted = asked"); a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("asking price (billion VND, log scale)"); a.set_ylabel("predicted price (billion VND, log scale)"); a.legend(frameon=False, loc="upper left")
    fig.colorbar(h, ax=a, label="listings"); M.save(fig, "fig_10_6_holdout_predicted_vs_asked")


def main():
    t = typed(read_text(TEST))
    price = t.price_vnd.to_numpy()
    cv = pd.read_csv(os.path.join(M.TABLES, "model_comparison.csv"))
    cv_changes = pd.read_csv(os.path.join(M.TABLES, "feature_group_changes.csv")).set_index(["stage", "model", "question"])
    results = [cv[cv.stage == "reference"].assign(evaluation="Development, mean of 5 outer folds")]
    changes, shares = [], []
    for which, stage in STAGE.items():
        c, r = config(which), pd.read_csv(path(which, "test_predictions.csv"))
        assert (t.record_id == r.record_id).all() and len(r) == 3829 and r[[str(n) for n in M.FEATURES]].notna().all().all()
        if which == "first":
            results.append(pd.DataFrame([{"evaluation": "Holdout Test", "model": "median predictor", **M.metrics(price, r.median_predictor.to_numpy())}]))
        x = cv[(cv.stage == stage) & (cv.model == c["model"])]
        assert (x.setting == c["setting"]).all()                       # the same setting for the three feature sets
        test = pd.DataFrame([{"features": n, **M.metrics(price, r[str(n)].to_numpy())} for n in M.FEATURES])
        results += [x.assign(evaluation="Development, mean of 5 outer folds", final_model=which), test.assign(evaluation="Holdout Test", model=c["model"], final_model=which)]
        h = test.set_index("features")
        for question, a, b in QUESTIONS:
            q = cv_changes.loc[(stage, c["model"], question)]
            changes.append({"final_model": which, "question": question, "cv_change_MdAPE": q.mean_change, "cv_SD": q.SD_of_change, "cv_folds_lower": q.folds_with_lower_MdAPE,
                            **{f"test_change_{m}": h[m][b] - h[m][a] for m in M.METRICS}})
        shares.append({"final_model": which, **within(r[str(c["features"])], r.price_vnd)})
    results = pd.concat(results)[["evaluation", "final_model", "model", "features", *M.METRICS, *[m + " SD" for m in M.METRICS]]]
    results.astype({"features": "Int64"}).to_csv(os.path.join(M.TABLES, "holdout_results.csv"), index=False)
    pd.DataFrame(changes).to_csv(os.path.join(M.TABLES, "holdout_feature_group_changes.csv"), index=False)
    pd.DataFrame(shares).to_csv(os.path.join(M.TABLES, "holdout_within.csv"), index=False)
    e = error_table(t, r[str(c["features"])], r.street_house_group_count)          # final model
    e = e[e.subject != "district"]                                     # several districts have fewer than five Test listings
    e.round(3).to_csv(os.path.join(M.TABLES, "holdout_error_analysis.csv"), index=False)
    figures(results, r, c["features"])
    print(results.round(3).to_string()); print(pd.DataFrame(changes).round(3).T.to_string()); print(pd.DataFrame(shares).round(1)); print(e.round(2).to_string())


if __name__ == "__main__":
    main()
