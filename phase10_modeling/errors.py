"""Phase 10: errors of the final model by group of listings, from its saved held-out predictions on Development (no training).

Run from the repository folder after compare.py:  python phase10_modeling/errors.py     -> tables/error_analysis.csv, figures/fig_10_4
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import models as M
from final_model import config
from models import P

COLUMNS = ["subject", "group", "listings", "median_price_bn", "MdAPE", "MAPE", "median_signed_error", "predicted_too_high_pct"]


def groups(d, count):
    """count = reference house groups on the street of each listing"""
    marked = lambda flag: np.where(flag, "marked", "not marked")
    return {"all": pd.Series("all listings", index=d.index),
            "price quartile": pd.qcut(d.price_vnd, 4, labels=["1 (lowest)", "2", "3", "4 (highest)"]),
            "house type": d.house_type_std.map({"Nhà hẻm": "alley house", "Nhà mặt tiền": "street-front house", "Biệt thự/Nhà liền kề": "villa / row house"}),
            "source": d.source,
            "reference houses on the street": pd.Series(np.select([count.isna(), count == 0, count == 1], ["street not known", "0", "1"], "2 or more"), index=d.index),
            "price marked not valid by the site": pd.Series(marked(d.price_flag_site_invalid.eq(True).fillna(False)), index=d.index),
            "scope_review": pd.Series(marked(d.scope_review.notna()), index=d.index),
            "district": d.district_old_ref}


def error_table(d, p, count):
    """One row per group of listings; p = predicted price"""
    signed = (p / d.price_vnd - 1) * 100
    rows = []
    for subject, g in groups(d, count).items():
        for name, s in signed.groupby(g, observed=True):
            rows.append((subject, name, len(s), d.price_vnd[s.index].median() / 1e9, s.abs().median(), s.abs().mean(), s.median(), (s > 0).mean() * 100))
    return pd.DataFrame(rows, columns=COLUMNS)


def within(p, price):
    """Share of the listings (%) with an error of at most 10, 20 and 50 %"""
    ape = (p / price - 1).abs() * 100
    return {f"within_{x}_pct": (ape <= x).mean() * 100 for x in (10, 20, 50)}


def main():
    d, c = P.load_development(), config("final")
    p = pd.Series(np.nan, index=d.index)
    for k, (_, b) in zip(M.FOLDS, P.group_folds(d)):
        z = np.load(M.run_file(c["search"], c["model"], c["setting"], c["features"], k))
        assert (z["price"] == d.price_vnd.to_numpy()[b]).all()
        p.iloc[b] = z[str(c["trees"])]
    t = error_table(d, p, pd.concat([M.fold(k)[1]["street_house_group_count"] for k in M.FOLDS]).loc[d.index])
    t.round(3).to_csv(os.path.join(M.TABLES, "error_analysis.csv"), index=False)
    print(t.round(2).to_string(), "\n", within(p, d.price_vnd))

    M.style()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"wspace": .3})
    q = t[t.subject == "price quartile"]
    for a, col, title in ((ax[0], "MdAPE", "Size of the error: MdAPE (%)"), (ax[1], "median_signed_error", "Direction: median of (predicted / asked − 1), %")):
        a.bar(q.group.astype(str), q[col], color="#257de0", width=.55)
        for j, v in enumerate(q[col]):
            a.annotate(f"{v:.1f}", (j, v), xytext=(0, 3 if v >= 0 else -4), textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
        a.axhline(0, color="#333", lw=.8); a.margins(y=.15); a.set_title(title, fontsize=10); a.set_xlabel("quartile of the asking price"); a.grid(axis="x", visible=False)
    M.save(fig, "fig_10_4_error_by_price")


if __name__ == "__main__":
    main()
