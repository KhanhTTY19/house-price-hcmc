"""Run the target encoding on the five outer folds of Development, save the estimates and check it for leakage.  No price model is trained.

Run from the repository folder:  python phase7_feature_engineering/check_area_prices.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "phase4_splitting"))
from area_prices import AREAS, COUNT, features  # noqa: E402
from folds import group_folds  # noqa: E402
from split import read_development  # noqa: E402


def main():
    d = read_development()
    log, results = [], []
    for k, (a, b) in enumerate(group_folds(d), 1):
        train, held = d.iloc[a], d.iloc[b]
        ft, fh, e = features(train, held)
        log.append(e.assign(outer_fold=k))
        inner = list(group_folds(train))
        disjoint = not set(train.house_group_id) & set(held.house_group_id) and all(
            not set(train.house_group_id.iloc[x]) & set(train.house_group_id.iloc[y]) for x, y in inner)
        # recount the reference houses of every training listing from the other inner folds only
        count = pd.concat([train.iloc[y].street_key.map(train.iloc[x].groupby("street_key").house_group_id.nunique()) for x, y in inner]).loc[train.index]
        counted = count.fillna(0).where(train.street_key.notna()).equals(ft[COUNT].rename("street_key"))
        own_same = others_change = "not repeated"
        if k == 1:
            # other prices in one inner fold must not change the features of that fold, but must change those of the others
            fold = inner[0][1]
            changed = train.copy()
            changed.loc[train.index[fold], "price_vnd"] *= np.random.default_rng(0).uniform(0.5, 2, len(fold))
            f2, h2, _ = features(changed, held)
            others = ft.index.difference(train.index[fold])
            own_same = ft.loc[train.index[fold]].equals(f2.loc[train.index[fold]])
            others_change = not ft.loc[others].equals(f2.loc[others]) and not fh.equals(h2)
        missing_ok = all(f[n].isna().equals(s[c].isna()) for f, s in ((ft, train), (fh, held)) for n, c in AREAS.items())
        results.append({"outer_fold": k, "training_listings": len(train), "held_out_listings": len(held), "no shared house group (outer and inner)": disjoint,
                        "reference houses recounted": counted, "own fold's prices have no effect": own_same, "other folds' prices have an effect": others_change,
                        "missing only where the area name is missing": missing_ok,
                        "training listings with a street but no reference house": int(ft[COUNT].eq(0).sum()), "held-out listings with a street but no reference house": int(fh[COUNT].eq(0).sum())})
        print(results[-1], flush=True)
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    log = pd.concat(log)
    log[["outer_fold", "inner_fold"] + [c for c in log if c not in ("outer_fold", "inner_fold")]].round(5).to_csv(os.path.join(HERE, "tables", "target_encoding_estimates.csv"), index=False)
    pd.DataFrame(results).to_csv(os.path.join(HERE, "tables", "target_encoding_checks.csv"), index=False)


if __name__ == "__main__":
    main()
