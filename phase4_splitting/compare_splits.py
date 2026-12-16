"""Phase 4: compare two scikit-learn group splits (Development 80 % / Test 20 %).  The price is not read.

Input:  phase3_integration/out/integrated.csv (5 columns)      Output: tables/*.csv
Run from the repository folder:  python phase4_splitting/compare_splits.py
"""
import os

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "..", "phase3_integration", "out", "integrated.csv")
TAB = os.path.join(HERE, "tables")
COLUMNS = ["record_id", "source", "house_group_id", "district_old_ref", "house_type_std"]


def splits(D):
    """Row positions (development, test) of the two methods."""
    g = D.house_group_id
    return {"random group": next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(D, groups=g)),
            "source-stratified group": next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(D, D.source, g))}


def main():
    os.makedirs(TAB, exist_ok=True)
    D = pd.read_csv(TABLE, usecols=COLUMNS, dtype=str, encoding="utf-8")
    group_sources = D.groupby("house_group_id").source.transform("nunique")
    summary, shares = [], []
    for method, (dev, test) in splits(D).items():
        part = {"all": D, "development": D.iloc[dev], "test": D.iloc[test]}
        a, b = part["development"], part["test"]
        for name, d in part.items():
            n = d.source.value_counts()
            summary.append({"method": method, "set": name, "listings": len(d), "listings_pct": 100 * len(d) / len(D), "groups": d.house_group_id.nunique(),
                            "groups_pct": 100 * d.house_group_id.nunique() / D.house_group_id.nunique(), "nhatot": n["nhatot"], "nhatot_pct": 100 * n["nhatot"] / len(d),
                            "alonhadat": n["alonhadat"], "alonhadat_pct": 100 * n["alonhadat"] / len(d),
                            "cross_source_groups": d.house_group_id[group_sources.loc[d.index].eq(2)].nunique(),
                            "shared_record_id": len(set(a.record_id) & set(b.record_id)), "shared_house_group_id": len(set(a.house_group_id) & set(b.house_group_id))})
        for column in ("district_old_ref", "house_type_std"):
            t = pd.DataFrame({name: d[column].fillna("(missing)").value_counts() for name, d in part.items()}).fillna(0).astype(int)
            for name in part:
                t[f"{name}_pct"] = 100 * t[name] / t[name].sum()
            t["test_minus_all_pp"] = t.test_pct - t.all_pct
            t["share_in_test_pct"] = 100 * t.test / t["all"]
            shares.append(t.rename_axis("value").reset_index().assign(method=method, column=column))
    summary, shares = pd.DataFrame(summary).round(2), pd.concat(shares).round(2)
    shares = shares[["column", "value", "method"] + [c for c in shares if c not in ("column", "value", "method")]]
    summary.to_csv(os.path.join(TAB, "split_comparison.csv"), index=False)
    for column, name in (("district_old_ref", "district_distribution.csv"), ("house_type_std", "house_type_distribution.csv")):
        shares[shares.column.eq(column)].drop(columns="column").to_csv(os.path.join(TAB, name), index=False)
    rows = []
    for (column, method), t in shares.groupby(["column", "method"], sort=False):
        gap = t.test_minus_all_pp.abs()
        rows.append({"column": column, "method": method, "values": len(t), "largest_gap_pp": gap.max(), "value_with_largest_gap": t.value[gap.idxmax()] if gap.index.is_unique else t.value.iloc[gap.argmax()],
                     "mean_gap_pp": round(gap.mean(), 2), "total_variation_pct": round(gap.sum() / 2, 2),
                     "not_in_development": "; ".join(t.value[t.development.eq(0)]) or "none", "not_in_test": "; ".join(f"{v} ({n} in all)" for v, n in zip(t.value[t.test.eq(0)], t["all"][t.test.eq(0)])) or "none"})
    gaps = pd.DataFrame(rows)
    gaps.to_csv(os.path.join(TAB, "representativeness.csv"), index=False)
    for t in (summary, gaps, shares):
        print(t.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
