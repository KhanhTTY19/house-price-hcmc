"""Phase 4: split the integrated table into Development and Holdout Test; listings of one house_group_id stay together.
The cells are copied as text, so values, missing cells and number formats do not change.

Input:  phase3_integration/out/integrated.csv
Output: out/development.csv, out/test.csv, split_assignment.csv, split_manifest.json, tables/integrity_checks.csv
Run from the repository folder:  python phase4_splitting/split.py
Later phases load Development with read_development().  The Test file is read only by phase10_modeling/final_model.py and holdout.py.
"""
import hashlib
import json
import os
import sys

import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "02_clean_raw"))
from extra_fields import _typed  # noqa: E402

INTEGRATED = os.path.join(HERE, "..", "phase3_integration", "out", "integrated.csv")
INTEGRATED_SHA256 = "bee0547c98553f2e01db7eb8ceef700d9700c803f8151fbb604fc250fdad4156"      # the table used in the report
DEV, TEST = os.path.join(HERE, "out", "development.csv"), os.path.join(HERE, "out", "test.csv")
ASSIGNMENT, MANIFEST = os.path.join(HERE, "split_assignment.csv"), os.path.join(HERE, "split_manifest.json")
TEST_SIZE, SEED = 0.2, 42
CODES = ["ward_new_code", "ward_old_code"]                     # codes are text, not numbers


def read_text(path):
    return pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False, na_values=[""])


def typed(d):
    """The same types as integrate.read_integrated()."""
    d, codes = d.copy(), d[CODES].copy()
    d = _typed(d)
    d[CODES] = codes
    return d


def read_development():
    return typed(read_text(DEV))


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def checks(T):
    """T = the integrated table as text; everything else is read back from the written files."""
    a, b, s = read_text(DEV), read_text(TEST), read_text(ASSIGNMENT)
    both = pd.concat([a, b]).set_index("record_id")
    whole = T.set_index("record_id")
    types = typed(T).dtypes
    wrong = {n: [c for c in T if d[c].notna().any() and d[c].dtype != types[c]] for n, d in (("development", typed(a)), ("test", typed(b)))}
    split = s.set_index("record_id").split
    rows = [("rows: Development 15,444, Test 3,829, together 19,273", (len(a), len(b), len(T)) == (15444, 3829, 19273), f"{len(a)} + {len(b)} = {len(a) + len(b)}"),
            ("83 columns, same names and order in both files", list(a) == list(b) == list(T) and len(T.columns) == 83, f"{a.shape[1]} / {b.shape[1]}"),
            ("record_id: none duplicated", both.index.is_unique, int(both.index.duplicated().sum())),
            ("record_id: none lost or added", set(both.index) == set(whole.index), len(set(both.index) ^ set(whole.index))),
            ("record_id: none in both sets", not set(a.record_id) & set(b.record_id), len(set(a.record_id) & set(b.record_id))),
            ("house_group_id: none in both sets", not set(a.house_group_id) & set(b.house_group_id), len(set(a.house_group_id) & set(b.house_group_id))),
            ("union by record_id equals the integrated table: every value and missing cell", both.loc[whole.index].equals(whole), f"{whole.size} cells"),
            ("column types as in the integrated table", not any(wrong.values()), str(wrong)),
            ("split_assignment.csv agrees with the two files", len(s) == len(T) and set(split.index[split.eq("development")]) == set(a.record_id) and set(split.index[split.eq("test")]) == set(b.record_id)
             and s.drop(columns="split").equals(T[["record_id", "source", "house_group_id"]]), split.value_counts().to_dict()),
            ("integrated.csv unchanged (SHA-256)", sha256(INTEGRATED) == INTEGRATED_SHA256, INTEGRATED_SHA256)]
    return pd.DataFrame(rows, columns=["check", "passed", "value"])


def main():
    assert sha256(INTEGRATED) == INTEGRATED_SHA256, "integrated.csv is not the table used in the report"
    for folder in ("out", "tables"):
        os.makedirs(os.path.join(HERE, folder), exist_ok=True)
    T = read_text(INTEGRATED)
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED).split(T, groups=T.house_group_id))
    T.iloc[sorted(dev)].to_csv(DEV, index=False, encoding="utf-8")
    T.iloc[sorted(test)].to_csv(TEST, index=False, encoding="utf-8")
    s = T[["record_id", "source", "house_group_id"]].assign(split="development")
    s.iloc[test, s.columns.get_loc("split")] = "test"
    s.to_csv(ASSIGNMENT, index=False, encoding="utf-8")

    k = checks(T)
    k.to_csv(os.path.join(HERE, "tables", "integrity_checks.csv"), index=False)
    print(k.to_string())
    assert k.passed.all()
    manifest = {"method": "sklearn.model_selection.GroupShuffleSplit", "parameters": {"n_splits": 1, "test_size": TEST_SIZE, "random_state": SEED}, "groups": "house_group_id",
                "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
                "input": {"phase3_integration/out/integrated.csv": INTEGRATED_SHA256},
                "listings": {"development": len(dev), "test": len(test)},
                "output_sha256": {os.path.relpath(p, HERE): sha256(p) for p in (DEV, TEST, ASSIGNMENT)}}
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
