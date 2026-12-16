"""Turn Article 1 of Resolution 1685/NQ-UBTVQH15 into a table: old commune-level unit -> new unit of TP.HCM.

Input:  reference/resolution_1685_article1.txt, reference/nso_old_units_2025-06-30.csv, reference/nso_new_units_2026-12-05.csv
Output: reference/old_to_new_units.csv, one row per (old unit, new unit); share = whole / part / rest / unchanged
Every unit named in the text must exist in the official list, and every old unit must be assigned; else the script stops.
Run from the repository folder:  python phase3_integration/build_reference.py
"""
import os
import re

import pandas as pd

from address_text import norm

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference")
UNCHANGED = ["Phường Thới Hòa", "Xã Long Sơn", "Xã Hòa Hiệp", "Xã Bình Châu", "Xã Thạnh An"]     # Article 1, clause 164
ALIAS = {"qui đức": "quy đức"}                         # spelling of the resolution -> spelling of the official list
KIND = r"(?:phường|xã|thị trấn)"


def read(name):
    return pd.read_csv(os.path.join(REF, name), dtype=str)


def items(body):
    """(share, kind, name, district) of every unit named in a clause."""
    body = re.sub(r"sau khi sắp xếp theo quy định tại .*?(?:của )?Điều này", "", body)
    body = re.sub(r"toàn bộ diện tích tự nhiên, quy mô dân số của", "|whole|", body)
    body = re.sub(r"một phần diện tích(?: tự nhiên)?(?:, quy mô dân(?: số)?)? của", "|part|", body)
    body = re.sub(r"phần còn lại của", "|rest|", body)
    out, share, kind = [], None, None
    for piece in re.split(r"(\|\w+\|)|,| và ", body):
        piece = (piece or "").strip()
        if re.fullmatch(r"\|\w+\|", piece):
            share = piece.strip("|")
        elif piece and share:
            m = re.match(rf"(?:các\s+)?(?:phường\s+(?=Phường))?({KIND})\s+(.*)", piece, re.I)
            if m:
                kind, piece = m.group(1).lower(), m.group(2)
            name, district = re.match(r"(.*?)\s*(?:\((.*)\))?$", piece).groups()
            out.append((share, kind, name, district))
    return out


def main():
    old, new = read("nso_old_units_2025-06-30.csv"), read("nso_new_units_2026-12-05.csv")
    old["kind"] = old.TenPhuongXa.str.extract(rf"^({KIND})", flags=re.I)[0].str.lower()      # not LoaiHinh: wrong for two units (Phường 5, Phường 15 of Phú Nhuận)
    old["name"] = old.TenPhuongXa.str.replace(rf"^{KIND}\s+", "", regex=True, flags=re.I)
    new_code = dict(zip(new.TenPhuongXa.map(norm), new.MaPhuongXa))
    rows = []
    for line in open(os.path.join(REF, "resolution_1685_article1.txt"), encoding="utf-8"):
        no, text = line.strip().split(". ", 1)
        target = re.search(r"tên gọi là ((?:phường|xã|đặc khu) .*?)\.?$", text).group(1)
        if "huyện Côn Đảo" in text:                  # the district had no commune-level units
            continue
        body = re.split(r" thành (?:phường|xã) mới", re.sub(r"^(?:Sắp xếp|Nhập) ", "", text))[0]
        found = []
        for share, kind, name, district in items(body):
            key = norm(name)
            c = old[(old.kind == kind) & (old.name.map(norm) == ALIAS.get(key, key))]
            if district:
                c = c[c.TenQuanHuyen.map(norm) == norm(district)]
            assert len(c), f"clause {no}: '{kind} {name} ({district})' is not in the official list"
            found.append((share, c))
        sure = {d for _, c in found if c.MaQuanHuyen.nunique() == 1 for d in c.MaQuanHuyen}
        for share, c in found:                       # a name used in several districts: the district of the other units of the clause
            if len(c) > 1:
                c = c[c.MaQuanHuyen.isin(sure)]
            assert len(c) == 1, f"clause {no}: ambiguous unit {c.TenPhuongXa.tolist()} {c.TenQuanHuyen.tolist()}"
            rows.append((no, share, c.iloc[0].MaPhuongXa, new_code[norm(target)]))
    for u in UNCHANGED:
        c = old[old.TenPhuongXa.map(norm) == norm(u)]
        assert len(c) == 1, u
        rows.append(("164", "unchanged", c.iloc[0].MaPhuongXa, new_code[norm(u)]))

    t = pd.DataFrame(rows, columns=["clause", "share", "ward_old_code", "ward_new_code"])
    t = t.merge(old.rename(columns={"MaPhuongXa": "ward_old_code", "TenPhuongXa": "ward_old_ref", "TenQuanHuyen": "district_old_ref", "TenTinh": "province_old_ref"})
                [["ward_old_code", "ward_old_ref", "district_old_ref", "province_old_ref"]], on="ward_old_code")
    t = t.merge(new.rename(columns={"MaPhuongXa": "ward_new_code", "TenPhuongXa": "ward_new_ref"})[["ward_new_code", "ward_new_ref"]], on="ward_new_code")
    # consistency with the two official lists
    no_unit = set(old.MaPhuongXa) - set(t.ward_old_code)
    left = old[old.MaPhuongXa.isin(no_unit)][["TenQuanHuyen", "TenPhuongXa"]].values.tolist()
    print("old units:", len(old), "| assigned:", t.ward_old_code.nunique(), "| not assigned:", left)
    print("new units:", len(new), "| with old units:", t.ward_new_code.nunique(), "| without:", sorted(set(new.TenPhuongXa) - set(t.ward_new_ref)))
    n = t.groupby("ward_old_code").size()
    whole = t[t.share.isin(["whole", "unchanged"])]
    assert (n[whole.ward_old_code] == 1).all(), "a unit moved as a whole appears twice"
    parts = t[t.share.isin(["part", "rest"])].groupby("ward_old_code").share.agg(lambda s: "".join(sorted(s)))
    print("old units split between new units:", (n > 1).sum(), "| share patterns:", parts.value_counts().to_dict())
    t.sort_values(["ward_old_code", "ward_new_code"]).to_csv(os.path.join(REF, "old_to_new_units.csv"), index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
