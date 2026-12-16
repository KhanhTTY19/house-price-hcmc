"""Phase 3: put the two clean tables into one table and mark the estimated house groups (house_group_id).
No listing is removed or merged and no price is changed.  The clean tables are only read.

Input:  02_clean_raw/out/<source>/<source>_clean.csv, common_schema.csv, reference/, 02_clean_raw/columns.csv
Output: out/integrated.csv (read it with read_integrated()), data_dictionary.csv, tables/*.csv
Run from the repository folder:  python phase3_integration/integrate.py
"""
import os
import re
import sys
import unicodedata

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "02_clean_raw")]
from address_text import norm  # noqa: E402
from admin_units import Reference  # noqa: E402
from entity_resolution import house_groups  # noqa: E402
from extra_fields import _typed, read_clean  # noqa: E402
from streets import split_street  # noqa: E402

OUT, TAB = os.path.join(HERE, "out", "integrated.csv"), os.path.join(HERE, "tables")
CODES = ["ward_new_code", "ward_old_code"]                     # codes are text, not numbers
PROVINCE = {"Tp Hồ Chí Minh": "Thành phố Hồ Chí Minh", "Hồ Chí Minh": "Thành phố Hồ Chí Minh", "TP Hồ Chí Minh": "Thành phố Hồ Chí Minh",
            "Bình Dương": "Tỉnh Bình Dương", "Bà Rịa - Vũng Tàu": "Tỉnh Bà Rịa - Vũng Tàu", "Bà Rịa Vũng Tàu": "Tỉnh Bà Rịa - Vũng Tàu"}
NUMBERED = r"số \d+[a-z]?"


def read_integrated():
    d = pd.read_csv(OUT, encoding="utf-8", dtype=str, keep_default_na=False, na_values=[""])
    codes = d[CODES].copy()
    d = _typed(d)
    d[CODES] = codes
    return d


def no_accent(x):
    return "".join(c for c in unicodedata.normalize("NFD", x.replace("đ", "d")) if not unicodedata.combining(c))


def has(text, phrase):
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def street_names(D):
    """street_name, alley_no, number_in_street, correction (None / accepted / not accepted), proposed name."""
    S = pd.DataFrame([split_street(x) for x in D.street], columns=["name", "alley_no", "note"], index=D.index)
    listed = (D.site_street_id.notna() | D.source.eq("alonhadat")) & S.name.notna()          # picked from the list of the site
    vocab = set(zip(D.district_old_ref[listed], S.name[listed]))
    plain = {}
    for d, n in vocab:
        plain.setdefault((d, no_accent(n)), set()).add(n)
    text = [norm(f"{a} . {b}") for a, b in zip(D.title.fillna(""), D.description.fillna(""))]
    rows = []
    for d, n, t in zip(D.district_old_ref, S.name, text):
        num = fix = target = None
        if isinstance(n, str) and (d, n) not in vocab:
            m = re.match(r"(?:số )?(\d+[a-z]{0,2}(?:/\d+[a-z]{0,2})*) (.+)$", n)
            if m and (d, m[2]) in vocab:                         # '12/34 <street name>': a house number in the street field
                num, n = m[1], m[2]
            elif len(plain.get((d, no_accent(n)), ())) == 1:
                # accents are corrected only when the listing's own text writes the listed name
                target = next(iter(plain[(d, no_accent(n))]))
                fix = "accepted" if has(t, target) else "not accepted"
        rows.append((target if fix == "accepted" else n, num, fix, n, target))
    S[["street_name", "number_in_street", "correction", "typed", "target"]] = pd.DataFrame(rows, index=D.index).astype(object).where(lambda x: x.notna(), None)
    return S


def explicit_ward(D, ref):
    """Check that does not look at the mapping: new wards written as 'nay là phường X' or 'phường X mới' against ward_new of the source."""
    ward = r"(?<![\w.])(?:phường|xã|p|f)\s*\.?\s*(" + "|".join(map(re.escape, sorted(ref.new, key=len, reverse=True))) + r")(?!\w)(?! [ab]\b)"
    rx = re.compile(rf"(?:nay (?:là|thuộc|đổi(?: thành)?)|đổi thành|sáp nhập (?:thành|vào))\s*:?\s*{ward}|{ward}\s*\(?\s*mới\b")
    rows = []
    for a, b, *address, source in zip(D.title.fillna(""), D.description.fillna(""), D.district_old, D.ward_old, D.ward_new, D.source):
        m = ref.match(*address)
        said = {ref.new[k[1] or k[2]] for k in rx.finditer(norm(f"{a} . {b}"))}
        if said and m["code"]:
            rows.append((m["status"], source, "several wards" if len(said) > 1 else "same" if said == {m["code"]} else "different"))
    return pd.DataFrame(rows, columns=["relation of the fields", "source", "text"]).value_counts().rename("listings").reset_index().sort_values(["relation of the fields", "source"])


def build():
    clean = {s: read_clean(s) for s in ("nhatot", "alonhadat")}
    D = pd.concat(clean.values(), ignore_index=True)
    ref = Reference()
    ev = pd.read_csv(os.path.join(HERE, "reference", "ward_text_evidence.csv"), dtype=str)
    ev = dict(zip(ev.record_id, zip(ev.verdict, ev.ward_new_code)))
    D[["district_old_ref", "ward_old_code", "ward_new_code", "ward_new_status"]] = [
        ref.resolve(d, o, n, ev.get(i)) for i, d, o, n in zip(D.record_id, D.district_old, D.ward_old, D.ward_new)]
    S = street_names(D)
    numbered = S.street_name.str.fullmatch(NUMBERED).fillna(False).astype(bool)
    key = D.district_old_ref + " | " + S.street_name
    D["street_key"] = key.where(~numbered, D.district_old_ref + " | " + D.ward_old_code + " | " + S.street_name)      # no old code -> missing
    nt = D.source.eq("nhatot")
    for value, origin in (("road_width_m", "road_width_src"), ("has_rooftop", "has_rooftop_src")):
        D.loc[nt & D[value].notna(), origin] = "text"
    D["province_old"], D["province_new"] = D.province_old.map(PROVINCE), D.province_new.map(PROVINCE)
    schema = pd.read_csv(os.path.join(HERE, "common_schema.csv"))
    D["house_group_id"], P, refused = house_groups(D, S)
    return clean, D, S, numbered, ref, P, refused, D[schema.column[schema.action != "leave in the clean table"]]


def checks(clean, T):
    """T = the table as read back from the file."""
    schema = pd.read_csv(os.path.join(HERE, "common_schema.csv"))
    schema = schema[schema.action != "leave in the clean table"]
    changed = set(schema.column[schema.action.isin(["harmonise", "new"])])
    rows = [("rows", len(T) == 19273, len(T)), ("rows per source", T.source.value_counts().to_dict() == {"nhatot": 18385, "alonhadat": 888}, T.source.value_counts().to_dict()),
            ("83 columns in the order of the schema", list(T.columns) == list(schema.column) and T.shape[1] == 83, T.shape[1]),
            ("record_id unique and equal to the clean tables", T.record_id.is_unique and set(T.record_id) == set().union(*(c.record_id for c in clean.values())), T.record_id.nunique()),
            ("price_vnd present and positive", bool((T.price_vnd > 0).all()), int(T.price_vnd.notna().sum()))]
    n, bad_value, bad_type, bad_empty = 0, [], [], []
    for s, c in clean.items():
        part = T[T.source.eq(s)].set_index("record_id").loc[c.record_id]
        for col in set(T.columns) - changed - {"record_id"}:
            if col not in c:
                if part[col].notna().any():
                    bad_empty.append((s, col))
                continue
            n += 1
            a, b = c[col].reset_index(drop=True), part[col].reset_index(drop=True)
            if not (a.isna().equals(b.isna()) and (a[a.notna()].astype(object) == b[b.notna()].astype(object)).all()):
                bad_value.append((s, col))
            if a.notna().any() and a.dtype != b.dtype:
                bad_type.append((s, col, str(a.dtype), str(b.dtype)))
    rows += [("unchanged columns: every value and missing cell as in the clean table", not bad_value, bad_value or f"{n} source columns"),
             ("unchanged columns: same type, so same unit", not bad_type, bad_type or f"{n} source columns"),
             ("columns of one source are missing in the other, never False", not bad_empty, bad_empty or "ok"),
             ("road_width_m and has_rooftop unchanged", all((c.set_index("record_id")[v].dropna() == T.set_index("record_id")[v].reindex(c.record_id).dropna()).all() for c in clean.values() for v in ("road_width_m", "has_rooftop")), "ok"),
             ("origin filled exactly where the value is (road width, rooftop)", all((T[v].notna() == T[o].notna()).all() for v, o in (("road_width_m", "road_width_src"), ("has_rooftop", "has_rooftop_src"))), "ok"),
             ("ward_new_code missing exactly for ambiguous and conflict", bool((T.ward_new_code.isna() == T.ward_new_status.isin(["ambiguous", "conflict"])).all()), int(T.ward_new_code.isna().sum())),
             ("one province spelling, no unmapped value", set(T.province_old) == set(PROVINCE.values()) and set(T.province_new) == {"Thành phố Hồ Chí Minh"}, "ok"),
             ("every listing has one house_group_id", bool(T.house_group_id.notna().all()), T.house_group_id.nunique())]
    return pd.DataFrame(rows, columns=["check", "passed", "value"])


MEANING = {                                                    # where the Phase 1 text names other sources, columns or values
    "posted_at": "Alonhadat: posting date shown on the site.",
    "price_src": "How the price was read: the price field, or unit price x land area.",
    "price_flag_site_invalid": "Nhà Tốt: the site itself marks the price as not valid. Missing for Alonhadat, which has no such mark.",
    "price_text_check": "Price stated in the text against price_vnd: match (<=5%), differs 5-50%, differs >50%, or no single text price (no_amount, no_total, ambiguous).",
    "bedrooms_src": "Origin of bedrooms.",
    "bedrooms_is_more_than_10": "True: Nhà Tốt box 'more than 10', bedrooms = 11 is a lower bound. False for Alonhadat, whose box has no cap.",
    "toilets_is_7_or_more": "True: Nhà Tốt box '7 or more', toilets = 7 is a lower bound. False for Alonhadat.",
    "house_type": "The source's own house-type label.",
    "road_width_src": "Origin of road_width_m: text (Nhà Tốt) or field (Alonhadat).",
    "has_rooftop_src": "Origin of has_rooftop: text (Nhà Tốt); tick, text or tick+text (Alonhadat).",
    "province_old": "Province before 1/7/2025, official name.",
    "province_new": "Province after 1/7/2025, official name.",
    "ward_new": "Ward after 1/7/2025, source string.",
    "house_number": "House number, source string."}


def dictionary(T):
    """Every column of the final table: meaning (from the Phase 1 dictionary), type, unit and share filled in each source."""
    schema = pd.read_csv(os.path.join(HERE, "common_schema.csv")).set_index("column").loc[list(T.columns)]
    old = pd.read_csv(os.path.join(HERE, "..", "02_clean_raw", "columns.csv"))
    meaning = old.dropna(subset=["meaning"]).drop_duplicates("column").set_index("column").meaning
    filled = {f"{s}_filled_pct": (100 * T[T.source.eq(s)].notna().mean()).round(1) for s in ("nhatot", "alonhadat")}
    out = schema[["category", "type", "unit"]].assign(meaning=pd.Series(MEANING).reindex(schema.index).fillna(meaning.reindex(schema.index).mask(schema.action.eq("harmonise"))).fillna(schema.treatment), integration=schema.action, **filled)
    return out.reset_index()


def entity_tables(D, P, refused, save):
    by = ["nhatot", "alonhadat", "across"]
    L = P[P.rule.ne("")]
    t = pd.crosstab(L.rule, L.sources).reindex(index=["address", "text", "size"], columns=by, fill_value=0)
    save(t.assign(total=t.sum(axis=1)).reset_index(), "er_links.csv")
    ids = D.record_id.values
    L.assign(record_1=ids[L.i], record_2=ids[L.j])[["record_1", "record_2", "sources", "rule", "sim", "chance", "n_agree", "n_differ"]].round(4).to_csv(os.path.join(HERE, "out", "er_link_list.csv"), index=False)
    # stated house numbers were not asked for by the size rule, so they can check it
    c = P[P.size_before_house_number & P.house.ne("unknown")]
    c = c.groupby(pd.cut(c.chance, [-1, .01, 1, 1e9], labels=["at most 0.01 (rule)", "0.01 to 1", "above 1"]), observed=False).house.value_counts().unstack(fill_value=0)
    save(c.reset_index(), "er_house_number_check.csv")
    G = D.groupby("house_group_id").agg(listings=("record_id", "size"), sources=("source", "nunique"), source=("source", "first"))
    G["kind"] = G.source.where(G.sources.eq(1), "both sources")
    t = pd.crosstab(G.listings, G.kind)
    save(t.assign(groups=t.sum(axis=1), total_listings=t.sum(axis=1) * t.index).reset_index().rename(columns={"listings": "group size"}), "er_group_sizes.csv")
    m = G[G.listings.gt(1)]
    save(pd.DataFrame([("groups", len(G)), ("groups of two or more listings", len(m)), ("listings in them", m.listings.sum()), ("groups with both sources", m.sources.eq(2).sum()),
                       ("links", len(L)), ("joins refused because of a contradiction", refused), ("listings removed as duplicates", 0)], columns=["measure", "value"]), "er_summary.csv")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True), os.makedirs(TAB, exist_ok=True)
    clean, D, S, numbered, ref, P, refused, T = build()
    T.to_csv(OUT, index=False, encoding="utf-8")
    back = read_integrated()
    save = lambda t, name: (t.to_csv(os.path.join(TAB, name), index=False), print(f"\n{name}\n{t.to_string()}"))
    pct = lambda t, total: t.assign(pct=(100 * t.listings / t.source.map(total)).round(2))
    total = D.source.value_counts()

    save(pct(D.groupby(["source", "ward_new_status"]).size().rename("listings").reset_index(), total), "ward_status.csv")
    save(explicit_ward(D, ref), "ward_text_check.csv")
    cols = ["district_old_ref", "ward_old_code", "ward_new_code", "street_key"]
    save(pct(pd.DataFrame([(s, c, int(d[c].notna().sum())) for s, d in D.groupby("source") for c in cols], columns=["source", "attribute", "listings"]), total), "address_coverage.csv")

    why = pd.Series("street key made", index=D.index).mask(D.street_key.isna() & numbered, "numbered street without a unique old ward").mask(S.street_name.isna(), "no street name")
    info = [("street key", w, why.eq(w)) for w in why.unique()]
    number = D.house_number.notna() & ~D.house_number.fillna("").isin(["0"])
    info += [("street name", "numbered street", numbered), ("alley", "alley number moved out of the street name", S.alley_no.notna()), ("alley", "alley written in the street field", S.note.str.startswith("alley")),
             ("house number", "house_number field, without '0'", number), ("house number", "number found inside the street field", S.number_in_street.notna()),
             ("accent correction", "accepted", S.correction.eq("accepted")), ("accent correction", "not accepted, name kept as typed", S.correction.eq("not accepted"))]
    save(pd.DataFrame([(g, w, int((m & D.source.eq("nhatot")).sum()), int((m & D.source.eq("alonhadat")).sum())) for g, w, m in info], columns=["topic", "result", "nhatot", "alonhadat"]), "street_results.csv")
    nt, al = (D.street_key[D.source.eq(s)].dropna() for s in ("nhatot", "alonhadat"))
    save(pd.DataFrame([("spellings of street", D.street[D.source.eq("nhatot")].nunique(), D.street[D.source.eq("alonhadat")].nunique()), ("street keys", nt.nunique(), al.nunique()),
                       ("street keys shared by the sources", len(set(nt) & set(al)), len(set(nt) & set(al))), ("listings on a shared street key", nt.isin(set(al)).sum(), al.isin(set(nt)).sum())],
                      columns=["measure", "nhatot", "alonhadat"]), "street_overlap.csv")
    c = S[S.correction.notna()].assign(record_id=D.record_id, district=D.district_old_ref)
    c[["record_id", "district", "typed", "target", "correction"]].sort_values(["correction", "target"]).to_csv(os.path.join(HERE, "out", "accent_corrections.csv"), index=False)
    entity_tables(D, P, refused, save)
    dictionary(back).to_csv(os.path.join(HERE, "data_dictionary.csv"), index=False)
    k = checks(clean, back)
    save(k, "integrity_checks.csv")
    assert k.passed.all()


if __name__ == "__main__":
    main()
