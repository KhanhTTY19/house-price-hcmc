"""Phase 1: clean the Alonhadat raw file, and count the removed listings of both sources.  Run after clean_nhatot.py.

    python 02_clean_raw/clean_alonhadat.py

Reads   01_raw_data/alonhadat/alonhadat_raw.csv      (never modified)
Writes  02_clean_raw/out/alonhadat/alonhadat_clean.csv  the study area (new TP.HCM); UTF-8, no index (types: extra_fields.read_clean)
        02_clean_raw/out/alonhadat/alonhadat_removed.csv
        02_clean_raw/out/alonhadat/clean_report.md   (numbers + real before / after examples for every step)
        02_clean_raw/tables/removed_listings.csv     removed listings of both sources by reason

Same rules as Nhà Tốt (clean_nhatot.py), but every box is first checked against this source's own text:
its meaning and notation are not assumed to be those of Nhà Tốt.  This source has no coordinates, no
floor-area box and no plot-shape tick.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import textparse as tp  # noqa: E402
import housetype as ht  # noqa: E402
import extra_fields as X  # noqa: E402
import price_text as PC  # noqa: E402
from clean_nhatot import (RAW, SEED, LO, HI, FIT_LO, FIT_HI, HOUSE_NO, WL_CLASS, WL_SRC, SCOPE_TEXT, wl_class, pair_in,  # noqa: E402
                          fill_sides, scope_step, scope_report, tbl, STEP_6D)

OUT = os.path.join(os.path.dirname(__file__), "out", "alonhadat")
EMPTY = {"", "---", "_"}
LEGAL = {"Sổ hồng/ Sổ đỏ": "Đã có sổ", "Giấy tờ hợp lệ": "Giấy tờ hợp lệ"}
UNIT_PRICE = re.compile(r"\s*(\d+(?:[.,]\d+)?)\s*(tỷ|triệu)\s*/\s*m²\s*")
TEXT_PRICE = re.compile(r"(?<![\d.,])(\d{1,3}(?:[.,]\d{1,3})?)\s*(tỷ|tỉ|ty\b|tr\b|triệu)(\s*/\s*m)?")
_M = re.compile(r"(\d+)(?:[.,](\d*))?\s*(?:m\s*(\d+)\s*m?|\s(\d+)\s*m|m*)")


def metres(s):
    """'5m' / '4,75m' / '5m5m' (5.5) / '5 5m' (5.5) / '10,m' (10) / '7mm' (7) -> float; anything else -> NaN."""
    m = _M.fullmatch(str(s).strip())
    if not m:
        return np.nan
    dec = m.group(2) or m.group(3) or m.group(4) or ""
    return float(m.group(1) + ("." + dec if dec else ""))


def area(s):
    """'84 m²' / '1.090 m²' (a dot marks thousands) -> float."""
    m = re.match(r"\s*(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?", str(s))
    return float(m.group(1).replace(".", "") + ("." + m.group(2) if m.group(2) else "")) if m else np.nan


def price(s):
    """'5,2 tỷ' / '890 triệu' -> VND; per-m² prices and 'Thỏa thuận' -> NaN."""
    m = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*(tỷ|triệu)\s*", str(s))
    return float(m.group(1).replace(",", ".")) * (1e9 if m.group(2) == "tỷ" else 1e6) if m else np.nan


def unit_price(gia, land, text):
    """A price typed per m² (`250 triệu / m²`).  Returns (total VND, how) only when the text confirms what the number is:
      - the text repeats the unit price (within 5%), or states a total within 15% of unit x land area
        -> total = unit x land area ('unit price x land area');
      - the text states the same number as the TOTAL (`2,3 tỷ / m²` in the box, `giá 2,3 tỷ` in the title)
        -> total = that number ('total typed with the wrong unit').
    Otherwise (NaN, ''): nothing is assumed."""
    m = UNIT_PRICE.fullmatch(gia)
    if not m or not land == land:
        return np.nan, ""
    unit = float(m.group(1).replace(",", ".")) * (1e9 if m.group(2) == "tỷ" else 1e6)
    found = [(float(a.replace(",", ".")) * (1e9 if u[0] == "t" and u != "tr" and u != "triệu" else 1e6), bool(per)) for a, u, per in TEXT_PRICE.findall(text)]
    units, totals = [v for v, per in found if per], [v for v, per in found if not per]
    if any(abs(u - unit) <= 0.05 * unit for u in units) or any(abs(t - unit * land) <= 0.15 * unit * land for t in totals):
        return unit * land, "unit price x land area"
    if any(abs(t - unit) < 1 for t in totals):
        return unit, "total typed with the wrong unit"
    return np.nan, ""


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = pd.read_csv(os.path.join(RAW, "alonhadat", "alonhadat_raw.csv"), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    n0 = len(raw)
    c = pd.DataFrame({"record_id": "al:" + raw.ma_tin})
    showable = pd.Series(True, index=raw.index)
    md = [f"# Alonhadat: cleaning report\n\nRaw: {n0:,} listings x {raw.shape[1]} columns; every column is text.  "
                 f"Examples are real records (phones masked), drawn with seed {SEED}.\n"]

    def pick(mask, n=6):
        idx = raw.index[mask & showable]
        idx = pd.Index(idx).to_series().sample(min(n, len(idx)), random_state=SEED).sort_values().values
        return idx

    def ctx(k, m, pad=25):
        return ("…" + text[k][max(0, m.start() - pad):m.end() + pad] + "…").replace("|", "/") if m is not None else ""

    def snip(k, rx, pad=22):
        return ctx(k, rx.search(text[k]), pad)

    def tri(fn):
        r = text.map(fn)
        return r.map(lambda x: x[0]).astype(object), r.map(lambda x: x[1])

    def vc(s):
        return ", ".join(f"{k}: {v:,}" for k, v in s.map(lambda x: "empty" if x is None or x != x or x == "" else str(x)).value_counts().items())

    # ------------------------------------------------------------------ 0. what each raw column is
    md.append("## 0. The raw columns\n\n" + tbl(pd.DataFrame([
        ["ma_tin, url", "listing id (unique) and its page", "id kept as `record_id`; url not kept"],
        ["tieu_de, mo_ta", "title and description typed by the seller", "kept, phones masked"],
        ["ngay_dang", "date shown on the listing (dd/mm/yyyy)", "`posted_at`"],
        ["gia", "`5,2 tỷ`, `890 triệu`; a few `… / m²` or `Thỏa thuận`", "`price_vnd`; per m² recovered only when the text confirms it; else dropped"],
        ["dien_tich", "land area, `84 m²`; a dot marks thousands (`1.090 m²`)", "`land_area_m2`"],
        ["chieu_ngang, chieu_dai", "width, length in metres; `---` = empty", "`width_m`, `length_m`"],
        ["duong_truoc_nha", "width of the road / alley in front (a box this site has and Nhà Tốt has not)", "`road_width_m`"],
        ["loai_bds", "`Nhà mặt tiền`, `Nhà trong hẻm`, `Biệt thự, nhà liền kề`", "`house_type`, labels unchanged"],
        ["phap_ly", "`Sổ hồng/ Sổ đỏ`, `Giấy tờ hợp lệ`, `---`", "`legal_status`"],
        ["huong", "direction; `_` = empty", "`direction`"],
        ["so_lau", "named 'number of lầu' but sellers type the number of floors (step 5)", "`floors`"],
        ["so_phong_ngu", "bedrooms, any number (no '10+' cap as on Nhà Tốt)", "`bedrooms`"],
        ["san_thuong, cho_de_xe_hoi", "ticks: rooftop terrace, car parking space", "`has_rooftop` (with text); `tick_car_parking` kept apart, this source only"],
        ["phong_an, nha_bep, chinh_chu", "ticks: dining room, kitchen, owner sells", "not used -> dropped"],
        ["dia_chi, dia_chi_cu", "address after / before the 2025 merger of wards and provinces", "both kept, split into parts"],
    ], columns=["raw column", "what it holds", "clean"])))

    # ------------------------------------------------------------------ 1. text
    c["title"] = raw.tieu_de.map(tp.mask_phone).str.replace(r"\s+", " ", regex=True).str.strip()
    c["description"] = raw.mo_ta.map(tp.mask_phone).str.strip()
    text = pd.Series([tp.norm(a, b) for a, b in zip(raw.tieu_de, raw.mo_ta)], index=raw.index)
    title_n = raw.tieu_de.map(tp.norm)
    n_phone = int((raw.mo_ta.str.contains(tp.PHONE) | raw.tieu_de.str.contains(tp.PHONE)).sum())
    md.append("## 1. Text\n"
              f"- Phone-like numbers replaced by `[PHONE]` in {n_phone} listings.  Nothing else is changed; a lower-cased copy is used for extraction.\n"
              f"- {int(raw.mo_ta.str.strip().str.endswith('...').sum())} descriptions end with `...` (possibly cut by the site); "
              f"median length {int(raw.mo_ta.str.len().median())} characters.\n")

    # ------------------------------------------------------------------ 2. price
    c["price_vnd"] = raw.gia.map(price)
    rec = pd.DataFrame([unit_price(g, area(a), t) for g, a, t in zip(raw.gia, raw.dien_tich, text)], index=raw.index, columns=["price", "how"])
    per_m2 = raw.gia.str.contains("m²")
    c["price_src"] = np.where(c.price_vnd.notna(), "field", rec.how)
    c["price_vnd"] = c.price_vnd.fillna(rec.price)
    no_price = c.price_vnd.isna()
    forms = raw.gia.str.replace(r"\d+(?:[.,]\d+)?", "N", regex=True).str.strip().value_counts()
    md.append("## 2. Price\n"
              f"- Forms of `gia`: {forms.to_dict()}.\n"
              "- `N tỷ` and `N triệu` -> `price_vnd`.\n"
              f"- **Typed per m²** ({int(per_m2.sum())} listings): the total is recovered only when the seller's own text confirms what the number is — "
              "the text repeats the unit price or states a total that matches unit x land area -> total = unit x land area; the text states the same "
              f"number as the total -> the unit was the mistake, total = that number.  Recovered {int((rec.how != '').sum())} "
              f"({rec.how[rec.how != ''].value_counts().to_dict()}), `price_src` says how; not confirmed by the text -> dropped "
              f"({int((per_m2 & no_price).sum())}).\n"
              f"- `Thỏa thuận` ({int((raw.gia.str.strip() == 'Thỏa thuận').sum())}): no price -> dropped, even when the text mentions amounts (a down payment, "
              "a discount): nothing there is stated as the price of the house.\n"
              "- Very low or very high prices are left as typed, to be decided after the merge (as for Nhà Tốt).\n")
    i = raw.index[(per_m2 | no_price) & showable]
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "gia (raw)": raw.gia[i], "dien_tich": raw.dien_tich[i],
                                "price words in the text": [", ".join(m.group(0) for m in list(TEXT_PRICE.finditer(text[k]))[:4]) for k in i],
                                "price_vnd after": c.price_vnd[i].map(lambda v: f"{v / 1e9:,.3f} tỷ" if v == v else "DROPPED"), "how": c.price_src[i],
                                "title": c.title[i].str[:70].str.replace("|", "/")})))

    # ------------------------------------------------------------------ 3. labels, legal status, direction, furnishing
    c["house_type"] = raw.loai_bds
    c["house_type_std"] = c.house_type.map(ht.BOX)            # common label
    c["house_type_std_src"] = np.where(c.house_type_std.notna(), "box", "")
    leg_box = raw.phap_ly.map(LEGAL)
    dir_box = raw.huong.where(~raw.huong.isin(EMPTY))
    lg_t, lg_m = tri(tp.legal)
    dr_t, dr_m = tri(tp.direction)
    fu_t, fu_m = tri(tp.furnish_level)
    fu2 = fu_t.map(tp.FURNISH2)
    b_lg, b_dr = (leg_box == "Đã có sổ") & lg_t.notna(), dir_box.notna() & dr_t.notna()
    f_lg, f_dr = leg_box.isna() & lg_t.notna(), dir_box.isna() & dr_t.notna()
    c["legal_status"] = leg_box.where(leg_box.notna(), lg_t)
    c["legal_status_src"] = np.where(leg_box.notna(), "field", np.where(f_lg, "text", ""))
    c["direction"] = dir_box.where(dir_box.notna(), dr_t)
    c["direction_src"] = np.where(dir_box.notna(), "field", np.where(f_dr, "text", ""))
    c["furnishing"] = fu2
    c["furnishing_src"] = np.where(fu2.notna(), "text", "")
    alley_w = title_n.str.contains(r"hẻm|hẽm|ngõ|ngách|kiệt|hxh|hxt")
    md.append("## 3. House type, legal status, direction, furnishing\n"
              f"- `house_type` = `loai_bds` as given: {raw.loai_bds.value_counts().to_dict()}.  Check with the titles: an alley word (hẻm, ngõ, kiệt …) is in "
              f"{alley_w[raw.loai_bds == 'Nhà trong hẻm'].mean():.0%} of the titles of `Nhà trong hẻm` and {alley_w[raw.loai_bds == 'Nhà mặt tiền'].mean():.0%} of `Nhà mặt tiền`.  "
              "The three labels are not those of Nhà Tốt (four); they are mapped only at the merge.\n"
              f"- `legal_status`: `Sổ hồng/ Sổ đỏ` -> `Đã có sổ` ({int((leg_box == 'Đã có sổ').sum()):,}); `Giấy tờ hợp lệ` kept as its own label "
              f"({int((leg_box == 'Giấy tờ hợp lệ').sum())}: papers accepted for a sale, kind not stated).  Empty {int(leg_box.isna().sum())} -> filled from "
              f"text {int(f_lg.sum())} ({lg_t[f_lg].value_counts().to_dict()}).  Check: where the box says `Sổ hồng/ Sổ đỏ` and the text says something, "
              f"the text agrees in {(lg_t[b_lg] == 'Đã có sổ').mean():.1%} of {int(b_lg.sum())}.\n"
              f"- `direction`: `_` = empty ({int(dir_box.isna().sum()):,}) -> filled from text {int(f_dr.sum())}; text = box in "
              f"{(dr_t[b_dr] == dir_box[b_dr]).mean():.1%} of {int(b_dr.sum())}.\n"
              f"- `furnishing`: the site has no box; read from the text only, two levels: {vc(fu2)}.  It cannot be checked on this source "
              "(on Nhà Tốt the two-level reading agreed with the box in 94.5%).\n")
    i = np.concatenate([pick(f_lg, 3), pick(f_dr, 3), pick(fu2 == "Full", 2), pick(fu2 == "Basic", 2)])
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "phap_ly": raw.phap_ly[i], "text (legal)": [ctx(k, lg_m[k], 15) for k in i],
                                "legal_status": c.legal_status[i], "huong": raw.huong[i], "text (direction)": [ctx(k, dr_m[k], 10) for k in i],
                                "direction": c.direction[i], "text (furnishing)": [ctx(k, fu_m[k], 12) for k in i], "furnishing": c.furnishing[i]}).fillna("")))

    # ------------------------------------------------------------------ 4. land area, width, length
    S, W, L = raw.dien_tich.map(area), raw.chieu_ngang.map(metres), raw.chieu_dai.map(metres)
    odd = (~raw.chieu_ngang.isin(EMPTY) & ~raw.chieu_ngang.str.fullmatch(r"\d+(?:,\d+)?m")) | \
          (~raw.chieu_dai.isin(EMPTY) & ~raw.chieu_dai.str.fullmatch(r"\d+(?:,\d+)?m"))
    zero = (W == 0) | (L == 0)
    W[W == 0], L[L == 0] = np.nan, np.nan
    dims, areas = text.map(tp.dims), text.map(tp.areas)
    wl_src = pd.Series(np.where(W.notna() & L.notna(), "field", ""), index=raw.index)
    have = W.notna() & L.notna()
    ratio = W * L / S
    conflict = have & ~ratio.between(LO, HI)
    wb = pd.cut(ratio[have], [0, LO, 0.9, 1.1, HI, np.inf]).value_counts(normalize=True).sort_index()
    cls = pd.Series("", index=raw.index)
    S2, W2, L2 = S.copy(), W.copy(), L.copy()
    for k in raw.index[conflict]:
        g, S2[k], W2[k], L2[k] = wl_class(S[k], W[k], L[k], dims[k], areas[k])
        cls[k] = WL_CLASS[g]
    drop_conflict = cls.str[:1].isin(list("DEF"))
    s_src = pd.Series(np.where(S2 != S, "width x length", "field"), index=raw.index)
    chg = conflict & ((W2.fillna(-1) != W.fillna(-1)) | (L2.fillna(-1) != L.fillna(-1)))      # either side changed (class C)
    wl_src[chg] = np.where(W2[chg].notna(), "text", "")
    area_t = areas.map(lambda a: [v for v, k in a if k == "any"])
    both_a = area_t.map(bool)
    ag_area = np.mean([any(abs(v - s) <= 0.05 * s for v in a) for s, a in zip(S[both_a], area_t[both_a])])
    md.append("## 4. Land area, width, length\n"
              f"- `dien_tich` -> `land_area_m2`: always filled; a dot marks thousands (`1.090 m²` = 1,090; {int(raw.dien_tich.str.contains('.', regex=False).sum())} listings).  "
              f"Check: the box equals an area written in the text (within 5%) in {ag_area:.1%} of {int(both_a.sum()):,} listings that write one.\n"
              f"- `chieu_ngang`, `chieu_dai`: `---` = empty ({int(raw.chieu_ngang.isin(EMPTY).sum())} / {int(raw.chieu_dai.isin(EMPTY).sum())}); "
              f"{int(odd.sum())} odd notations read when unambiguous (`5m5m` = 5.5, `3m40m` = 3.4), else empty (`2em`, `3,5/6m`); `0m` -> empty ({int(zero.sum())}).\n"
              f"- Same consistency rule as Nhà Tốt: width x length outside [{LO}, {HI}] x area is a contradiction: {int(conflict.sum())} of {int(have.sum()):,} "
              "listings that give all three.  Share by (w x l) / area: "
              + ", ".join(f"{k}: {v:.1%}" for k, v in zip(wb.index.astype(str), wb.values)) + ".\n\n"
              + tbl(cls[conflict].value_counts().sort_index().rename_axis("class").reset_index(name="listings"))
              + "\nHandling: A, B -> land area = width x length; C -> keep the area, sides from the text pair that fits (else empty); "
              "D, E, F -> the land area cannot be determined -> dropped.\n")
    for g in sorted(cls[conflict].unique()):
        i = pick(cls == g, 5)
        md.append(f"**{g}** — {int((cls == g).sum())} listings\n\n" + tbl(pd.DataFrame({
            "record": c.record_id[i], "dien_tich": raw.dien_tich[i], "chieu_ngang": raw.chieu_ngang[i], "chieu_dai": raw.chieu_dai[i],
            "pairs in text": dims[i].map(lambda d: d[:3]), "areas in text": areas[i].map(lambda a: a[:3]),
            "result": [("DROP" if g[0] in "DEF" else f"land {S2[k]:g}, w {W2[k]:g}, l {L2[k]:g}") for k in i],
            "title": c.title[i].str[:50].str.replace("|", "/")})))
    S, W, L = S2, W2, L2
    n_empty = int((W.isna() | L.isna()).sum())
    bothp = have & ~conflict & (dims.map(len) > 0)
    ag_pair = np.mean([pair_in(dims[k], W[k], L[k]) for k in raw.index[bothp]])
    W, L, how = fill_sides(S, W, L, dims)
    how[drop_conflict] = ""
    m_fill = how != ""
    wl_src[m_fill] = how[m_fill].map(WL_SRC)
    md.append(f"- Width or length empty: {n_empty:,}.  Extractor check: the field pair is one of the pairs written in the text in {ag_pair:.1%} of "
              f"{int(bothp.sum()):,} listings that have both.  Same rule as Nhà Tốt (a text pair must be within [{FIT_LO}, {FIT_HI}] x area; a value "
              f"typed in a box is never replaced by a different one): {how[m_fill].value_counts().to_dict()} — `text` = both sides from the text, "
              "`field+text` = box kept and the empty side added, `moved` = the box value is the other side of the text pair, `kept` = box kept and the "
              "other side left empty because no pair in the text contains it, `impossible` = a lone side that leaves < 1.5 m for the other, emptied.  "
              f"Still empty (one side or both) {int((W.isna() | L.isna()).sum())}.\n")
    i = np.concatenate([pick(odd, 4), pick((how == "text") & ~odd, 2), pick(how == "field+text", 3), pick((how == "kept") & (dims.map(len) > 0), 3), pick(how.isin(["moved", "impossible"]), 2)])
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "dien_tich": raw.dien_tich[i], "chieu_ngang": raw.chieu_ngang[i], "chieu_dai": raw.chieu_dai[i],
                                "pairs in text": dims[i].map(lambda p: p[:3]), "width_m": W[i], "length_m": L[i], "case": how[i], "from": wl_src[i]})))
    c["land_area_m2"], c["land_area_src"], c["wl_conflict"] = S, s_src, cls
    # a price computed as unit price x area box is checked again with the final land area (the text must still confirm it)
    redo = (c.price_src == "unit price x land area") & (S != raw.dien_tich.map(area))
    for k in raw.index[redo]:
        c.loc[k, "price_vnd"], c.loc[k, "price_src"] = unit_price(raw.gia[k], S[k], text[k])
    no_price = c.price_vnd.isna()
    n_redo = int(redo.sum())
    c["width_m"], c["length_m"], c["width_length_src"] = W, L, wl_src
    c["price_text_check"] = PC.text_check(text, c.price_vnd)   # audit of the target (metadata, not a feature); see Nhà Tốt step 2

    # ------------------------------------------------------------------ 5. floors, bedrooms, toilets
    F0 = pd.to_numeric(raw.so_lau.where(~raw.so_lau.isin(EMPTY)), errors="coerce")
    fl = text.map(tp.floors)
    t_val, t_pat = fl.map(lambda x: x[0]), fl.map(lambda x: x[1])
    okf, bad_f = F0.between(1, 20), F0 > 20
    north = raw.dia_chi.str.split(",").str[-1].str.strip().isin(["Hà Nội", "Hải Phòng", "Bắc Ninh", "Hưng Yên", "Quảng Ninh", "Thái Nguyên", "Ninh Bình", "Phú Thọ"])
    lau_n = text.map(lambda t: (lambda m: float(m.group(1)) + 1 if m else np.nan)(tp._LAU.search(t))).where(t_pat == "lau")
    permit = text.map(lambda t: any(tp._FUTURE.search(t[max(0, m.start() - 48):m.start()]) for rx in (tp._TRET_LAU, tp._TANG) for m in rx.finditer(t)))
    rows = []
    for p, lab, v in [("tret_lau", "'trệt … N lầu' -> N + 1", t_val), ("tang", "'N tầng' / 'N tấm' -> N", t_val), ("tret_lau0", "'trệt lầu' with no number -> 2", t_val),
                      ("cap4", "'cấp 4' / 'nhà trệt' -> 1", t_val), ("lau", "'N lầu' without 'trệt' (if read as N + 1)", lau_n)]:
        m = okf & (t_pat == p)
        d = F0[m] - v[m]
        rows.append([lab, int(m.sum()), f"{(d == 0).mean():.1%}", f"{(d == -1).mean():.1%}", f"{(d == 1).mean():.1%}", f"{(d.abs() > 1).mean():.1%}",
                     int(((F0.isna() | bad_f) & (t_pat == p)).sum())])
    mt = okf & (t_pat == "tang")
    F = F0.where(okf)
    m_f = F.isna() & t_val.notna()
    m_fix = okf & (t_pat == "tret_lau") & (t_val != F0)
    diff = (F0 - t_val).where(m_fix)
    f_src = pd.Series(np.where(F.notna(), "field", ""), index=raw.index)
    F[m_f], f_src[m_f] = t_val[m_f], "text_" + t_pat[m_f]
    F[m_fix], f_src[m_fix] = t_val[m_fix], "text_fix"
    c["floors"], c["floors_src"] = F, f_src
    md.append("## 5. Floors, bedrooms, toilets\n### 5a. Floors (`so_lau`)\n"
              "The box is called 'số lầu' (upper floors), but what do sellers type in it?  Compared with their own text, where the box is 1–20:\n\n"
              + tbl(pd.DataFrame(rows, columns=["pattern (value read)", "listings with both", "box = text", "box = text − 1", "box = text + 1", "further apart", "empty boxes with the pattern"]))
              + f"\n- With `N tầng` the box is N in most listings ({(F0[mt & north] == t_val[mt & north]).mean():.1%} in the northern provinces, "
              f"{(F0[mt & ~north] == t_val[mt & ~north]).mean():.1%} elsewhere): sellers type the number of floors, not of upper floors.  "
              "So the box is read as floors, like Nhà Tốt's.\n"
              "- With `trệt … N lầu` (only central and southern listings) the box is typed three ways, as on Nhà Tốt, and more evenly.  "
              f"The common convention is applied: floors = N + 1, box overwritten in {int(m_fix.sum())} listings "
              f"({int((diff == -1).sum())} were N, {int((diff == 1).sum())} were N + 2, {int((diff.abs() > 1).sum())} further apart), `floors_src` = `text_fix`.\n"
              f"- Only the house as it stands is read: a count introduced by a permit or a possibility (`giấy phép xây 5 tầng`, `khu được xây trệt 3 lầu`) "
              f"is skipped ({int(permit.sum())} listings have such a phrase); `cấp 4` next to a floor count that is not a permit gives no value "
              f"({int((t_pat == 'conflict').sum())}).\n"
              f"- Impossible values -> empty: above 20 ({int(bad_f.sum())}; typing slips such as `25` for `2,5 tầng`).  Empty ({int(F0.isna().sum() + bad_f.sum())}) -> "
              f"filled from the text {int(m_f.sum())} ({f_src[m_f].value_counts().to_dict()}); still empty {int(F.isna().sum())}.  "
              "`N lầu` without `trệt` gives no value: with it the box is N as often as N + 1 (last row).\n")
    i = np.concatenate([pick(diff == -1, 3), pick(diff == 1, 3), pick(bad_f, 3), pick(m_f & ~bad_f, 3), pick(permit, 3)])
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "so_lau": raw.so_lau[i],
                                "text": [snip(k, tp._TRET_LAU, 25) or snip(k, tp._TANG) or snip(k, tp._TRET_LAU0) or snip(k, tp._CAP4) for k in i],
                                "pattern": t_pat[i], "floors": F[i], "from": f_src[i]})))
    B = pd.to_numeric(raw.so_phong_ngu.where(~raw.so_phong_ngu.isin(EMPTY)), errors="coerce")
    bt, wt = text.map(tp.bedrooms), text.map(tp.toilets)
    mb = B.notna() & bt.notna()
    c["bedrooms"], c["bedrooms_src"] = B, np.where(B.notna(), "field", "")
    c["bedrooms_is_more_than_10"] = False      # the box has no cap here: every value is exact (same columns as Nhà Tốt)
    c["toilets"], c["toilets_src"] = wt, np.where(wt.notna(), "text", "")
    c["toilets_is_7_or_more"] = False
    md.append("### 5b. Bedrooms and toilets\n"
              f"- `so_phong_ngu` -> `bedrooms`, any number (no '10+' cap as on Nhà Tốt): 10 or more in {int((B >= 10).sum())} listings, up to {int(B.max())}.  "
              f"Empty {int(B.isna().sum())}: NOT filled from the text.  The text agrees with the box in only {(B[mb] == bt[mb]).mean():.1%} of {int(mb.sum())} "
              "(91% on Nhà Tốt): descriptions here list rooms floor by floor (`tầng 2: 3 phòng ngủ`) or flats (`8 căn 1pn`), so the first number read is "
              "not the total.\n"
              f"- Toilets: the site has no box; read from the text only: {int(wt.notna().sum())} listings ({wt.notna().mean():.0%}).  Cannot be checked here "
              "(text = box in 91% on Nhà Tốt).\n")
    i = pick(mb & (B != bt), 5)
    md.append("Bedrooms, box against text (why the text is not used):\n\n" + tbl(pd.DataFrame({
        "record": c.record_id[i], "so_phong_ngu": raw.so_phong_ngu[i], "first number in text": bt[i], "text": [snip(k, tp._BED, 40) for k in i]})))

    # ------------------------------------------------------------------ 6. access: road width, car access
    RW = raw.duong_truoc_nha.map(metres)
    odd_rw = ~raw.duong_truoc_nha.isin(EMPTY) & ~raw.duong_truoc_nha.str.fullmatch(r"\d+(?:,\d+)?m")
    bad_rw = (RW == 0) | (RW > 60)
    RW[bad_rw] = np.nan
    rw_t = text.map(tp.road_width).map(lambda x: x[0])
    mr = RW.notna() & rw_t.notna()
    f_rw = RW.isna() & rw_t.notna()
    rw_src = pd.Series(np.where(RW.notna(), "field", np.where(f_rw, "text", "")), index=raw.index)
    RW[f_rw] = rw_t[f_rw]
    car = text.map(tp.car_access)
    car_t, car_k = car.map(lambda x: x[0]), car.map(lambda x: x[1])
    park = raw.cho_de_xe_hoi == "check"
    c["road_width_m"], c["road_width_src"] = RW, rw_src
    c["car_access"] = car_t.astype(object).where(car_t.notna(), None)
    c["car_access_src"] = np.where(car_t.notna(), "text", "")
    c["tick_car_parking"] = park
    alley = raw.loai_bds == "Nhà trong hẻm"
    band = pd.cut(RW[alley], [0, 2.5, 3, 4, 5, 100])
    xt = pd.DataFrame({"alley houses": band.value_counts().sort_index(),
                       "tick 'chỗ để xe hơi' %": (park[alley].groupby(band, observed=False).mean() * 100).round(0),
                       "text says a car reaches the house %": ((car_t[alley] == True).groupby(band, observed=False).mean() * 100).round(0)})  # noqa: E712
    md.append("## 6. Access to the house\n"
              f"- `duong_truoc_nha` -> `road_width_m`: filled in {(~raw.duong_truoc_nha.isin(EMPTY)).mean():.0%}; {int(odd_rw.sum())} odd notations read "
              f"(`10,m` = 10, `5m5m` = 5.5); 0 or above 60 m -> empty ({int(bad_rw.sum())}); empty filled from the text {int(f_rw.sum())}.  "
              f"Median {RW[raw.loai_bds == 'Nhà mặt tiền'].median():g} m for `Nhà mặt tiền`, {RW[alley].median():g} m for `Nhà trong hẻm`.  "
              f"Check: box and text differ by at most 0.5 m in {((RW - rw_t).abs()[mr] <= 0.5).mean():.1%} of {int(mr.sum())} listings that write a width.\n"
              "  The text reader skips `lộ giới`, distances to another road (`cách đường chính 50m`) and roads still planned.\n"
              f"- `car_access`: from the text only, same reading as Nhà Tốt ({vc(c.car_access)}).  A car road near the house "
              f"(`cách đường ô tô 20m`) decides nothing ({int((car_k == 'near').sum())} listings); text that says both -> empty ({int((car_k == 'both').sum())}).  "
              "`Nhà mặt tiền` is not assumed to have car access.\n"
              f"- `cho_de_xe_hoi` (a parking space, ticked in {int(park.sum())}) is kept apart as `tick_car_parking`, a column of this source only (not one of the "
              "18 common attributes, not merged into `car_access`): a parking space is not the same statement as 'a car reaches the house', and the tick "
              "is not clean — by width of the alley in front:\n\n"
              + tbl(xt.reset_index().rename(columns={"index": "road width (m)", "duong_truoc_nha": "road width (m)"}))
              + "\nThe tick does rise with the width, but it is also set for alleys of 2.5 m or less.  Decided: it does not feed `car_access`.\n")
    i = np.concatenate([pick(odd_rw, 4), pick(mr & ((RW - rw_t).abs() > 0.5), 4)])
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "loai_bds": raw.loai_bds[i], "duong_truoc_nha": raw.duong_truoc_nha[i],
                                "text": [snip(k, tp._ROAD, 20) for k in i], "road_width_m": RW[i], "tick parking": park[i], "car_access": c.car_access[i]})))

    # ------------------------------------------------------------------ 6b. six extra facts
    el_v, el_m = tri(tp.elevator)
    co_v, co_m = tri(tp.corner)
    ro_t, ro_m = tri(tp.rooftop)
    me_v, me_m = tri(tp.mezzanine)
    cd_v, cd_m = tri(tp.condition)
    hc_v, hc_m = tri(tp.completion)
    roof_tick = raw.san_thuong == "check"
    ro_v = ro_t.copy()
    ro_v[roof_tick] = True
    ro_v[roof_tick & (ro_t == False)] = None      # noqa: E712  tick against text -> not decided
    c["condition"], c["corner_or_two_fronts"], c["has_elevator"] = cd_v, co_v, el_v
    c["has_rooftop"], c["has_rooftop_src"] = ro_v, np.where(roof_tick & (ro_t == True), "tick+text", np.where(roof_tick, "tick", np.where(ro_t == True, "text", "")))  # noqa: E712
    c["has_mezzanine"], c["completion_cert"] = me_v, hc_v
    any_tick = roof_tick | park | (raw.phong_an == "check") | (raw.nha_bep == "check")
    all_tick = roof_tick & park & (raw.phong_an == "check") & (raw.nha_bep == "check")
    some_roof = roof_tick & ~all_tick
    combos = (roof_tick.astype(int).astype(str) + park.astype(int).astype(str) + (raw.phong_an == "check").astype(int).astype(str)
              + (raw.nha_bep == "check").astype(int).astype(str)).value_counts()
    alley_narrow = (raw.loai_bds == "Nhà trong hẻm") & (RW <= 2.5)
    fb = F0.where(okf).clip(upper=6)
    xr = pd.DataFrame({"listings": fb.value_counts().sort_index(), "tick 'sân thượng' %": (roof_tick.groupby(fb).mean() * 100).round(0),
                       "text says rooftop %": ((ro_t == True).groupby(fb).mean() * 100).round(0)})  # noqa: E712
    md.append("## 6b. Six extra facts\n"
              "Same readers as Nhà Tốt; silence stays empty.  This source has no tick for condition or hoàn công, so both come from the text only.\n\n"
              + tbl(pd.DataFrame([["condition", vc(cd_v)], ["corner_or_two_fronts", vc(co_v)], ["has_elevator", vc(el_v)],
                                  ["has_rooftop (text only)", vc(ro_t)], ["has_rooftop (tick or text)", vc(ro_v)],
                                  ["has_mezzanine", vc(me_v)], ["completion_cert", vc(hc_v)]], columns=["column", "listings"]))
              + f"\n**The `sân thượng` tick.**  {int(roof_tick.sum())} listings tick it; the text mentions a rooftop terrace in {int((roof_tick & (ro_t == True)).sum())} of them, "  # noqa: E712
              f"and in {int((~roof_tick & (ro_t == True)).sum())} listings that do not tick it (so, as on Nhà Tốt, no tick is not 'no').  "  # noqa: E712
              f"The four ticks of the form go together: {int((~any_tick).sum()):,} listings tick none, {int(all_tick.sum())} tick all four.  By floors (box):\n\n"
              + tbl(xr.reset_index().rename(columns={"index": "floors (6 = 6 or more)", "so_lau": "floors (6 = 6 or more)"}))
              + "\nThe tick rises with the number of floors, as a rooftop terrace should, but it is also set on about a fifth of one-floor houses.  "
              "Decided: the tick counts as true; `has_rooftop_src` tells tick from text.\n\n"
              "**Is `all four ticked` a default of the site?**  Not that the data shows, but it is not clean either:\n"
              f"- combinations (sân thượng, xe hơi, phòng ăn, bếp): {combos.head(6).to_dict()} — {len(combos)} different combinations occur, and "
              f"{int((~any_tick).sum()):,} listings tick nothing, so nothing is pre-ticked for everyone;\n"
              f"- the share of `all four` does not follow the posting date, and the fifth tick (`chinh_chu`) is set in only {int((raw.chinh_chu == 'check').sum())} listings;\n"
              f"- but `all four` is also set on {int((all_tick & (F0 == 1)).sum())} of {int((F0 == 1).sum())} one-floor houses and on "
              f"{int((all_tick & alley_narrow).sum())} of {int(alley_narrow.sum())} alley houses whose alley is 2.5 m or narrower, where a rooftop terrace or a car space is unlikely;\n"
              f"- the text confirms the rooftop in {(ro_t[all_tick] == True).mean():.0%} of `all four` listings against "  # noqa: E712
              f"{(ro_t[some_roof] == True).mean():.0%} of the {int(some_roof.sum())} that tick sân thượng but not all four.\n"  # noqa: E712
              "Reading: some sellers tick every box out of habit.  It cannot be told which, so the limit is recorded and the tick is kept: "
              "`has_rooftop` from the tick alone is weaker evidence than from the text.\n")
    ex = []
    for col, v, m, want in [("condition", cd_v, cd_m, "new"), ("condition", cd_v, cd_m, "old"), ("corner_or_two_fronts", co_v, co_m, True),
                            ("has_elevator", el_v, el_m, True), ("has_elevator", el_v, el_m, False), ("has_rooftop", ro_t, ro_m, True),
                            ("has_mezzanine", me_v, me_m, True), ("completion_cert", hc_v, hc_m, True)]:
        for k in pick((v == want) & m.notna(), 2):
            ex.append([c.record_id[k], col, ctx(k, m[k], 30), want])
    md.append(tbl(pd.DataFrame(ex, columns=["record", "column", "text", "value"])))

    # ------------------------------------------------------------------ 6d. six more attributes (extra_fields.py)
    E, steps = X.derive(text, c.house_type_std, c.land_area_m2, c.floors, c.car_access)
    for k in E.columns:
        c[k] = E[k]
    md.append(STEP_6D.replace("Rows affected by each step:", "Alonhadat has no plot-shape tick and no floor-area box: both come from "
                              "the text only.  Rows affected by each step:"))
    i_6d = len(md)
    md.append("")
    ex = []
    for col, rd in [("plot_shape", "plot_shape"), ("floor_area_m2", "floor_area"), ("alley_through", "alley_through"),
                    ("dist_to_frontage_m", "dist_to_frontage"), ("wide_access", "wide_access"), ("car_parking_in_house", "car_parking")]:
        for k in pick(c[col].notna(), 2):
            ex.append([c.record_id[k], col, ctx(k, X.READERS[rd](text[k])[1], 30), c[col][k]])
    md.append(tbl(pd.DataFrame(ex, columns=["record", "column", "text", "value"])))

    # ------------------------------------------------------------------ 6c. scope of the study (same definition as Nhà Tốt)
    drop_scope, scope_reason, review = scope_step(title_n, text, F0.isna() & B.isna(), B >= 10)
    c["scope_review"] = review
    md.append(SCOPE_TEXT + "`10+ bedrooms` here = the bedrooms box holds 10 or more (office buildings, unnamed hotels, large houses).\n\n"
              + scope_report(scope_reason, review, c.title, c.record_id, pick))

    # ------------------------------------------------------------------ 7. address and time
    new = raw.dia_chi.str.split(",").map(lambda x: [t.strip() for t in x])
    old = raw.dia_chi_cu.str.split(",").map(lambda x: [t.strip() for t in x])
    c["province_old"], c["district_old"], c["ward_old"] = old.map(lambda x: x[-1]), old.map(lambda x: x[-2]), old.map(lambda x: x[-3])
    c["province_new"], c["ward_new"] = new.map(lambda x: x[-1]), new.map(lambda x: x[-2])
    street = new.map(lambda x: x[-3] if len(x) >= 3 else "").replace("", np.nan)
    lead = new.map(lambda x: ", ".join(x[:-3]))
    c["street"], c["street_key"] = street, street.str.lower()
    c["house_number"] = lead.where(lead.str.match(HOUSE_NO))
    c["posted_at"] = pd.to_datetime(raw.ngay_dang, format="%d/%m/%Y", errors="coerce")
    c["url"] = raw.url
    md.append("## 7. Address and time\n"
              "- `dia_chi` = new address (street, ward, province); `dia_chi_cu` = old address (street, ward, district, province).  Both are split from the "
              "right, so a leading part does not shift the columns.\n"
              f"- A leading part is present in {int((lead != '').sum())} listings: kept as `house_number` when it looks like one ({int(c.house_number.notna().sum())}; "
              "`48`, `41/41`, `K1-8`), else discarded (`trong hẻm`, `Hẻm`).\n"
              f"- `street` filled {street.notna().mean():.0%} ({c.street_key.nunique():,} distinct); the site writes the kind in front (`Đường …`, `Phố …`), kept as is.\n"
              f"- Provinces, new system: {c.province_new.value_counts().head(6).to_dict()}.  TP.HCM by the new boundaries = "
              f"{int((c.province_new == 'Hồ Chí Minh').sum())} listings (old Hồ Chí Minh {int((c.province_old == 'Hồ Chí Minh').sum())}, "
              f"Bà Rịa Vũng Tàu {int((c.province_old == 'Bà Rịa Vũng Tàu').sum())}, Bình Dương {int((c.province_old == 'Bình Dương').sum())}).\n"
              f"- `ngay_dang` -> `posted_at`: {c.posted_at.min():%d/%m/%Y} – {c.posted_at.max():%d/%m/%Y}; "
              f"all but {int((c.posted_at < '2026-11-01').sum())} listings are from 11/2026 on.  The site gives one date only.\n")
    i = np.concatenate([pick(lead != "", 4), pick(lead == "", 2)])
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "dia_chi": raw.dia_chi[i], "dia_chi_cu": raw.dia_chi_cu[i], "house_number": c.house_number[i],
                                "street": c.street[i], "ward_new": c.ward_new[i], "ward_old": c.ward_old[i], "district_old": c.district_old[i],
                                "province_old": c.province_old[i]}).fillna("")))

    # ------------------------------------------------------------------ 8. duplicates
    b300 = raw.mo_ta.map(tp.squash).str[:300]
    key = raw.gia + "|" + raw.dien_tich + "|" + c.ward_new + "|" + b300
    dup = key.duplicated(keep=False)
    order = pd.to_numeric(raw.ma_tin).rank(method="first")
    first = order == order.groupby(key).transform("min")
    drop_dup = dup & ~first
    c["n_identical_posts"] = key.map(key.value_counts())
    md.append("## 8. Duplicates\n"
              "Same rule as Nhà Tốt: same price, same land area, same new ward and same first 300 letters / digits of the description; the smallest id is kept.\n"
              f"- {int(dup.sum())} listings in {key[dup].nunique()} groups -> {int(drop_dup.sum())} removed.\n"
              "- Limit: a house re-posted with a rewritten description or a changed price is not detected.\n")
    g = key[dup & showable].drop_duplicates().sample(min(4, key[dup & showable].nunique()), random_state=SEED)
    i = raw.index[key.isin(g) & showable]
    md.append(tbl(pd.DataFrame({"group": key[i].map({k: n + 1 for n, k in enumerate(g)}), "record": c.record_id[i], "street": c.street[i].fillna(""),
                                "posted": c.posted_at[i].dt.strftime("%d/%m/%Y"), "result": np.where(first[i], "kept", "removed"),
                                "title": c.title[i].str[:60].str.replace("|", "/")}).sort_values(["group", "record"])))

    # ------------------------------------------------------------------ 9. rows removed, output
    reason = pd.Series("", index=raw.index)
    reason[no_price] = "no price ('Thỏa thuận', or per m² not confirmed by the text)"
    reason[(reason == "") & drop_dup] = "duplicate post"
    reason[(reason == "") & drop_conflict] = "land area cannot be determined (contradiction)"
    reason[(reason == "") & drop_scope] = "out of scope: " + scope_reason[(reason == "") & drop_scope]
    reason[(reason == "") & (c.province_new != X.STUDY_AREA["alonhadat"])] = "outside the study area (new TP.HCM)"
    md[i_6d] = tbl(X.step_table(steps, (reason == "").values))
    c.insert(1, "source", "alonhadat")
    out = c[reason == ""].reset_index(drop=True)
    tp.mask_frame(out)          # phones and e-mails masked in every text column (title, description, street, project ...)
    X.write_clean(out, "alonhadat")   # CSV, checked: read back, same ids, values and missing cells
    pd.DataFrame({"record_id": c.record_id, "reason": reason})[reason != ""].to_csv(os.path.join(OUT, "alonhadat_removed.csv"), index=False)
    md.append("## 9. Rows removed\n\n" + tbl(reason[reason != ""].value_counts().rename_axis("reason").reset_index(name="listings"))
              + f"\n{n0:,} raw -> **{len(out):,} clean** listings x {out.shape[1]} columns "
              "(the study area, new TP.HCM, only).  Removed ids: `alonhadat_removed.csv`.\n")
    fill = pd.DataFrame({"column": out.columns, "type": [str(t) for t in out.dtypes], "filled %": (out.notna() & (out != "")).mean().mul(100).round(1).values})
    md.append("## 10. Columns of the clean file\n\n" + tbl(fill))
    md.append("## 11. Left for the merge step\n"
              "Nothing below is harmonised here; each source keeps its own labels until all sources have been read.\n"
              "- Province names differ between sources (`Hồ Chí Minh` here, `TP Hồ Chí Minh` on Nhà Tốt); old and new addresses are both kept.\n"
              "- `street` carries the kind in front here (`Đường Lê Văn Lương`, `Phố …`); Nhà Tốt gives the bare name.\n"
              "- One date only (`posted_at`); the site does not say whether it is the first posting or the last refresh, so it is not the same thing as "
              "Nhà Tốt's `first_posted_at`.\n"
              "- `house_type` has three labels here and villa + terraced house are one label; `legal_status` keeps `Giấy tờ hợp lệ` as its own label "
              "(it is not turned into `Đã có sổ`).  The common mapping is decided at the merge.\n"
              "- `tick_car_parking` exists only in this source and is not one of the 18 common attributes.\n"
              "- This source has no coordinate field; matching the address to the reference list is Data Integration.\n")
    md.append("## 12. Notes\n"
              f"- Prices computed as unit price x area checked again with the final land area: {n_redo} listings.\n"
              "- Phones and e-mails masked in every text column of the clean file; the duplicate key is built with Python's Unicode `re` "
              "(it does not depend on the pandas string backend).  Shared text readers: a negation, a plan or a possibility no longer gives a value "
              "(`không tặng nội thất`, `sẽ lắp thang máy`, `có thể xây 4 phòng ngủ`); `bán căn hộ …` titles are out of scope.\n")
    with open(os.path.join(OUT, "clean_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    both = {s: pd.read_csv(os.path.join(os.path.dirname(OUT), s, f"{s}_removed.csv")).reason.value_counts() for s in ("nhatot", "alonhadat")}
    table = pd.DataFrame(both).fillna(0).astype(int).rename_axis("reason").sort_values("nhatot", ascending=False)
    table.loc["total"] = table.sum()
    table.to_csv(os.path.join(os.path.dirname(__file__), "tables", "removed_listings.csv"))
    print(f"{n0:,} -> {len(out):,} rows, {out.shape[1]} columns; report: {os.path.join(OUT, 'clean_report.md')}")


if __name__ == "__main__":
    main()
