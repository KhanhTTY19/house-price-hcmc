"""Phase 1: clean the Nhà Tốt raw file.  The source keeps its own columns; nothing is merged here.

    python 02_clean_raw/clean_nhatot.py

Reads   01_raw_data/nhatot/nhatot_raw.csv            (never modified)
Writes  02_clean_raw/out/nhatot/nhatot_clean.csv      the study area (new TP.HCM); UTF-8, no index (types: extra_fields.read_clean)
        02_clean_raw/out/nhatot/nhatot_removed.csv
        02_clean_raw/out/nhatot/clean_report.md      (numbers + real before / after examples for every step)

The report shows real listings (phones masked), so out/ is not published.

Listings whose width x length contradicts the land area are classified A-F (step 4b); every such listing keeps
its class in the column `wl_conflict`.  Floors follow one convention: ground floor + upper floors (step 5b).
Step 6d reads six more attributes from the text (extra_fields.py); step 2 compares the price with the price in the text (price_text.py).
Every rule applies to every listing, and every count is on the whole source.  Addresses are matched to the official lists in Phase 3.
"""
import json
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "01_raw_data")
OUT = os.path.join(ROOT, "02_clean_raw", "out", "nhatot")
SEED = 20261212
WL_HANDLED = set("ABCDEF")   # classes of step 4b that are corrected or removed

HOUSE = {1: "Nhà mặt phố, mặt tiền", 2: "Nhà biệt thự", 3: "Nhà ngõ, hẻm", 4: "Nhà phố liền kề"}
LEGAL = {1: "Đã có sổ", 2: "Đang chờ sổ", 4: "Không có sổ", 5: "Sổ chung / công chứng vi bằng", 6: "Giấy tờ viết tay"}
DIRECTION = {1: "Đông", 2: "Tây", 3: "Nam", 4: "Bắc", 5: "Đông Bắc", 6: "Đông Nam", 7: "Tây Bắc", 8: "Tây Nam"}
FURNISH = {1: "Nội thất cao cấp", 2: "Nội thất đầy đủ", 3: "Hoàn thiện cơ bản", 4: "Bàn giao thô"}
TICKS = {2: "tick_car_alley", 3: "tick_wider_at_back", 4: "tick_narrower_at_back", 5: "tick_planning_affected",
         6: "tick_no_completion_cert", 7: "tick_dilapidated", 8: "tick_land_not_converted", 9: "tick_other_condition"}
TEMPLATE = re.compile(r"^\s*Dự án:\s*(.*?)\s*Thông tin chi tiết:\s*", re.S)
HOUSE_NO = re.compile(r"^\d{1,4}[A-Za-z]{0,2}(?:[/\-]\d{1,4}[A-Za-z]{0,2}){0,5}$")
LO, HI = 0.5, 1.8          # width x length may differ from the land area by this factor before it is a contradiction
FIT_LO, FIT_HI = 0.8, 1.25  # a pair read from the text is accepted only if its product is this close to the land area


def close(a, b, tol):
    return abs(a - b) <= tol * max(abs(a), abs(b))


def pair_in(pairs, w, l):
    """Is the field pair (w, l) written in the text, in either order?"""
    return any(abs(min(a, b) - min(w, l)) <= 0.31 and abs(max(a, b) - max(w, l)) <= 0.51 for a, b in pairs)


def pair_fit(pairs, s):
    return next(((a, b) for a, b in pairs if FIT_LO <= a * b / s <= FIT_HI), None)


WL_CLASS = {
    "A": "A area box is wrong (text writes the same sides; the box repeats a side, or the text gives an area that fits the sides)",
    "B": "B area box holds the floor area (text writes the sides and calls the number floor area)",
    "C": "C text confirms the area, not the sides",
    "D": "D text confirms the sides, not the area",
    "E": "E text states both",
    "F": "F text confirms neither",
}


def wl_class(s, w, l, D, A):
    """Classify one listing whose width x length contradicts its land area s, from the pairs D and areas A written in
    its text.  Returns (class letter, land area, width, length) after handling; D / E / F keep their values (dropped later)."""
    in_text = pair_in(D, w, l)
    fit = pair_fit(D, s)
    area_land = any(close(v, s, 0.05) for v, kind in A if kind == "any")
    area_floor = any(close(v, s, 0.05) for v, kind in A if kind == "floor")
    side = w * l / s > HI and (close(s, w, 0.01) or close(s, l, 0.01))
    area_fits_sides = any(close(v, w * l, 0.1) for v, kind in A if kind == "any")
    if in_text and (side or area_fits_sides) and not area_land:
        return "A", w * l, w, l
    if (fit or area_land) and not in_text:
        return ("C", s, fit[0], fit[1]) if fit else ("C", s, np.nan, np.nan)
    if in_text and area_floor and not area_land:
        return "B", w * l, w, l
    if in_text and not (fit or area_land):
        return "D", s, w, l
    return ("E", s, w, l) if in_text else ("F", s, w, l)


def fill_sides(S, W, L, dims):
    """Width / length where at least one box is empty, completed from the pairs written in the text (`dims`) whose
    product fits the land area S.  A value typed in a box is never replaced by a different value.  Returns (W, L, how):
      'text'        both boxes empty -> the first fitting pair (first number = width)
      'field+text'  one box filled, a fitting pair has the same value on the same side -> only the empty side is added
      'moved'       one box filled, a fitting pair has that value on the OTHER side (the seller typed the width in the
                    length box or the reverse) -> the pair, in the order the text writes it
      'kept'        one box filled, no fitting pair contains it -> the box is kept, the other side stays empty
      'impossible'  one box filled with a value that leaves less than 1.5 m for the other side (width 41 on 52 m²):
                    a typing error -> emptied, then treated as 'both boxes empty'
    """
    W, L, how = W.copy(), L.copy(), pd.Series("", index=S.index)
    for k in S.index[(W.isna() | L.isna()) & S.notna()]:
        fit = [p for p in dims[k] if FIT_LO <= p[0] * p[1] / S[k] <= FIT_HI]
        w, l = W[k], L[k]
        one = w if w == w else l
        if one == one and S[k] / one < 1.5:
            W[k] = L[k] = w = l = one = np.nan
            how[k] = "impossible"
        if one != one:
            if fit:
                W[k], L[k] = fit[0]
                how[k] = how[k] or "text"
            continue
        # a fitting pair that holds the box value: on the same side, or on the other one; the closer match wins
        tol = 0.31 if w == w else 0.51
        cand = [(abs((p[0] if w == w else p[1]) - one), 0, p) for p in fit if abs((p[0] if w == w else p[1]) - one) <= tol]
        cand += [(abs((p[1] if w == w else p[0]) - one), 1, p) for p in fit if abs((p[1] if w == w else p[0]) - one) <= 0.31]
        if not cand:
            how[k] = "kept"
            continue
        _, moved, p = min(cand, key=lambda x: x[:2])
        if not moved:      # only the empty side is added
            W[k], L[k], how[k] = (w, p[1], "field+text") if w == w else (p[0], l, "field+text")
        else:              # the box value itself is kept, on the side where the text puts it
            W[k], L[k], how[k] = (p[0], w, "moved") if w == w else (l, p[1], "moved")
    return W, L, how


WL_SRC = {"text": "text", "field+text": "field+text", "moved": "text", "kept": "field (one side)", "impossible": ""}


SCOPE_TEXT = (
    "## 6c. Scope of the study\n"
    "The study predicts the asking price of **one detached house**: street house, alley house, villa, terraced house.  The same definition "
    "(`textparse.scope`) is applied to every source.  It reads the title and the description, never the price; the mark is not a model feature.\n\n"
    "**Removed** — the title states what is sold, and it is not a house:\n"
    "- hotel, guest house, homestay, serviced-apartment building (CHDV), mini apartment block, boarding house: the title begins with it "
    "(`bán dãy trọ …`, `CHDV 5 tầng …`, `bán nhà trọ …`), or calls it a `tòa …`, or names it, states 5+ rental rooms and has no house word of its own "
    "(`4 tầng 30 phòng chdv thang máy …`);\n"
    "- land: the title begins with a land sale and nothing describes a house (`land only`), or the house is a gift (`bán đất tặng nhà`);\n"
    "- `cho thuê …` (rent), `sang nhượng quán …` (a business), a mobile / prefab house, a project advert with no single house and price: "
    "`mở bán 24 căn …`, or a starting price (`chỉ từ 3,8 tỷ …`) together with words of several units on offer (giỏ hàng, quỹ căn, bảng giá, "
    "chủ đầu tư …).  `chỉ từ` alone only marks the listing.\n\n"
    "**Marked in `scope_review`, kept** — not clear from the title alone: a rental asset named next to a house (`bán nhà + dãy trọ`, "
    "`nhà mặt tiền 7 lầu, 14 chdv`), 5+ rental rooms stated in the text, a house said to be run as one today; a land title whose text describes a house; "
    "rent or sale; a project price per unit; 10 or more bedrooms.  **A number of rooms alone never removes a listing.**\n\n"
    "**Untouched**: an ordinary house that is good for business, rented out whole, `tiện xây CHDV`, `gần khách sạn`, with a few rooms let, or simply old.\n\n")


STEP_6D = (
    "## 6d. Six more attributes\n"
    "Readers in `extra_fields.py`, checked by hand on random samples of listings (no price used), applied to every listing.  "
    "As in 6b, a value is set only when the seller states it; silence stays empty.\n"
    "- `plot_shape`: `nở hậu` / `tóp hậu` / `vuông vức`; Nhà Tốt ticks (nở hậu, tóp hậu) first, else the text; tick and text "
    "opposite, or both ticks -> empty.  `plot_shape_src` = tick / tick+text / text.\n"
    "- `floor_area_m2`: total floor area; Nhà Tốt box `living_size` when it is not a copy of the land area (equal to it on a "
    "house of 2+ floors) and is 0.3-2.0 x land x floors; else `dtsd …`, `diện tích sàn …` in the text under the same check.  `floor_area_src`.\n"
    "- `alley_through` (true: `hẻm … thông`, `thông ra đường`; false: `hẻm cụt`, `hẻm không thông`; `hẻm giao thông`, `lưu thông` not read) "
    "and `dist_to_frontage_m` (`cách mặt tiền 20m`; `lộ giới`, a plot size or a frontage count not read): alley houses only, empty elsewhere.\n"
    "- `wide_access`: true when two cars pass or a truck reaches the house (`hẻm xe hơi tránh nhau`, `hẻm xe tải`); a road near the "
    "house, a planned road, a ban (`cấm xe tải`) or motorbikes (`xe máy tránh nhau`) give nothing; against `car_access` = false -> empty.  True or empty.\n"
    "- `car_parking_in_house`: true when a car is parked inside the house or on its own plot (`gara`, `xe hơi ngủ trong nhà`, "
    "`sân riêng đậu ô tô`); access (`ô tô vào nhà`) and a place in front of the house or in the alley are not read.  True or empty.\n\n"
    "Rows affected by each step:\n")


def scope_step(title_n, text, no_house_box, many_bedrooms):
    """tp.scope on every listing -> (drop mask, removal reason, review mark)."""
    r = pd.DataFrame([tp.scope(a, b, n) for a, b, n in zip(title_n, text, no_house_box)], index=text.index, columns=["action", "reason"])
    drop = r.action == "remove"
    review = r.reason.where(r.action == "review", "")
    review[(r.action == "") & many_bedrooms] = "10+ bedrooms"
    return drop, r.reason.where(drop, ""), review


def scope_report(drop_reason, review, title, record_id, pick, n=4):
    """Counts by reason and real titles for each reason."""
    cnt = pd.concat([drop_reason[drop_reason != ""].value_counts().rename_axis("reason").reset_index(name="listings").assign(result="removed"),
                     review[review != ""].value_counts().rename_axis("reason").reset_index(name="listings").assign(result="marked, kept")])
    out = [tbl(cnt[["result", "reason", "listings"]])]
    for res, col in [("Removed", drop_reason), ("Marked", review)]:
        ex = [[col[k], record_id[k], title[k][:95].replace("|", "/")] for g in col[col != ""].value_counts().index for k in pick(col == g, n)]
        out.append(f"{res}, real titles:\n\n" + tbl(pd.DataFrame(ex, columns=["reason", "record", "title"])))
    return "\n".join(out)


def snip(text, rx, pad=22):
    m = rx.search(text)
    return ("…" + text[max(0, m.start() - pad):m.end() + pad] + "…").replace("|", "/") if m else ""


def tbl(df):
    return df.to_markdown(index=False, floatfmt="g") + "\n"


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = pd.read_csv(os.path.join(RAW, "nhatot", "nhatot_raw.csv"), low_memory=False, encoding="utf-8-sig")
    n0 = len(raw)
    c = pd.DataFrame({"record_id": "nt:" + raw.list_id.astype(str), "list_id": raw.list_id})
    showable = pd.Series(True, index=raw.index)
    md = [f"# Nhà Tốt: cleaning report\n\nRaw: {n0:,} listings x {raw.shape[1]} columns.  "
                 f"Examples are real records (phones masked), drawn with seed {SEED}.\n"]

    def pick(mask, n=6):
        idx = raw.index[mask & showable]
        idx = pd.Index(idx).to_series().sample(min(n, len(idx)), random_state=SEED).sort_values().values
        return idx

    # ------------------------------------------------------------------ 1. text
    body = raw.body.fillna("")
    has_tpl = body.str.match(TEMPLATE)
    body = body.str.replace(TEMPLATE, "", regex=True)
    c["title"] = raw.subject.fillna("").map(tp.mask_phone).str.replace(r"\s+", " ", regex=True).str.strip()
    c["description"] = body.map(tp.mask_phone).str.strip()
    text = pd.Series([tp.norm(a, b) for a, b in zip(raw.subject.fillna(""), body)], index=raw.index)
    title_n = raw.subject.fillna("").map(tp.norm)
    n_phone = (raw.body.fillna("").str.contains(tp.PHONE) | raw.subject.fillna("").str.contains(tp.PHONE)).sum()
    md.append("## 1. Text\n"
              f"- Prefix `Dự án: … Thông tin chi tiết:` (added by the site, not written by the seller) removed from "
              f"{has_tpl.sum():,} descriptions.\n"
              f"- Phone-like numbers replaced by `[PHONE]` in {n_phone:,} listings (title or description).\n"
              "- Nothing else is changed in the text.  For extraction only, a lower-cased copy is used.\n")
    i = pick(has_tpl, 2)
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "raw body (first 90)": raw.body[i].map(lambda s: tp.mask_phone(s)[:90].replace("\n", " ⏎ ").replace("|", "/")),
                                "clean description (first 60)": c.description[i].str[:60].str.replace("\n", " ⏎ ").str.replace("|", "/")})))

    # ------------------------------------------------------------------ 2. price
    price = raw.price.astype(float)
    in_m = price / 1e6
    ty = text.map(lambda t: [float(x.replace(",", ".")) for x in re.findall(r"(\d{1,3}(?:[.,]\d{1,3})?)\s*(?:tỷ|tỉ|ty\b)", t)])
    slip = pd.Series([p < 100 and any(abs(p - v) < 1e-6 for v in t) for p, t in zip(in_m, ty)], index=raw.index)
    c["price_vnd"] = np.where(slip, price * 1000, price)
    c["price_src"] = np.where(slip, "field x1000 (text)", "field")
    c["price_original_vnd"] = raw.original_price
    c["price_change_vnd"] = raw.price_diff
    c["price_flag_site_invalid"] = raw.is_price_not_valid.astype(bool)
    c["price_text_check"] = PC.text_check(text, c.price_vnd)   # audit of the target (metadata, not a feature); counts in tables/price_text_check.csv
    low = price < 100e6
    md.append("## 2. Price\n"
              "- `price` kept as `price_vnd`; `original_price`, `price_diff` kept (earlier price of the same listing); "
              f"the site's flag `is_price_not_valid` kept as a flag ({int(raw.is_price_not_valid.sum())} listings), nothing dropped on it here.\n"
              "- `price_string` and `price_million_per_m2` dropped: both are computed from `price` (and `size`) by the site.\n"
              f"- Prices below 100 million: {int(low.sum())}.  A price is multiplied by 1,000 only when the text itself states the same "
              f"number in `tỷ` (the seller typed billions into a box read as millions): {int(slip.sum())} fixed.\n"
              "- Left as typed, to be decided together with the other extreme prices after the merge (that needs the price "
              "distribution, which is not looked at in this step): the remaining prices below 100 million and "
              f"{int((price >= 200e9).sum())} prices of 200 billion or more.  The site's flag marks none of them.\n"
              "- `price_text_check`: the price stated in the text against `price_vnd` "
              "(`match (<=5%)`, `differs 5-50%`, `differs >50%`, `unit (~1000x)`, or no single text price: `no_amount`, `no_total`, "
              "`ambiguous`).  An audit flag of the target (metadata, not a feature), computed on every listing; the price is not changed; counts in `tables/price_text_check.csv`.\n")
    i = raw.index[low & showable]
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "price field (million)": in_m[i], "'x tỷ' numbers in text": ty[i].map(lambda v: v[:4]),
                                "price_vnd after": c.price_vnd[i].map(lambda v: f"{v:,.0f}"), "site flag": c.price_flag_site_invalid[i], "title": c.title[i].str[:60].str.replace("|", "/")})))

    # ------------------------------------------------------------------ 3. coded columns
    c["house_type"] = raw.house_type.map(HOUSE)
    c["house_type_std"] = c.house_type.map(ht.BOX)            # common label: villa and terraced house are one group
    c["house_type_std_src"] = np.where(c.house_type_std.notna(), "box", "")
    c["legal_status"] = raw.property_legal_document.map(LEGAL)
    c["direction"] = raw.direction.map(DIRECTION)
    c["furnishing"] = raw.furnishing_sell.map(FURNISH)   # four site labels here; collapsed to Full / Basic in step 3b
    ticks = raw.pty_characteristics.fillna("[]").map(lambda s: set(json.loads(s)))
    for code, name in TICKS.items():
        c[name] = ticks.map(lambda s, k=code: k in s)
    c["project_name"] = raw.pty_project_name
    c["is_business_account"] = raw.company_ad.astype("boolean")   # true or empty: the raw never says false, so empty = not marked
    unk = {k: int((raw[k].notna() & c[v].isna()).sum()) for k, v in
           [("house_type", "house_type"), ("property_legal_document", "legal_status"), ("direction", "direction"), ("furnishing_sell", "furnishing")]}
    md.append("## 3. Coded columns -> labels\n"
              "Codes are replaced by the site's own labels (read from `feature_params`). Empty stays empty.\n\n"
              + tbl(pd.DataFrame({"column": ["house_type", "legal_status", "direction", "furnishing"],
                                  "filled": [int(c[k].notna().sum()) for k in ["house_type", "legal_status", "direction", "furnishing"]],
                                  "codes without a label": list(unk.values()),
                                  "values": [c[k].value_counts().to_dict() for k in ["house_type", "legal_status", "direction", "furnishing"]]}))
              + "\n`pty_characteristics` (a list of ticked boxes) becomes one true/false column per box: "
              + ", ".join(f"`{n}` {int(c[n].sum()):,}" for n in TICKS.values()) + ".  **false = not ticked**, not a denial: "
              "a seller who says nothing and a seller for whom the fact is false look the same.\n"
              f"\n`company_ad` -> `is_business_account`: true {int(c.is_business_account.sum()):,}, empty {int(c.is_business_account.isna().sum()):,}.  "
              "The raw file never holds false (the key is absent), so empty = not marked; it is not turned into false.\n")

    # 3b. empty legal status / direction / furnishing -> read from the text
    def ctx(k, m, pad=25):
        return ("…" + text[k][max(0, m.start() - pad):m.end() + pad] + "…").replace("|", "/") if m is not None else ""

    def crosstab(t, f, m):
        x = pd.crosstab(t[m].rename("text says"), f[m].rename("box"))
        x["text = box"] = [f"{x.loc[r, r] / x.loc[r].sum():.0%}" if r in x.columns else "" for r in x.index]
        return tbl(x.reset_index())

    lg = text.map(tp.legal)
    lg_t, lg_m = lg.map(lambda x: x[0]), lg.map(lambda x: x[1])
    dr = text.map(tp.direction)
    dr_t, dr_m = dr.map(lambda x: x[0]), dr.map(lambda x: x[1])
    fu = text.map(tp.furnish_level)
    fu_t, fu_m = fu.map(lambda x: x[0]), fu.map(lambda x: x[1])
    b_lg, b_dr, b_fu = c.legal_status.notna() & lg_t.notna(), c.direction.notna() & dr_t.notna(), c.furnishing.notna() & fu_t.notna()
    f_lg, f_dr = c.legal_status.isna() & lg_t.notna(), c.direction.isna() & dr_t.notna()
    ag_fu4 = (fu_t[b_fu] == c.furnishing[b_fu]).mean()
    ag_fu2 = (fu_t[b_fu].map(tp.FURNISH2) == c.furnishing[b_fu].map(tp.FURNISH2)).mean()
    x_lg, x_fu = crosstab(lg_t, c.legal_status, b_lg), crosstab(fu_t, c.furnishing, b_fu)
    ag_lg, ag_dr = (lg_t[b_lg] == c.legal_status[b_lg]).mean(), (dr_t[b_dr] == c.direction[b_dr]).mean()
    n_lg0, n_dr0, n_fu0 = int(c.legal_status.isna().sum()), int(c.direction.isna().sum()), int(c.furnishing.isna().sum())
    c["legal_status_src"] = np.where(c.legal_status.notna(), "field", np.where(f_lg, "text", ""))
    c["direction_src"] = np.where(c.direction.notna(), "field", np.where(f_dr, "text", ""))
    c.loc[f_lg, "legal_status"], c.loc[f_dr, "direction"] = lg_t[f_lg], dr_t[f_dr]
    box4, box2, text2 = c.furnishing.copy(), c.furnishing.map(tp.FURNISH2), fu_t.map(tp.FURNISH2)
    f_fu = box2.isna() & text2.notna()
    c["furnishing"] = box2.where(box2.notna(), text2)
    c["furnishing_src"] = np.where(box2.notna(), "field", np.where(f_fu, "text", ""))
    md.append("### 3b. Empty legal status, direction, furnishing -> read from the text\n"
              "A box that the seller filled is never changed.  Each extractor is first checked on the listings where the box is filled "
              "AND the text says something.\n\n"
              f"**Legal status** — empty {n_lg0:,}; text = box in {ag_lg:.1%} of {int(b_lg.sum()):,}; filled {int(f_lg.sum()):,} "
              f"({lg_t[f_lg].value_counts().to_dict()}); still empty {int(c.legal_status.isna().sum()):,}.  `legal_status_src` = field / text.\n\n"
              + x_lg +
              "\nReading: the overall rate hides the classes — the last column gives the agreement of each one.  `sổ hồng riêng`, `shr`, `sổ đỏ` … are safe.  "
              "`sổ chung / vi bằng / giấy tay` agree less, and reading the disagreements shows mostly sellers who ticked `Đã có sổ` while writing "
              "`sổ chung 3 căn` or `mua bán vi bằng` — the text is the more exact of the two.  The reader gives a label only when the text points one way: "
              "comparisons and denials of a weak title (`rẻ hơn giấy tay`, `không phải vi bằng`) are dropped; `chưa / không có sổ` -> `Không có sổ`; "
              "`sắp có sổ`, `đang làm sổ` -> `Đang chờ sổ`; an own title written next to a shared one or a hand-written paper "
              f"(`mỗi nhà 1 sổ hồng riêng - đồng sở hữu - vi bằng`) -> nothing.  Text with legal words but no label: "
              f"{int((lg_t.isna() & text.str.contains(tp._LG_OWN) & text.str.contains(tp._LG_SHARED.pattern + '|' + tp._LG_HAND.pattern)).sum())} listings.\n\n"
              f"**Direction** — empty {n_dr0:,}; text = box in {ag_dr:.1%} of {int(b_dr.sum()):,}; filled {int(f_dr.sum()):,} "
              f"(only when the text names exactly one direction after `hướng`); still empty {int(c.direction.isna().sum()):,}.  `direction_src` = field / text.\n\n"
              f"**Furnishing** — empty {n_fu0:,}.  The four levels can NOT be read from the text: text = box in only {ag_fu4:.1%} of {int(b_fu.sum()):,}, "
              "because sellers who write the same words (`full nội thất`) tick `cao cấp` or `đầy đủ` about equally —\n\n"
              + x_fu +
              f"\nCollapsed to two levels the text agrees with the box in {ag_fu2:.1%}.  So `furnishing` has two values: **Full** (nội thất đầy đủ or "
              "cao cấp) and **Basic** (hoàn thiện cơ bản or bàn giao thô); empty = no information.  The box is used when filled, else the text: "
              f"{int(f_fu.sum()):,} filled from text ({int((text2[f_fu] == 'Full').sum()):,} Full, {int((text2[f_fu] == 'Basic').sum()):,} Basic); "
              f"still empty {int(c.furnishing.isna().sum()):,}.  `furnishing_src` = field / text.  Final: {c.furnishing.value_counts().to_dict()}.\n")
    i = np.concatenate([pick(f_lg & (lg_t == "Đã có sổ"), 2), pick(f_lg & (lg_t != "Đã có sổ"), 3), pick(f_dr, 3),
                        pick(f_fu & (text2 == "Full"), 2), pick(f_fu & (text2 == "Basic"), 2), pick(box4.notna(), 2)])
    md.append(tbl(pd.DataFrame({
        "record": c.record_id[i], "legal box": raw.property_legal_document[i].map(LEGAL), "text (legal)": [ctx(k, lg_m[k], 18) for k in i],
        "legal_status after": c.legal_status[i], "direction box": raw.direction[i].map(DIRECTION), "text (direction)": [ctx(k, dr_m[k], 12) for k in i],
        "direction after": c.direction[i], "furnishing box": box4[i], "text (furnishing)": [ctx(k, fu_m[k], 15) for k in i],
        "furnishing after": c.furnishing[i]}).fillna("")))

    # ------------------------------------------------------------------ 4. land area, width, length
    dims = text.map(tp.dims)
    areas = text.map(tp.areas)
    S, W, L = raw["size"].copy(), raw.width.copy(), raw.length.copy()
    s_src = pd.Series(np.where(S.notna(), "field", ""), index=raw.index)
    wl_src = pd.Series(np.where(W.notna() & L.notna(), "field", ""), index=raw.index)

    # 4a. land area empty
    m_wl = S.isna() & W.notna() & L.notna()
    S[m_wl], s_src[m_wl] = (W * L)[m_wl], "width x length"
    n_area_text = int((S.isna() & (areas.map(len) > 0)).sum())
    md.append("## 4. Land area, width, length\n"
              "`size` is the land area (width x length is within 10% of it in 86% of listings that give all three).\n\n"
              f"### 4a. Land area empty: {int(raw['size'].isna().sum())}\n"
              f"- filled with width x length when both are given: {int(m_wl.sum())}\n"
              f"- still empty: {int(S.isna().sum())}, of which {n_area_text} write an area in the text -> nothing to recover from; "
              "these listings are dropped in step 9 (land area cannot be determined).\n")
    i = np.concatenate([pick(m_wl, 4), pick(S.isna(), 3)])
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "size": raw["size"][i], "width": raw.width[i], "length": raw.length[i],
                                "land area after": S[i], "from": s_src[i], "text": text[i].map(lambda t: snip(t, tp._AREA)),
                                "title": c.title[i].str[:50].str.replace("|", "/")})))

    # 4b. width x length contradicts the land area
    have = W.notna() & L.notna() & S.notna() & (s_src == "field")
    ratio = W * L / S
    conflict = have & ~ratio.between(LO, HI)
    wb = pd.cut(ratio[have], [0, LO, 0.9, 1.1, HI, np.inf]).value_counts(normalize=True).sort_index()
    irr = c.tick_wider_at_back | c.tick_narrower_at_back
    wb_irr = pd.cut(ratio[have & irr], [0, LO, 0.9, 1.1, HI, np.inf]).value_counts(normalize=True).sort_index()
    cls = pd.Series("", index=raw.index)
    prop = pd.DataFrame({"land": S, "width": W, "length": L, "floor_from_size": np.nan})
    for k in raw.index[conflict]:
        g, land, w2, l2 = wl_class(S[k], W[k], L[k], dims[k], areas[k])
        cls[k] = WL_CLASS[g]
        prop.loc[k, ["land", "width", "length"]] = [land, w2, l2]
        if g == "B":
            prop.loc[k, "floor_from_size"] = S[k]
    c["wl_conflict"] = cls
    md.append(f"### 4b. Width x length contradicts the land area: {int(conflict.sum())} of {int(have.sum()):,} listings that give all three\n"
              f"A contradiction = width x length outside [{LO}, {HI}] x land area.  Why these limits separate typing errors from "
              "irregular plots: share of listings by (width x length) / area —\n\n"
              + tbl(pd.DataFrame({"(w x l) / area": wb.index.astype(str), "all listings": (wb.values * 100).round(1),
                                  "listings that tick 'nở hậu' or 'tóp hậu'": (wb_irr.values * 100).round(1)}))
              + "\nIrregular plots move the ratio a little (more of them sit in 0.5–0.9 and 1.1–1.8) but they are not more "
              "frequent beyond the limits, so a ratio beyond the limits is not explained by plot shape.\n\n"
              "Each contradiction is classified by what the seller's own text says:\n\n"
              + tbl(cls[conflict].value_counts().sort_index().rename_axis("class").reset_index(name="listings"))
              + "\nHandling:\n"
              "- **A**: typing error in the area -> land area = width x length (the text writes the same two sides, and either the area box just repeats "
              "one side or the text gives an area that fits the sides).\n"
              "- **B**: typing error in the area -> land area = width x length (the text calls the number in the box floor / usable area; floor area is not kept).\n"
              "- **C**: typing error in the sides -> keep the area; width, length = the pair written in the text whose product fits the area, else empty.\n"
              "- **D, E, F**: the land area cannot be determined (the text supports only the sides, or both, or says nothing) -> drop the listing.  "
              f"Why not simply trust the area box there: among the contradictions that the text does settle, the area box is the wrong one in "
              f"{int(cls.str[:1].isin(['A', 'B']).sum())} and the sides in {int((cls.str[:1] == 'C').sum())}.\n")
    for g in sorted(cls[conflict].unique()):
        i = pick(cls == g, 6)
        md.append(f"**{g}** — {int((cls == g).sum())} listings\n\n" + tbl(pd.DataFrame({
            "record": c.record_id[i], "size": S[i], "width": W[i], "length": L[i], "living_size": raw.living_size[i],
            "floors": raw.floors[i], "pairs in text": dims[i].map(lambda d: d[:3]), "areas in text": areas[i].map(lambda a: a[:4]),
            "proposed": [("DROP" if g[0] in "DEF" else f"land {prop.land[k]:g}, w {prop.width[k]:g}, l {prop.length[k]:g}"
                          + (f", floor {prop.floor_from_size[k]:g}" if g[0] == "B" else "")) for k in i],
            "title": c.title[i].str[:55].str.replace("|", "/")})))
    drop_conflict = pd.Series(False, index=raw.index)
    ok = conflict & cls.str[:1].isin(list(WL_HANDLED))
    chg_s = ok & (prop.land != S)
    chg_wl = ok & ((prop.width.fillna(-1) != W.fillna(-1)) | (prop.length.fillna(-1) != L.fillna(-1)))   # either side
    S[chg_s], s_src[chg_s] = prop.land[chg_s], "width x length"
    wl_src[chg_wl] = np.where(prop.width[chg_wl].notna(), "text", "")
    W[chg_wl], L[chg_wl] = prop.width[chg_wl], prop.length[chg_wl]
    drop_conflict = ok & cls.str[:1].isin(list("DEF"))

    # 4c. width / length empty -> completed from the pair written in the text, if it fits the land area and any box value
    n_w_empty = int((W.isna() | L.isna()).sum())
    both = have & ~conflict & (dims.map(len) > 0)
    agree = np.mean([pair_in(dims[k], W[k], L[k]) for k in raw.index[both]])
    W0, L0 = W.copy(), L.copy()
    W, L, how = fill_sides(S, W, L, dims)
    m_fill = how != ""
    wl_src[m_fill] = how[m_fill].map(WL_SRC)
    md.append(f"### 4c. Width or length empty: {n_w_empty:,}\n"
              f"- Check of the extractor: on {int(both.sum()):,} listings that give width and length AND write a pair such as `4x15` "
              f"in the text, the field pair is one of the text pairs in {agree:.1%}.\n"
              f"- A text pair is used only if its product is within [{FIT_LO}, {FIT_HI}] x land area (first number = width).  "
              "A value typed in a box is never replaced by a different value:\n\n"
              + tbl(pd.DataFrame([
                  ["both boxes empty, a pair in the text fits", "both sides from the text", int((how == "text").sum())],
                  ["one box filled, a fitting pair has the same value on that side", "box kept, the empty side added (`field+text`)", int((how == "field+text").sum())],
                  ["one box filled, a fitting pair has that value on the other side", "the pair in the text's order: the seller typed it in the wrong box", int((how == "moved").sum())],
                  ["one box filled, no fitting pair contains it", "box kept, the other side stays empty (`field (one side)`)", int((how == "kept").sum())],
                  ["one box filled with a value that leaves < 1.5 m for the other side", "typing error -> emptied (then filled from the text if a pair fits)", int((how == "impossible").sum())],
              ], columns=["case", "handling", "listings"]))
              + f"\n- Still empty (one side or both): {int((W.isna() | L.isna()).sum()):,}.\n")
    i = np.concatenate([pick(how == "text", 3), pick(how == "field+text", 3), pick(how == "moved", 3), pick((how == "kept") & (dims.map(len) > 0), 3), pick(how == "impossible", 3)])
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "land area": S[i], "width box": raw.width[i], "length box": raw.length[i],
                                "pairs in text": dims[i].map(lambda p: p[:3]), "width after": W[i], "length after": L[i], "case": how[i]})))
    c["land_area_m2"], c["land_area_src"] = S, s_src
    c["width_m"], c["length_m"], c["width_length_src"] = W, L, wl_src

    # ------------------------------------------------------------------ 5. floor area, floors, bedrooms, toilets
    md.append("## 5. Floors, bedrooms, toilets\n"
              "### 5a. Floor area (`living_size`)\n"
              f"Filled in {raw.living_size.notna().mean():.0%} of listings, but weak: it equals the land area exactly in "
              f"{int((raw.living_size == raw['size']).sum()):,} of {int(raw.living_size.notna().sum()):,} filled boxes (sellers copy the land area).  "
              "Used for `floor_area_m2` only after the checks of step 6d.\n")

    fl_t = text.map(tp.floors)
    t_val, t_pat = fl_t.map(lambda x: x[0]), fl_t.map(lambda x: x[1])
    lau_n = text.map(lambda t: (lambda m: float(m.group(1)) + 1 if m else np.nan)(tp._LAU.search(t))).where(t_pat == "lau")   # N + 1, for the table only
    permit = text.map(lambda t: any(tp._FUTURE.search(t[max(0, m.start() - 48):m.start()]) for rx in (tp._TRET_LAU, tp._TANG) for m in rx.finditer(t)))
    F = raw.floors.copy()
    bad_f = (F < 1) | (F > 20)
    okf = F.between(1, 20)
    rows = []
    for p, lab, v in [("tret_lau", "'trệt … N lầu' -> N + 1", t_val), ("tang", "'N tầng' / 'N tấm' -> N", t_val),
                      ("tret_lau0", "'trệt lầu' with no number -> 2", t_val), ("cap4", "'cấp 4' / 'nhà trệt' -> 1", t_val),
                      ("lau", "'N lầu' without 'trệt' (if read as N + 1)", lau_n)]:
        m = okf & (t_pat == p)
        d = F[m] - v[m]
        rows.append([lab, int(m.sum()), f"{(d == 0).mean():.1%}", f"{(d == -1).mean():.1%}", f"{(d == 1).mean():.1%}",
                     f"{(d.abs() > 1).mean():.1%}", int(((F.isna() | bad_f) & (t_pat == p)).sum())])
    tang_n = text.map(lambda t: (lambda m: float(m.group(1)) if m else np.nan)(tp._TANG.search(t)))
    tl = (t_pat == "tret_lau") & tang_n.between(1, 20)
    F[bad_f] = np.nan
    m_f = F.isna() & t_val.notna()                       # 'N lầu' alone, a permit, or 'cấp 4' next to a floor count give no value
    m_fix = okf & (t_pat == "tret_lau") & (t_val != F)   # only the explicit 'trệt … N lầu' of the standing house overrides a box
    diff = (raw.floors - t_val).where(m_fix)
    f_src = pd.Series(np.where(F.notna(), "field", ""), index=raw.index)
    F[m_f], f_src[m_f] = t_val[m_f], "text_" + t_pat[m_f]
    F[m_fix], f_src[m_fix] = t_val[m_fix], "text_fix"
    c["floors"], c["floors_src"] = F, f_src
    md.append(f"### 5b. Floors\n"
              "Convention: **floors = ground floor + upper floors** (`1 trệt 2 lầu` = 3).  Mezzanine (lửng), rooftop terrace (sân thượng), tum and "
              "basement are not counted; `cấp 4` = 1.  Only the house **as it stands** is read: a floor count introduced by a permit or a possibility "
              "(`giấy phép xây dựng 5 tầng`, `xây được trệt 3 lầu`, `tiện xây mới 6 tầng`, `móng 4 tầng`) is skipped "
              f"({int(permit.sum()):,} listings have such a phrase).\n"
              f"- Impossible values -> empty: 0 ({int((raw.floors == 0).sum())}) or above 20 ({int((raw.floors > 20).sum())}).\n"
              "- How the box compares with the text, on listings where the box is valid and the text has the pattern:\n\n"
              + tbl(pd.DataFrame(rows, columns=["pattern (value read)", "listings with both", "box = text", "box = text − 1", "box = text + 1",
                                                "further apart", "empty boxes with the pattern"]))
              + "\n- `trệt … N lầu` names the ground floor, so the count is explicit, yet sellers type the box three ways: N + 1, N (ground floor "
              "left out) or N + 2 (rooftop terrace or mezzanine counted).  **When the text writes `trệt … N lầu` about the standing house, floors = N + 1 "
              f"and the box is overwritten**: {int(m_fix.sum()):,} boxes changed ({int((diff == -1).sum()):,} were N, {int((diff == 1).sum()):,} were N + 2, "
              f"{int((diff.abs() > 1).sum()):,} further apart), `floors_src` = `text_fix`.\n"
              f"- Empty ({int(raw.floors.isna().sum() + bad_f.sum()):,}) -> filled from the text: {int(m_f.sum()):,} "
              f"({f_src[m_f].value_counts().to_dict()}); still empty {int(F.isna().sum()):,}.\n"
              "- No value is taken from the text, and no box is touched, when: (1) the text writes `N lầu` without `trệt` — the box is N as often as "
              f"N + 1 (last row of the table), so N + 1 is not assumed ({int(((t_pat == 'lau') & ~okf).sum()):,} empty boxes stay empty); (2) the text writes "
              f"`cấp 4` next to a floor count that is not a permit ({int((t_pat == 'conflict').sum()):,} listings, e.g. two buildings on the plot).\n"
              "- Limit that stays: a box, or an `N tầng` in the text, with no `trệt … N lầu` beside it cannot be checked — and where the text "
              f"writes both ({int(tl.sum()):,} listings), `N tầng` equals trệt + lầu in {(tang_n[tl] == t_val[tl]).mean():.1%} and is one higher in "
              f"{(tang_n[tl] == t_val[tl] + 1).mean():.1%} (the seller counts the terrace or the mezzanine as a `tầng`).\n")
    i = np.concatenate([pick(diff == -1, 4), pick(diff == 1, 4), pick(diff.abs() > 1, 4)])
    md.append("Boxes overwritten by `trệt … N lầu`:\n\n" + tbl(pd.DataFrame({
        "record": c.record_id[i], "floors box": raw.floors[i], "text": text[i].map(lambda t: snip(t, tp._TRET_LAU, 28)),
        "floors after": F[i], "from": f_src[i]})))
    i = np.concatenate([pick(bad_f, 4), pick(m_f & ~bad_f & (t_pat == "tret_lau"), 2), pick(m_f & ~bad_f & (t_pat == "tang"), 2),
                        pick(m_f & ~bad_f & (t_pat == "tret_lau0"), 2), pick(m_f & ~bad_f & (t_pat == "cap4"), 2)])
    md.append("Empty or impossible boxes:\n\n" + tbl(pd.DataFrame({
        "record": c.record_id[i], "floors box": raw.floors[i], "size": raw["size"][i], "length": raw.length[i],
        "text": [snip(text[k], tp._TRET_LAU) or snip(text[k], tp._TANG) or snip(text[k], tp._TRET_LAU0) or snip(text[k], tp._CAP4) for k in i],
        "floors after": F[i], "from": f_src[i]})))
    i = np.concatenate([pick(permit & (t_pat == "cap4"), 3), pick(permit & (t_pat == ""), 2), pick(t_pat == "conflict", 3), pick((t_pat == "lau") & ~okf, 2)])
    md.append("Text that gives no floor count, or only the standing `cấp 4` (the box, if any, is kept):\n\n" + tbl(pd.DataFrame({
        "record": c.record_id[i], "floors box": raw.floors[i],
        "text": [snip(text[k], tp._FUTURE.pattern[:-1] and re.compile(tp._FUTURE.pattern[:-1]), 30) or snip(text[k], tp._CAP4, 30) or snip(text[k], tp._LAU, 30) for k in i],
        "pattern": t_pat[i], "floors after": F[i], "from": f_src[i]})))

    bt, wt = text.map(tp.bedrooms), text.map(tp.toilets)
    B, T = raw.rooms.copy(), raw.toilets.copy()
    mb, mt = B.between(1, 10) & bt.notna(), T.between(1, 6) & wt.notna()
    ag_b, ag_t = (bt[mb] == B[mb]).mean(), (wt[mt] == T[mt]).mean()
    t7 = wt[(T == 7) & wt.notna()]
    fb, ft = B.isna() & bt.notna(), T.isna() & wt.notna()
    b_src = pd.Series(np.where(B.notna(), "field", ""), index=raw.index)
    t_src = pd.Series(np.where(T.notna(), "field", ""), index=raw.index)
    B[fb], b_src[fb] = bt[fb], "text"          # the text gives the exact number: no cap
    T[ft], t_src[ft] = wt[ft], "text"
    # the box at its cap (11 = 'more than 10', 7 = '7 or more') is only a lower bound: an exact number in the text at or above the cap replaces it
    ob, ot = (raw.rooms == 11) & (bt >= 11), (raw.toilets == 7) & (wt >= 7)
    B[ob], b_src[ob] = bt[ob], "text (box at cap)"
    T[ot], t_src[ot] = wt[ot], "text (box at cap)"
    c["bedrooms"], c["bedrooms_src"], c["bedrooms_is_more_than_10"] = B, b_src, (raw.rooms == 11) & ~ob
    c["toilets"], c["toilets_src"], c["toilets_is_7_or_more"] = T, t_src, (raw.toilets == 7) & ~ot
    md.append("### 5c. Bedrooms and toilets\n"
              f"- `rooms` = 11 is the site's choice 'nhiều hơn 10 phòng' ({int((raw.rooms == 11).sum())} listings): a lower bound.  When the text writes "
              f"a number of 11 or more, that exact number is used ({int(ob.sum())}, `bedrooms_src` = `text (box at cap)`); otherwise 11 is kept with the flag "
              f"`bedrooms_is_more_than_10` ({int(c.bedrooms_is_more_than_10.sum())}; the text says fewer than 11 in {int(((raw.rooms == 11) & (bt < 11)).sum())}, "
              "nothing in the rest).\n"
              f"- `toilets` stops at 7.  Of the {len(t7)} listings with 7 that also write a number in the text, {int((t7 == 7).sum())} write 7 and "
              f"{int((t7 > 7).sum())} write 8 to 20, so 7 means '7 or more'.  Same rule: the exact text number of 7 or more is used ({int(ot.sum())}); "
              f"otherwise 7 is kept with the flag `toilets_is_7_or_more` ({int(c.toilets_is_7_or_more.sum())}).\n"
              "- A number read from the text for an empty box is kept as written (no cap at 11 / 7 any more); no clipping and no "
              "outlier removal at this stage.\n"
              f"- Check of the extractors: bedrooms text = field in {ag_b:.1%} of {int(mb.sum()):,}; toilets {ag_t:.1%} of {int(mt.sum()):,}.\n"
              f"- Bedrooms empty {int(raw.rooms.isna().sum()):,} -> filled from text {int(fb.sum()):,}.  "
              f"Toilets empty {int(raw.toilets.isna().sum()):,} -> filled from text {int(ft.sum()):,}.\n")
    i = np.concatenate([pick(fb, 3), pick(ft, 4)])
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "rooms before": raw.rooms[i], "toilets before": raw.toilets[i],
                                "text (bedrooms)": text[i].map(lambda t: snip(t, tp._BED, 12)), "text (toilets)": text[i].map(lambda t: snip(t, tp._WC, 12)),
                                "bedrooms after": B[i], "toilets after": T[i]})))

    # ------------------------------------------------------------------ 6. access: house type, car access, road width (three separate facts)
    car = text.map(tp.car_access)
    car_t, car_k = car.map(lambda x: x[0]), car.map(lambda x: x[1])
    tick = c.tick_car_alley
    against = tick & car_k.isin(["no", "near", "both"])       # the tick says car alley, the text says otherwise or only 'near'
    ca = pd.Series(None, index=raw.index, dtype=object)
    ca[(car_k == "yes") | (tick & (car_k == ""))] = True
    ca[(car_k == "no") & ~tick] = False
    c["car_access"] = ca
    c["car_access_src"] = np.where(against, "", np.where(tick & (car_k == "yes"), "tick+text", np.where(tick, "tick", np.where(car_k.isin(["yes", "no"]), "text", ""))))
    rw = text.map(tp.road_width)
    c["road_width_m"], c["road_width_word"] = rw.map(lambda x: x[0]), rw.map(lambda x: x[1])
    xt = pd.crosstab(c.house_type, c.car_access.map({True: "car can reach", False: "motorbike only"}).fillna("not stated"))
    xr = c.groupby("house_type").road_width_m.agg(["count", "median"]).rename(columns={"count": "road width found", "median": "median (m)"})
    md.append("## 6. Access to the house: three separate facts\n"
              "- `house_type`: what the seller chose on the form (step 3).  Not changed, not merged with anything.\n"
              "- `car_access`: can a car reach **the house itself**.  True when the seller ticked `Hẻm xe hơi` or the text says so (hẻm xe hơi, hxh, "
              "ô tô vào tận nhà, ô tô đỗ cửa …); false when the text says it cannot (`không phải hẻm xe hơi`, `hẻm ba gác`, `ngõ xe máy`); empty when "
              "nothing is said.  A car road NEAR the house is not access (`cách hẻm xe hơi 20m`, `20m ra hxh`, `ô tô đỗ cách nhà 50m`, `ô tô đỗ đầu ngõ`): "
              f"such a phrase alone decides nothing ({int((car_k == 'near').sum()):,} listings).  Text that says both yes and no -> empty "
              f"({int((car_k == 'both').sum())}).  Tick against text -> empty, the tick does not win: {int(against.sum())} listings "
              f"(text says no {int((tick & (car_k == 'no')).sum())}, only a car road nearby {int((tick & (car_k == 'near')).sum())}, both {int((tick & (car_k == 'both')).sum())}).  "
              "A street-front house is NOT assumed to have car access, and no tick is NOT 'no'.  `car_access_src` tells which.\n"
              "- `road_width_m`: width of the road or alley in front as it is today, read from the text only (the form has no such box), with the word it "
              "was attached to in `road_width_word` (đường, hẻm, ngõ, kiệt).  Not read: `lộ giới` (the planned width), a distance to another road "
              "(`cách đường 20m`, `ra hẻm 6m`), a road to be opened (`quy hoạch mở đường 20m`), the pavement (`lề đường 3m`).\n"
              "- `is_main_street` is not carried over (meaning unknown).\n\n"
              + tbl(xt.reset_index()) + "\n" + tbl(xr.reset_index())
              + f"\nSource of car_access: {c.car_access_src.replace('', 'none').value_counts().to_dict()}.\n")
    i = np.concatenate([pick((c.car_access_src == "text") & (car_k == "yes"), 2), pick((car_k == "no") & ~tick, 2), pick(car_k == "near", 3),
                        pick(against, 3), pick(c.road_width_m.notna(), 4)])
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "house_type": c.house_type[i], "tick hẻm xe hơi": tick[i],
                                "text (car)": [snip(text[k], {"no": tp._CAR_NO, "near": tp._CAR_NEAR}.get(car_k[k], tp._CAR), 15) for k in i],
                                "text reads": car_k[i], "car_access": c.car_access[i], "text (road)": text[i].map(lambda t: snip(t, tp._ROAD, 12)),
                                "road_width_m": c.road_width_m[i], "word": c.road_width_word[i]})))

    # ------------------------------------------------------------------ 6b. six extra facts read from the text
    def tri(fn):
        r = text.map(fn)
        return r.map(lambda x: x[0]).astype(object), r.map(lambda x: x[1])

    el_v, el_m = tri(tp.elevator)
    co_v, co_m = tri(tp.corner)
    ro_v, ro_m = tri(tp.rooftop)
    me_v, me_m = tri(tp.mezzanine)
    cd_t, cd_m = tri(tp.condition)
    hc_t, hc_m = tri(tp.completion)
    nat, no_hc = c.tick_dilapidated, c.tick_no_completion_cert
    cond = cd_t.copy()
    cond[nat & (cd_t != "new")] = "old"          # the seller ticked 'nhà nát' and the text does not call the house new
    cond[nat & (cd_t == "new")] = None           # tick and text disagree -> not decided
    hc = hc_t.copy()
    hc[no_hc & hc_t.isna()] = False              # the seller ticked 'chưa hoàn công'
    hc[no_hc & (hc_t == True)] = None            # noqa: E712  tick and text disagree -> not decided
    c["condition"], c["corner_or_two_fronts"], c["has_elevator"] = cond, co_v, el_v
    c["has_rooftop"], c["has_mezzanine"], c["completion_cert"] = ro_v, me_v, hc

    def vc(s):
        return ", ".join(f"{k}: {v:,}" for k, v in s.map(lambda x: "empty" if x is None or x != x else str(x)).value_counts().items())

    md.append("## 6b. Six extra facts read from the text\n"
              "Agreed list: house condition, corner / two frontages, elevator, rooftop terrace, mezzanine, completion certificate (hoàn công).  "
              "A value is set only when the seller states it about the house as it stands; **silence stays empty, never false**.  False needs a denial "
              "(`không có sân thượng`); a possibility (`có thể làm sân thượng`), a neighbour (`kế căn góc`) or text that says both -> empty.\n\n"
              + tbl(pd.DataFrame([
                  ["condition", "new / old / empty", vc(cond),
                   "new: `mới xây`, `nhà mới`, `mới 100%` … said of the house (not of the furniture: `nội thất mới 100%`, `máy lạnh mới keng` are ignored); "
                   "old: tick `nhà nát`, or `nhà cũ`, `nhà nát`, `cấp 4 cũ`, `nhà xuống cấp`; "
                   "text saying both, or tick against text -> empty; slogans (`tiện xây mới`, `bán đất tặng nhà`, `bán giá đất`) decide nothing"],
                  ["corner_or_two_fronts", "true / false / empty", vc(co_v), "`căn góc`, `lô góc`, `2 mặt tiền`, `2 mặt hẻm` … (`2 mặt thoáng` alone is not used; `kế / sát / cách căn góc` is another house)"],
                  ["has_elevator", "true / false / empty", vc(el_v), "`thang máy`; false when the text says a shaft is only prepared (`ô chờ thang máy`, `có thể lắp thang máy`) or `không thang máy`"],
                  ["has_rooftop", "true / false / empty", vc(ro_v), "`sân thượng`, or `st` written after the floors (`trệt 2 lầu st`); `có thể làm sân thượng` decides nothing"],
                  ["has_mezzanine", "true / false / empty", vc(me_v), "`lửng`, `gác suốt / đúc / gỗ / xép`, `có gác`; `có thể làm gác lửng` decides nothing"],
                  ["completion_cert", "true / false / empty", vc(hc), "true: the text states it (`đã hoàn công`, `sổ hồng hoàn công đầy đủ`); false: tick `chưa hoàn công`, or `chưa hoàn công`, "
                   "`đang làm (thủ tục) hoàn công`; an offer or a cost (`hỗ trợ hoàn công`, `bao hoàn công`, `làm hoàn công`) decides nothing; tick against text -> empty"],
              ], columns=["column", "values", "listings", "rule"]))
              + f"\nChecks against the two ticks: of {int(nat.sum())} listings that tick `nhà nát`, the text says old in {int((nat & (cd_t == 'old')).sum())}, "
              f"new in {int((nat & (cd_t == 'new')).sum())} (left empty), nothing in {int((nat & cd_t.isna()).sum())}.  "
              f"Of {int(no_hc.sum())} that tick `chưa hoàn công`, the text says done in {int((no_hc & (hc_t == True)).sum())} (left empty), "  # noqa: E712
              f"not done in {int((no_hc & (hc_t == False)).sum())}, nothing in {int((no_hc & hc_t.isna()).sum())}.\n")  # noqa: E712
    ex = []
    for col, v, m, want in [("condition", cond, cd_m, "new"), ("condition", cond, cd_m, "old"), ("corner_or_two_fronts", co_v, co_m, True),
                            ("has_elevator", el_v, el_m, True), ("has_elevator", el_v, el_m, False), ("has_rooftop", ro_v, ro_m, True),
                            ("has_mezzanine", me_v, me_m, True), ("completion_cert", hc, hc_m, True), ("completion_cert", hc, hc_m, False)]:
        for k in pick((v == want) & m.notna(), 3):
            ex.append([c.record_id[k], col, ctx(k, m[k], 30), want])
    md.append(tbl(pd.DataFrame(ex, columns=["record", "column", "text", "value"])))

    # ------------------------------------------------------------------ 6d. six more attributes (extra_fields.py)
    E, steps = X.derive(text, c.house_type_std, c.land_area_m2, c.floors, c.car_access, c.tick_wider_at_back, c.tick_narrower_at_back,
                        raw.living_size)
    for k in E.columns:
        c[k] = E[k]
    md.append(STEP_6D)
    i_6d = len(md)
    md.append("")          # the step counts, filled in at the end (on the rows kept)
    ex = []
    for col, rd in [("plot_shape", "plot_shape"), ("floor_area_m2", "floor_area"), ("alley_through", "alley_through"),
                    ("dist_to_frontage_m", "dist_to_frontage"), ("wide_access", "wide_access"), ("car_parking_in_house", "car_parking")]:
        src = c.get(col.replace("_m2", "") + "_src") if col in ("plot_shape", "floor_area_m2") else None
        m = c[col].notna() & (src == "text" if src is not None else True)
        for k in pick(m, 2):
            ex.append([c.record_id[k], col, ctx(k, X.READERS[rd](text[k])[1], 30), c[col][k]])
    md.append(tbl(pd.DataFrame(ex, columns=["record", "column", "text", "value"])))

    # ------------------------------------------------------------------ 6c. scope of the study
    drop_scope, scope_reason, review = scope_step(title_n, text, raw.floors.isna() & raw.rooms.isna(), raw.rooms == 11)
    c["scope_review"] = review
    md.append(SCOPE_TEXT + "`10+ bedrooms` here = the site's choice 'nhiều hơn 10 phòng'.\n\n"
              + scope_report(scope_reason, review, c.title, c.record_id, pick))

    # ------------------------------------------------------------------ 7. address and time
    c["province_old"], c["district_old"], c["ward_old"] = raw.region_name, raw.area_name, raw.ward_name
    c["province_new"], c["ward_new"] = raw.region_name_v3, raw.ward_name_v3
    c["site_region_id"], c["site_area_id"], c["site_ward_id"], c["site_street_id"] = raw.region_v2, raw.area_v2, raw.ward, raw.unique_street_id
    street = raw.street_name.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    c["street"] = street
    c["street_key"] = street.str.lower()
    sn = raw.street_number.astype("string").str.strip()
    c["house_number"] = sn.where(sn.str.match(HOUSE_NO).fillna(False))
    unit = "ms" if raw.list_time.median() > 1e11 else "s"
    # epoch times are UTC; shown in Vietnam time (UTC+7, no time zone stored) so that the day is the seller's day
    vn = lambda s: pd.to_datetime(s, unit=unit, utc=True).dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)  # noqa: E731
    day_moved = {k: int((vn(raw[k]).dt.date != pd.to_datetime(raw[k], unit=unit).dt.date)[raw[k].notna()].sum()) for k in ["list_time", "orig_list_time"]}
    c["last_refreshed_at"] = vn(raw.list_time)
    c["first_posted_at"] = vn(raw.orig_list_time)
    co = X.raw_coords(raw.latitude, raw.longitude, raw.location, raw.location_id)
    for k in co.columns:
        c[k] = co[k]
    c["is_main_street_raw"] = raw.is_main_street.astype("boolean")
    c["url"] = raw.url
    md.append("## 7. Address and time\n"
              "- Both address systems are kept side by side: old = `province_old`, `district_old`, `ward_old` (63 provinces, with district); "
              "new = `province_new`, `ward_new` (after the 2025 merger, no district).  The site's own ids are kept too.\n"
              f"- `street`: spaces tidied; `street_key` = lower case ({raw.street_name.nunique():,} spellings -> {c.street_key.nunique():,} keys).\n"
              f"- `street_number` ({int(raw.street_number.notna().sum()):,} filled) -> `house_number` only when it looks like a house number "
              f"(`12`, `54/32`, `178/9N`): {int(c.house_number.notna().sum()):,} kept; free text and phone numbers typed there are discarded.\n"
              f"- `list_time` -> `last_refreshed_at` ({c.last_refreshed_at.min():%d/%m/%Y} – {c.last_refreshed_at.max():%d/%m/%Y}); "
              f"`orig_list_time` -> `first_posted_at` (filled {c.first_posted_at.notna().mean():.1%}, from {c.first_posted_at.min():%d/%m/%Y}).  "
              "Both are epoch times (UTC); they are written in Vietnam time (UTC+7), which moves the day of "
              f"{day_moved['list_time']:,} refresh times and {day_moved['orig_list_time']:,} first-post times (posted between 17:00 and 24:00 UTC).  "
              "The two dates stay separate columns.\n"
              "- Coordinates: `latitude`, `longitude` -> `latitude_raw`, `longitude_raw`, empty when missing "
              "or outside the boxes of the new TP.HCM (lat 10.3–11.6, lon 106.3–107.7) and of Côn Đảo (lat 8.5–8.85, lon 106.0–106.8); "
              "`coord_raw_status` = in_box / out_of_box / missing; `coord_raw_original` = the raw `location` text; `coord_raw_origin` = "
              "`osm_object` when `location_id` names an OpenStreetMap object, else `site_point`; `location_id` kept.  **In the box only "
              "means the right area, not the position of the house**: how close the point is to the house is an EDA question.  "
              f"Status: {co.coord_raw_status.value_counts().to_dict()}; origin: {co.coord_raw_origin.value_counts().to_dict()} (all raw listings).\n"
              "- `is_main_street` -> `is_main_street_raw` (meaning not documented by the site; excluded from the candidates), `url` kept for tracing.\n")
    i = pick(raw.street_number.notna() & c.house_number.isna() & ~sn.str.contains(tp.PHONE).fillna(False), 4)
    j = pick(c.house_number.notna(), 3)
    i = np.concatenate([i, j])
    md.append(tbl(pd.DataFrame({"record": c.record_id[i], "street_number raw": sn[i].str[:30], "house_number": c.house_number[i],
                                "street_name raw": raw.street_name[i].map(repr), "street_key": c.street_key[i],
                                "old": c.ward_old[i] + ", " + c.district_old[i] + ", " + c.province_old[i],
                                "new": c.ward_new[i] + ", " + c.province_new[i]})))

    # ------------------------------------------------------------------ 8. duplicates
    b300 = body.map(tp.squash).str[:300]
    key = raw.price.astype(str) + "|" + raw["size"].astype(str) + "|" + raw.ward_name_v3.astype(str) + "|" + b300
    order = raw.list_id.rank(method="first")
    dup = key.duplicated(keep=False)
    first = order == order.groupby(key).transform("min")
    drop_dup = dup & ~first
    c["n_identical_posts"] = key.map(key.value_counts())
    # do the groups hide different houses that only share a description template?  look at the groups that disagree
    facts = ["width", "length", "floors", "rooms"]
    filled = raw[facts].round(1).fillna(raw.groupby(key)[facts].transform("first").round(1))  # an empty box disagrees with nothing
    box_differs = dup & (filled.astype(str).agg("|".join, axis=1).groupby(key).transform("nunique") > 1)
    street_differs = dup & ~box_differs & (c.street_key.fillna("").groupby(key).transform("nunique") > 1)
    md.append("## 8. Duplicates\n"
              "Two listings are the same post when they have the same price, the same land area, the same new ward and the same first 300 "
              "letters / digits of the description.  The earliest (smallest `list_id`) is kept; `n_identical_posts` records how many there were.\n"
              f"- {int(dup.sum())} listings in {key[dup].nunique()} groups -> {int(drop_dup.sum())} removed.\n"
              "- Could a group be different houses that only share a description template?  The groups whose members disagree were read one by one:\n"
              f"  - street typed differently, boxes equal: {key[street_differs].nunique()} groups ({int(street_differs.sum())} listings) — the same house, "
              "the street is just retyped (`ĐT 832` / `DT 832`, `Đường 42` / `Đường Số 42`);\n"
              f"  - width, length, floors or bedrooms differ: {key[box_differs].nunique()} groups ({int(box_differs.sum())} listings) — again the same house "
              "retyped (length 9.5 / 9.15, floors 4 / 5 under the same title and house number); the one group that is not a single house is an "
              "advert for a social-housing project.\n"
              "  So neither the street nor the boxes are added to the rule: they would keep re-posts apart, not protect different houses.\n"
              "- Limit: a house re-posted with a changed price or a rewritten description is not detected.\n")

    def dup_table(mask, n):
        g = key[mask & showable].drop_duplicates()
        g = g.sample(min(n, len(g)), random_state=SEED)
        i = raw.index[key.isin(g) & showable]
        return tbl(pd.DataFrame({
            "group": key[i].map({k: n + 1 for n, k in enumerate(g)}), "record": c.record_id[i], "street": c.street[i].fillna(""),
            "width": raw.width[i], "length": raw.length[i], "floors": raw.floors[i], "rooms": raw.rooms[i],
            "first posted": c.first_posted_at[i].dt.strftime("%d/%m %H:%M").fillna(""),
            "result": np.where(first[i], "kept", "removed"),
            "title": c.title[i].str[:48].str.replace("|", "/")}).sort_values(["group", "record"]))

    md.append("Plain re-posts:\n\n" + dup_table(dup & ~street_differs & ~box_differs, 3))
    md.append("Street typed differently:\n\n" + dup_table(street_differs, 4))
    md.append("Boxes differ:\n\n" + dup_table(box_differs, 5))

    # ------------------------------------------------------------------ 9. rows removed, output
    reason = pd.Series("", index=raw.index)
    reason[drop_dup] = "duplicate post"
    reason[(reason == "") & c.land_area_m2.isna()] = "land area cannot be determined (empty, nothing in text)"
    reason[(reason == "") & drop_conflict] = "land area cannot be determined (contradiction)"
    reason[(reason == "") & drop_scope] = "out of scope: " + scope_reason[(reason == "") & drop_scope]
    reason[(reason == "") & (c.province_new != X.STUDY_AREA["nhatot"])] = "outside the study area (new TP.HCM)"
    keep = (reason == "").values
    md[i_6d] = tbl(X.step_table(steps, keep))
    c.insert(1, "source", "nhatot")
    out = c[reason == ""].drop(columns=["list_id"]).reset_index(drop=True)
    tp.mask_frame(out)          # phones and e-mails masked in every text column (title, description, street, project ...)
    X.write_clean(out, "nhatot")      # CSV, checked: read back, same ids, values and missing cells
    pd.DataFrame({"record_id": c.record_id, "reason": reason})[reason != ""].to_csv(os.path.join(OUT, "nhatot_removed.csv"), index=False)
    md.append("## 9. Rows removed\n\n" + tbl(reason[reason != ""].value_counts().rename_axis("reason").reset_index(name="listings"))
              + f"\n{n0:,} raw -> **{len(out):,} clean** listings x {out.shape[1]} columns.  Removed ids: `nhatot_removed.csv`.\n")
    fill = pd.DataFrame({"column": out.columns, "type": [str(t) for t in out.dtypes], "filled %": (out.notna() & (out != "")).mean().mul(100).round(1).values})
    md.append("## 10. Columns of the clean file\n\n" + tbl(fill))
    md.append("## 11. Left for the merge step\n"
              "Nothing below is harmonised here; each source keeps its own labels until all sources have been read.\n"
              "- Province names differ between sources (`TP Hồ Chí Minh` here, `Hồ Chí Minh` on Alonhadat); old and new addresses are both kept.  "
              "Matching them to the reference list (old district, new ward code, street key across sources) is Data Integration.\n"
              "- `street` is the bare name here (`Lê Văn Lương`); other sources write the kind in front (`Đường Lê Văn Lương`).\n"
              "- Two dates with different meanings: `first_posted_at` (first time on the site) and `last_refreshed_at` (last time the seller pushed the listing up).\n"
              "- `house_type` keeps the four labels of the form; `house_type_std` is the common label (`Nhà mặt tiền`, `Nhà hẻm`, `Biệt thự/Nhà liền kề`).  "
              "`legal_status` has five labels; its common mapping is decided at the merge.\n"
              "- Only this source has coordinates, the floor-area box, the plot-shape ticks and the site's price flag.\n")
    md.append("## 12. Notes\n"
              "- Phones and e-mails masked in every text column of the clean file; the duplicate key is built with Python's Unicode `re` "
              "(it does not depend on the pandas string backend).  Shared text readers: a negation, a plan or a possibility no longer gives a value "
              "(`không tặng nội thất`, `sẽ lắp thang máy`, `có thể xây 4 phòng ngủ`); `bán căn hộ …` titles are out of scope.\n")
    with open(os.path.join(OUT, "clean_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"{n0:,} -> {len(out):,} rows, {out.shape[1]} columns; report: {os.path.join(OUT, 'clean_report.md')}")


if __name__ == "__main__":
    main()
