"""Phase 2: source-level EDA of the two clean tables (Nha Tot, Alonhadat).

Reads only 02_clean_raw/out/<source>/<source>_clean.csv and 02_clean_raw/columns.csv.  Writes CSV tables to tables/ and
charts to figures/.  Nothing is merged, corrected, removed or imputed; address normalisation below is only used to
count spelling differences and is never saved.

Run from the repository folder:  python phase2_source_eda/eda_source.py
"""
import os
import re
import sys
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "02_clean_raw"))
from extra_fields import read_clean  # noqa: E402

TAB, FIG = os.path.join(HERE, "tables"), os.path.join(HERE, "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

SRC = {"nhatot": read_clean("nhatot"), "alonhadat": read_clean("alonhadat")}
NAME = {"nhatot": "Nhà Tốt", "alonhadat": "Alonhadat"}
COLOR = {"nhatot": "#2a78d6", "alonhadat": "#eb6834"}
NT, AL = SRC["nhatot"], SRC["alonhadat"]

NUM = ["land_area_m2", "floor_area_m2", "width_m", "length_m", "floors", "bedrooms", "toilets", "road_width_m", "dist_to_frontage_m"]
CAT = ["house_type_std", "legal_status", "direction", "furnishing", "condition", "plot_shape"]
BOOL = ["car_access", "wide_access", "corner_or_two_fronts", "alley_through", "car_parking_in_house", "has_elevator",
        "has_rooftop", "has_mezzanine", "completion_cert"]
OTHER = ["street_key", "latitude_raw", "longitude_raw", "first_posted_at", "last_refreshed_at", "posted_at"]
CANDIDATES = NUM + CAT + BOOL + OTHER                     # 30 of the 32: the other two are made at Data Integration
ALLEY_ONLY = ["alley_through", "dist_to_frontage_m"]      # the cleaning reads these for alley houses only


def save(rows, name, columns=None):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    df.to_csv(os.path.join(TAB, name), index=False, encoding="utf-8")
    return df


def pct(a, b):
    return round(100 * a / b, 1) if b else np.nan


# ================================================================ 1. overview
def overview():
    d = pd.read_csv(os.path.join(ROOT, "02_clean_raw", "columns.csv"))
    cat = dict(zip(d["column"], d["category"]))
    cols = list(NT.columns) + [c for c in AL.columns if c not in NT.columns]
    rows = []
    for c in cols:
        a, b = c in NT.columns, c in AL.columns
        rows.append([c, cat.get(c, ""), "both" if a and b else "nhatot" if a else "alonhadat",
                     str((NT if a else AL)[c].dtype),
                     pct(NT[c].isna().sum(), len(NT)) if a else np.nan, pct(AL[c].isna().sum(), len(AL)) if b else np.nan])
    t = save(rows, "columns.csv", ["column", "category", "in_source", "dtype", "missing_pct_nhatot", "missing_pct_alonhadat"])
    print(t.groupby(["in_source", "category"]).size())

    rows = []
    for c in CANDIDATES:
        for s, df in SRC.items():
            if c not in df:
                continue
            base = df[df.house_type_std.eq("Nhà hẻm")] if c in ALLEY_ONLY else df
            src = df[c + "_src"] if c + "_src" in df else df["width_length_src"] if c in ("width_m", "length_m") else None
            origin = "" if src is None else "; ".join(f"{k} {v}" for k, v in src[df[c].notna()].value_counts().items())
            rows.append([c, s, len(df), df[c].notna().sum(), pct(df[c].notna().sum(), len(df)), pct(df[c].isna().sum(), len(df)),
                         pct(base[c].notna().sum(), len(base)) if c in ALLEY_ONLY else np.nan, origin])
    save(rows, "candidate_coverage.csv", ["candidate", "source", "listings", "filled", "filled_pct", "missing_pct",
                                          "filled_pct_of_alley_houses", "value_origin"])


# ================================================================ 2. numeric
def numeric():
    def stats(v):
        q = v.quantile([0, .01, .05, .25, .5, .75, .95, .99, 1]).round(2).tolist()
        return [len(v), round(v.mean(), 2), round(v.std(), 2)] + q
    head = ["n", "mean", "std", "min", "p1", "p5", "q1", "median", "q3", "p95", "p99", "max"]
    rows, by_type = [], []
    for c in NUM:
        for s, df in SRC.items():
            rows.append([c, s, pct(df[c].isna().sum(), len(df))] + stats(df[c].dropna().astype(float)))
            for t, g in df.groupby("house_type_std"):
                if g[c].notna().any():
                    by_type.append([c, t, s] + stats(g[c].dropna().astype(float)))
    save(rows, "numeric_summary.csv", ["attribute", "source", "missing_pct"] + head)
    save(by_type, "numeric_by_house_type.csv", ["attribute", "house_type_std", "source"] + head)

    rows = []
    for s, d in SRC.items():
        alley, front = d.house_type_std.eq("Nhà hẻm"), d.house_type_std.eq("Nhà mặt tiền")
        ratio = d.width_m * d.length_m / d.land_area_m2
        same = ["ward_new", "street_key", "land_area_m2", "width_m", "length_m", "floors", "bedrooms"]
        full = d.dropna(subset=same)
        checks = [
            ("land area > 1,000 m²", d.land_area_m2 > 1000, d.land_area_m2.notna()),
            ("land area < 15 m²", d.land_area_m2 < 15, d.land_area_m2.notna()),
            ("width x length differs from land area by > 10 %", (ratio - 1).abs() > .1, ratio.notna()),
            ("width x length differs from land area by > 50 %", (ratio - 1).abs() > .5, ratio.notna()),
            ("width > length", d.width_m > d.length_m, ratio.notna()),
            ("floor area < land area", d.floor_area_m2 < d.land_area_m2, d.floor_area_m2.notna()),
            ("floor area = land area", d.floor_area_m2 == d.land_area_m2, d.floor_area_m2.notna()),
            ("floors >= 8", d.floors >= 8, d.floors.notna()),
            ("bedrooms >= 11 (incl. capped)", d.bedrooms >= 11, d.bedrooms.notna()),
            ("bedrooms = lower bound only (form cap 'more than 10')", d.bedrooms_is_more_than_10, d.bedrooms.notna()),
            ("bedrooms > 20", d.bedrooms > 20, d.bedrooms.notna()),
            ("toilets = lower bound only (form cap '7 or more')", d.toilets_is_7_or_more, d.toilets.notna()),
            ("alley house, road width > 12 m", alley & (d.road_width_m > 12), alley & d.road_width_m.notna()),
            ("street-front house, road width < 4 m", front & (d.road_width_m < 4), front & d.road_width_m.notna()),
            ("alley house, distance to frontage > 300 m", d.dist_to_frontage_m > 300, d.dist_to_frontage_m.notna()),
        ]
        for label, m, base in checks:
            n, b = int(m.fillna(False).astype(bool).sum()), int(base.sum())
            rows.append([s, label, n, b, round(100 * n / b, 2)])
        n = int(full.duplicated(same, keep=False).sum())
        rows.append([s, "same ward, street, area, width, length, floors and bedrooms as another listing", n, len(full), round(100 * n / len(full), 2)])
    save(rows, "numeric_checks.csv", ["source", "check", "listings", "of_listings_with_data", "pct"])


# ================================================================ 3. categorical and boolean
def categorical():
    rows = []
    for c in CAT + BOOL:
        for s, df in SRC.items():
            v, filled = df[c].astype(object), df[c].notna().sum()
            for k, n in v.value_counts().items():
                rows.append([c, s, str(k), n, pct(n, len(df)), pct(n, filled)])
            if filled < len(df):
                rows.append([c, s, "(missing)", len(df) - filled, pct(len(df) - filled, len(df)), np.nan])
    save(rows, "categorical_distribution.csv", ["attribute", "source", "value", "listings", "pct_of_all", "pct_of_filled"])


# ================================================================ 4. address and location
def nfc(s):
    return s.map(lambda x: unicodedata.normalize("NFC", x), na_action="ignore")


def bare_street(s):
    return nfc(s).str.replace(r"^đường\s+", "", regex=True)


def no_accent(x):
    return "".join(ch for ch in unicodedata.normalize("NFD", x.replace("đ", "d")) if not unicodedata.combining(ch))


def bare_ward(s):
    return nfc(s).str.replace(r"^(?:Phường|Xã|Thị trấn)\s+", "", regex=True)


def address():
    rows = []

    def add(metric, f):
        rows.append([metric] + [f(d) for d in (NT, AL)])

    for c in ["province_new", "province_old", "district_old", "ward_old", "ward_new", "street_key", "house_number"]:
        add(f"{c}: filled (%)", lambda d: round(100 * d[c].notna().mean(), 2))
        add(f"{c}: distinct values", lambda d: d[c].nunique())
    add("(district_old, ward_old): distinct pairs", lambda d: d.dropna(subset=["ward_old"]).groupby(["district_old", "ward_old"]).ngroups)
    shared = lambda d: d.groupby("ward_old").district_old.nunique().loc[lambda x: x > 1].index
    add("ward_old names used in more than one district", lambda d: len(shared(d)))
    add("listings with such a ward_old name", lambda d: int(d.ward_old.isin(shared(d)).sum()))
    add("ward_old with a note in brackets, e.g. '(Quận 9 cũ)'", lambda d: int(d.ward_old.str.contains(r"\(", na=False).sum()))
    strip = lambda s: nfc(s).str.replace(r"\s*\(.*\)$", "", regex=True)
    add("ward_old has the same name as ward_new", lambda d: int((strip(d.ward_old) == nfc(d.ward_new)).sum()))
    nt_pairs = set(zip(NT.district_old, strip(NT.ward_old)))
    pair_new = ~pd.Series(list(zip(AL.district_old, AL.ward_old))).isin(nt_pairs)
    rows.append(["(district_old, ward_old) pair never seen in Nhà Tốt", "", int(pair_new.sum())])
    rows.append(["  of which ward_old = ward_new (new ward name in the old-ward field)", "", int((pair_new & (AL.ward_old == AL.ward_new)).sum())])
    add("ward_new written with decomposed Unicode (not NFC)", lambda d: int((d.ward_new.dropna() != nfc(d.ward_new.dropna())).sum()))
    add("ward_new starting with 'Xã'", lambda d: int(nfc(d.ward_new).str.startswith("Xã", na=False).sum()))
    for label, f in [("as written", lambda s: s), ("after NFC", nfc), ("after NFC, without Phường / Xã", bare_ward)]:
        rows.append([f"ward_new found in the other source, {label}"] +
                    [int(f(a.ward_new).isin(set(f(b.ward_new).dropna())).sum()) for a, b in ((NT, AL), (AL, NT))])

    add("street_key starting with 'đường' (%)", lambda d: round(100 * nfc(d.street_key.dropna()).str.startswith("đường").mean(), 1))
    add("street_key not NFC", lambda d: int((d.street_key.dropna() != nfc(d.street_key.dropna())).sum()))
    add("street names without 'đường', NFC: distinct", lambda d: bare_street(d.street_key).nunique())
    add("street names also without accents: distinct", lambda d: bare_street(d.street_key).dropna().map(no_accent).nunique())
    add("street_key used by one listing only", lambda d: int((d.street_key.value_counts() == 1).sum()))
    add("street_key starts with an alley word (hẻm, ngõ …)", lambda d: int(nfc(d.street_key).str.match(r"(?:hẻm|hẽm|ngõ|ngách|kiệt)\b", na=False).sum()))
    add("numbered street ('đường số 2', 'đường 12'…)", lambda d: int(nfc(d.street_key).str.match(r"(?:đường\s+)?(?:số\s+)?\d", na=False).sum()))
    multi = lambda d: d.groupby("street_key").district_old.nunique().loc[lambda x: x > 1].index
    add("street_key found in more than one district", lambda d: len(multi(d)))
    add("listings on such a street_key", lambda d: int(d.street_key.isin(multi(d)).sum()))
    for label, f in [("as written", lambda s: s), ("NFC, without 'đường'", bare_street)]:
        rows.append([f"street_key found in the other source, {label}"] +
                    [int(f(a.street_key).isin(set(f(b.street_key).dropna())).sum()) for a, b in ((NT, AL), (AL, NT))])
    add("house_number with '/' (alley address)", lambda d: int(d.house_number.str.contains("/", na=False).sum()))
    add("house_number = '0'", lambda d: int(d.house_number.eq("0").sum()))
    save(rows, "address_summary.csv", ["metric", "nhatot", "alonhadat"])

    k = NT.street_key.dropna()
    g = pd.DataFrame({"name_without_accents": bare_street(k).map(no_accent), "k": k})
    g = g.groupby("name_without_accents").k.agg(spellings="nunique", listings="size", written_as=lambda s: " | ".join(s.value_counts().index))
    save(g[g.spellings > 1].sort_values(["spellings", "listings"], ascending=False).reset_index(), "street_spelling_groups_nhatot.csv")

    g = pd.DataFrame({s: d.groupby(["province_old", "district_old"]).size() for s, d in
                      ((s, d.assign(province_old=d.province_old.str.replace("Tp Hồ", "Hồ").str.replace("Rịa - V", "Rịa V"))) for s, d in SRC.items())})
    g = g.fillna(0).astype(int).reset_index()
    for s in SRC:
        g[s + "_pct"] = (100 * g[s] / len(SRC[s])).round(1)
    save(g.sort_values("nhatot", ascending=False), "district_counts.csv")


def coordinates():
    c = NT.dropna(subset=["latitude_raw"]).copy()
    c["point"] = c.latitude_raw.astype(str) + "," + c.longitude_raw.astype(str)
    c["n_at_point"] = c.groupby("point").point.transform("size")
    c["streets_at_point"] = c.groupby("point").street_key.transform("nunique")
    lat, lon = np.radians(c.latitude_raw.astype(float)), np.radians(c.longitude_raw.astype(float))
    w = c.groupby("ward_new")
    la0, lo0 = np.radians(w.latitude_raw.transform("median").astype(float)), np.radians(w.longitude_raw.transform("median").astype(float))
    h = np.sin((lat - la0) / 2) ** 2 + np.cos(lat) * np.cos(la0) * np.sin((lon - lo0) / 2) ** 2
    c["km_to_ward_median"] = 12742 * np.arcsin(np.sqrt(h))
    rows = []
    for label, d in [("all", c)] + list(c.groupby("coord_raw_origin")):
        rows.append([label, len(d), pct(len(d), len(NT)), d.point.nunique()] +
                    [pct(m.sum(), len(d)) for m in (d.n_at_point == 1, d.n_at_point >= 5, d.n_at_point >= 10, d.n_at_point >= 50,
                                                  d.streets_at_point > 1, d.streets_at_point >= 10)] +
                    [d.n_at_point.max(), round(d.km_to_ward_median.median(), 2), round(d.km_to_ward_median.quantile(.95), 2),
                     int((d.km_to_ward_median > 10).sum())])
    save(rows, "coordinates_nhatot.csv", ["origin", "listings", "pct_of_listings", "distinct_points", "pct_alone_on_point",
         "pct_point_shared_by_5plus", "pct_point_shared_by_10plus", "pct_point_shared_by_50plus", "pct_point_with_2plus_streets",
         "pct_point_with_10plus_streets", "max_listings_on_a_point", "km_to_ward_median_p50", "km_to_ward_median_p95", "listings_over_10km_from_ward_median"])
    return c


# ================================================================ 5. time
TIMES = [("nhatot", "first_posted_at"), ("nhatot", "last_refreshed_at"), ("alonhadat", "posted_at")]


def time():
    rows, weeks = [], {}
    for s, c in TIMES:
        v = SRC[s][c].dropna()
        rows.append([s, c, len(v), pct(len(v), len(SRC[s]))] + [v.quantile(q, interpolation="nearest").strftime("%Y-%m-%d") for q in (0, .05, .25, .5, .75, .95, 1)]
                    + [int((v < "2026-10-01").sum()), pct(v.between("2026-11-17", "2026-11-24 23:59:59").sum(), len(v))])
        weeks[f"{s}.{c}"] = v.dt.to_period("W-SUN").dt.start_time.value_counts()
    save(rows, "time_summary.csv", ["source", "field", "filled", "filled_pct", "min", "p5", "q1", "median", "q3", "p95", "max",
                                    "before_2026_10_01", "pct_from_17_to_24_nov_2026"])
    save(pd.DataFrame(weeks).fillna(0).astype(int).sort_index().rename_axis("week_starting").reset_index(), "time_by_week.csv")
    gap = (NT.last_refreshed_at - NT.first_posted_at).dropna().dt.total_seconds() / 86400
    print("days first post -> last refresh:", gap.describe(percentiles=[.5, .95]).round(2).to_dict(), "| under 1 minute:", round((gap < 1 / 1440).mean(), 3))


# ================================================================ 6. the two sources side by side
# candidate: (meaning, type / unit, origin Nha Tot, origin Alonhadat, integration class, what to settle at the merge)
DIRECT, HARM, ONE = "direct", "harmonise first", "one source only"
NOTES = {
    "land_area_m2": ("land area", "number, m²", "form field", "form field", DIRECT, "none"),
    "width_m": ("plot width", "number, m", "form field + text", "form field + text", DIRECT, "none"),
    "length_m": ("plot length", "number, m", "form field + text", "form field + text", DIRECT, "none"),
    "floors": ("ground + upper floors", "number", "form field + text", "form field + text", DIRECT, "none"),
    "bedrooms": ("bedrooms", "number", "form field, capped at 'more than 10'", "form field, no cap", HARM, "keep the cap flag: 11 is a lower bound in Nhà Tốt, an exact number in Alonhadat"),
    "toilets": ("toilets", "number", "form field, capped at '7 or more', + text", "text only", HARM, "keep the cap flag; keep the origin (field / text)"),
    "floor_area_m2": ("total floor area", "number, m²", "form field + text", "text only", HARM, "almost empty in Alonhadat"),
    "road_width_m": ("width of the road or alley in front", "number, m", "text only", "form field", HARM, "different origin: keep an origin column; see decision D1"),
    "dist_to_frontage_m": ("distance from an alley house to the street front", "number, m", "text", "text", DIRECT, "alley houses only"),
    "house_type_std": ("house type", "3 labels", "form field (4 labels)", "form field (2 labels)", HARM, "Alonhadat has no villa / terraced label; see decision D2"),
    "legal_status": ("legal papers", "labels", "form field + text (5 labels)", "form field + text (3 labels)", HARM, "label 'Giấy tờ hợp lệ' exists only in Alonhadat; see decision D3"),
    "direction": ("direction of the house", "8 labels", "form field + text", "form field + text", DIRECT, "none (same 8 labels)"),
    "furnishing": ("furnishing", "Full / Basic", "form field + text", "text only", HARM, "text states almost only 'Full'; keep the origin"),
    "condition": ("new / old", "2 labels", "tick (old) + text", "text only", DIRECT, "missing = not stated"),
    "plot_shape": ("plot shape", "3 labels", "tick (nở hậu, tóp hậu) + text", "text only", HARM, "Nhà Tốt has ticks only for the irregular shapes, so the shares of the labels are not comparable"),
    "car_access": ("a car reaches the house", "true / false / missing", "tick + text", "text only", HARM, "missing = not stated; coverage follows the tick"),
    "wide_access": ("two cars pass / a truck enters", "true / missing", "text", "text", DIRECT, "missing = not stated"),
    "corner_or_two_fronts": ("corner or two frontages", "true / missing", "text", "text", DIRECT, "missing = not stated"),
    "alley_through": ("through alley", "true / false / missing", "text", "text", DIRECT, "alley houses only"),
    "car_parking_in_house": ("car parking inside", "true / missing", "text", "text", DIRECT, "missing = not stated"),
    "has_elevator": ("elevator", "true / false / missing", "text", "text", DIRECT, "missing = not stated"),
    "has_rooftop": ("rooftop terrace", "true / missing", "text only", "tick + text", HARM, "more than half of the Alonhadat values come from the tick alone; see decision D4"),
    "has_mezzanine": ("mezzanine", "true / missing", "text", "text", DIRECT, "missing = not stated"),
    "completion_cert": ("completion certificate", "true / false / missing", "tick (false) + text", "text only", DIRECT, "false exists only in Nhà Tốt"),
    "street_key": ("street name, lower case", "text", "form field, list or free text", "address line", HARM, "prefix, accents, Unicode, alley names; see the address issues"),
    "latitude_raw": ("map point", "degrees", "form field", "-", ONE, "no equivalent in Alonhadat"),
    "longitude_raw": ("map point", "degrees", "form field", "-", ONE, "no equivalent in Alonhadat"),
    "first_posted_at": ("first time on the site", "date-time", "site", "-", ONE, "not the same as posted_at"),
    "last_refreshed_at": ("last push-up", "date-time", "site", "-", ONE, "not the same as posted_at"),
    "posted_at": ("date shown on the listing", "date", "-", "site", ONE, "first post or repost: unknown"),
}


def comparison():
    def describe(d, c):
        if c not in d:
            return "-"
        v = d[c].dropna()
        if c in NUM:
            q = v.astype(float).quantile([.25, .5, .75])
            return f"median {q[.5]:g} (Q1-Q3 {q[.25]:g}-{q[.75]:g})"
        if c in CAT + BOOL:
            return "; ".join(f"{k} {100 * n / len(v):.1f}%" for k, n in v.value_counts().head(3).items()) + " (of filled)"
        return f"{v.nunique()} distinct"
    rows = []
    for c in CANDIDATES:
        meaning, kind, o1, o2, cls, todo = NOTES[c]
        cov = [pct(d[c].notna().sum(), len(d)) if c in d else np.nan for d in (NT, AL)]
        rows.append([c, meaning, kind, o1, o2] + cov + [describe(NT, c), describe(AL, c), cls, todo])
    save(rows, "source_comparison.csv", ["candidate", "meaning", "type_unit", "origin_nhatot", "origin_alonhadat", "filled_pct_nhatot",
                                         "filled_pct_alonhadat", "distribution_nhatot", "distribution_alonhadat", "integration", "to_settle_at_merge"])


# ================================================================ figures
def style(ax, grid="x"):
    for side in ("top", "right", "left" if grid == "x" else "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom" if grid == "x" else "left"].set_color("#c9c8c2")
    ax.grid(axis=grid, color="#e7e6e1", lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors="#52514e")


def finish(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def paired_bars(ax, labels, a, b, fmt="{:.0f}", pad=.8):
    y = np.arange(len(labels))
    for off, v, s in ((-.2, a, "nhatot"), (.2, b, "alonhadat")):
        ax.barh(y + off, v, .36, color=COLOR[s], label=NAME[s])
        for yi, x in zip(y + off, v):
            if x == x:
                ax.text(x + pad, yi, fmt.format(x), va="center", fontsize=7.5, color="#52514e")
    ax.set_yticks(y, labels, fontsize=9)
    ax.invert_yaxis()
    style(ax)
    ax.legend(frameon=False, loc="lower right", fontsize=9)


def figures(c):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})

    common = sorted(NUM + CAT + BOOL + ["street_key"], key=lambda x: -NT[x].notna().mean())
    fig, ax = plt.subplots(figsize=(8, 9.5))
    paired_bars(ax, common, [100 * NT[x].notna().mean() for x in common], [100 * AL[x].notna().mean() for x in common])
    ax.set_xlim(0, 108)
    ax.set_xlabel("listings with a value (%)")
    ax.set_title("Coverage of the 25 candidates present in both sources")
    finish(fig, "01_coverage.png")

    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    specs = [("land_area_m2", np.geomspace(10, 1000, 31), "m², log scale"), ("width_m", np.arange(0, 21, 1), "m"),
             ("length_m", np.arange(0, 51, 2), "m"), ("road_width_m", np.arange(0, 41, 2), "m"),
             ("floors", np.arange(.5, 10.5), "floors"), ("bedrooms", np.arange(.5, 16.5), "bedrooms"),
             ("toilets", np.arange(.5, 12.5), "toilets"), ("floor_area_m2", np.geomspace(10, 4500, 25), "m², log scale")]
    for ax, (col, bins, unit) in zip(axes.flat, specs):
        outside = []
        for s, d in SRC.items():
            v = d[col].dropna().astype(float).values
            ax.hist(v, bins, weights=np.full(len(v), 100 / len(v)), histtype="step", lw=2, color=COLOR[s], label=f"{NAME[s]} (n = {len(v):,})")
            outside.append(int(((v < bins[0]) | (v > bins[-1])).sum()))
        if "log" in unit:
            ax.set_xscale("log")
        ax.set_title(col)
        ax.set_xlabel(unit + (f"; not shown: {outside[0]} / {outside[1]}" if any(outside) else ""), fontsize=8.5)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        style(ax, "y")
    for ax in axes[:, 0]:
        ax.set_ylabel("% of filled listings")
    fig.tight_layout()
    finish(fig, "02_numeric_distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    for ax, col in zip(axes, ["house_type_std", "legal_status"]):
        lev = NT[col].value_counts().index.union(AL[col].value_counts().index, sort=False).tolist()
        share = [[100 * (d[col] == k).mean() for k in lev] + [100 * d[col].isna().mean()] for d in (NT, AL)]
        n = len(lev) + (1 if share[0][-1] or share[1][-1] else 0)
        paired_bars(ax, (lev + ["(missing)"])[:n], share[0][:n], share[1][:n], "{:.1f}")
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of all listings")
        ax.set_title(col)
    fig.tight_layout()
    finish(fig, "03_house_type_legal_status.png")

    g = pd.read_csv(os.path.join(TAB, "district_counts.csv"))
    g = g[(g.nhatot_pct >= 1) | (g.alonhadat_pct >= 1)]
    fig, ax = plt.subplots(figsize=(8, 9))
    paired_bars(ax, g.district_old.tolist(), g.nhatot_pct.tolist(), g.alonhadat_pct.tolist(), "{:.1f}", pad=.12)
    ax.set_xlabel("% of the listings of the source")
    ax.set_title("Listings by old district (districts with at least 1 % in one source)")
    finish(fig, "04_districts.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.15]})
    p = c.groupby("point").agg(lat=("latitude_raw", "first"), lon=("longitude_raw", "first"), n=("point", "size"))
    p = p[p.lon.between(106.3, 107.0) & p.lat.between(10.55, 11.2)].sort_values("n")
    axes[0].scatter(p.lon, p.lat, s=3 + 1.5 * p.n, color=COLOR["nhatot"], alpha=.4, lw=0)
    axes[0].set_aspect(1 / np.cos(np.radians(10.8)))
    axes[0].set(xlabel="longitude (far areas cropped)", ylabel="latitude", title="Raw map points (size = listings)")
    style(axes[0], "y")
    labels, edges = ["1", "2-4", "5-9", "10-49", "50+"], [0, 1, 4, 9, 49, 10 ** 6]
    x = np.arange(5)
    for off, o, col, lab in ((-.2, "osm_object", "#2a78d6", "OSM object"), (.2, "site_point", "#9ec5f4", "site point")):
        d = c[c.coord_raw_origin.eq(o)]
        v = 100 * pd.cut(d.n_at_point, edges, labels=labels).value_counts(normalize=True, sort=False).values
        axes[1].bar(x + off, v, .37, color=col, label=f"{lab} (n = {len(d):,})")
        for xi, vi in zip(x + off, v):
            axes[1].text(xi, vi + .7, f"{vi:.0f}", ha="center", fontsize=8, color="#52514e")
    axes[1].set_xticks(x, labels)
    axes[1].set(xlabel="listings sharing exactly the same point", ylabel="% of listings with that origin", title="Most listings share their point with others")
    axes[1].legend(frameon=False)
    style(axes[1], "y")
    fig.tight_layout()
    finish(fig, "05_coordinates_nhatot.png")

    fig, axes = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True)
    days = pd.date_range("2026-10-01", "2026-12-05")
    for ax, (s, col) in zip(axes, TIMES):
        v = SRC[s][col].dropna()
        ax.bar(days, v.dt.normalize().value_counts().reindex(days, fill_value=0), .8, color=COLOR[s])
        early = int((v < days[0]).sum())
        ax.set_title(f"{NAME[s]}: {col} (n = {len(v):,}" + (f"; {early} earlier, not shown)" if early else ")"))
        ax.set_ylabel("listings / day")
        style(ax, "y")
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m"))
    fig.tight_layout()
    finish(fig, "06_time.png")


if __name__ == "__main__":
    overview()
    numeric()
    categorical()
    address()
    points = coordinates()
    time()
    comparison()
    figures(points)
    print("done: tables in", TAB, "| figures in", FIG)
