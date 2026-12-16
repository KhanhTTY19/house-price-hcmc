"""Text readers for six more attributes, and reading / writing of the clean tables: plot shape, floor area, through alley,
distance to the street front, wide access, car parking inside the house.

Same conventions as textparse.py: input is the text of tp.norm (lower case, phones masked); every reader returns
(value, match) and gives a value only when the seller states it; silence -> (None, None), never False.
No price is used.
"""
import os
import re

import numpy as np
import pandas as pd

_NEG = re.compile(r"(?<!\w)(?:không|ko|k|chưa|chẳng)\s+(?:bị\s+|phải\s+|có\s+)?$")
_NEAR = re.compile(r"(?<!\w)(?:cách|ra|gần|sát|tới|đến|lên|kế)\s+(?:\S+\s+){0,3}$")
_PERMIT = re.compile(r"(?:gpxd|giấy phép|cấp phép|phép xây|được xây|xây được|có thể|tiện|dễ|sau này|dự kiến|sẽ)\s+(?:\S+\s+){0,3}$")
ALLEY = r"(?:hẻm|hẽm|ngõ|ngách|kiệt|hxh|hxt)"


def _first(rx, text, skip=(_NEG,), back=24):
    """First match of rx whose preceding `back` characters match none of the `skip` patterns."""
    for m in rx.finditer(text):
        before = text[max(0, m.start() - back):m.start()]
        if not any(s.search(before) for s in skip):
            return m
    return None


# ---------------------------------------------------------------- plot shape
_WIDER = re.compile(r"nở hậu")
_NARROWER = re.compile(r"(?:tóp|thóp|hóp) hậu")
_REGULAR = re.compile(r"vuông (?:vức|vắn|vứt|góc 4 cạnh)")


def plot_shape(text):
    """'nở hậu' (wider at the back) / 'tóp hậu' (narrower at the back) / 'vuông vức' (regular).  An irregular shape wins over
    'vuông vức' (`vuông vức, nở hậu nhẹ`); both irregular shapes -> nothing."""
    w, n, r = _first(_WIDER, text), _first(_NARROWER, text), _first(_REGULAR, text)
    if w and n:
        return None, None
    if w or n:
        return ("nở hậu", w) if w else ("tóp hậu", n)
    return ("vuông vức", r) if r else (None, None)


# ---------------------------------------------------------------- floor area (usable / total floor area)
_FLOOR_AREA = re.compile(r"(?:dtsd|diện tích sử dụng|dt sử dụng|diện tích sàn(?: sử dụng| xây dựng)?|dt sàn|tổng (?:diện tích )?sàn|sàn sử dụng)"
                         r"\s*(?:là\s*|:\s*|khoảng\s*|gần\s*|hơn\s*|~\s*)?(\d{1,3}(?:[.,]\d{3})+|\d{2,4}(?:[.,]\d{1,2})?)\s*(?:m2|m²|m\b|mét)")


def floor_area(text):
    """Total floor area in m² stated in the text (`dtsd 162m2`, `tổng diện tích sàn: 171.5m²`)."""
    m = _first(_FLOOR_AREA, text, skip=(_NEG, _PERMIT), back=30)
    if not m:
        return None, None
    s = m.group(1)
    v = float(re.sub(r"[.,]", "", s)) if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", s) else float(s.replace(",", "."))
    return v, m


def floor_area_ok(v, land, floors):
    """Plausible total floor area: 0.3 to 2.0 x land x floors (rooftop, mezzanine and setbacks move it), floors unknown -> 0.3 to 10 x land."""
    if not (v == v and land == land and land > 0):
        return False
    r = v / (land * floors) if floors == floors and floors >= 1 else v / land
    return 0.3 <= r <= (2.0 if floors == floors and floors >= 1 else 10.0)


# ---------------------------------------------------------------- through alley / dead end
_THROUGH = re.compile(rf"{ALLEY}\s+(?:\S+\s+){{0,3}}?(?<!giao )(?<!lưu )thông(?!\s*(?:thoáng|tin|minh|thường|báo|số|gió|suốt mùa))|"
                      r"thông (?:ra|sang|qua)\s+(?:\S+\s+){0,2}?(?:đường|mặt tiền|mt\b|hẻm|chợ)|thông (?:tứ phía|tứ tung|các ngả|nhiều ngả|bàn cờ)")
_DEAD_END = re.compile(rf"{ALLEY}\s+cụt|cụt\s+{ALLEY}")
_NOT = re.compile(r"(?<!\w)(?:không|ko|chưa|chẳng)(?!\w)")


def alley_through(text):
    """True: the alley is a through alley (`hẻm xe hơi thông`, `thông tứ phía`); False: `hẻm cụt`, `hẻm không thông`; both -> nothing.
    `hẻm giao thông`, `hẻm lưu thông` (traffic) are not read."""
    t, d = _first(_THROUGH, text, skip=(_NEG, _NEAR)), _first(_DEAD_END, text, skip=(_NEG, _NEAR))   # '10m ra hxh … thông tứ tung': another alley
    if t and _NOT.search(t.group(0)):          # 'hẻm không thông'
        t, d = None, d or t
    if t and d:
        return None, None
    return (True, t) if t else (False, d) if d else (None, None)


# ---------------------------------------------------------------- distance from an alley house to the street front
_DIST = re.compile(r"(?:cách|ra|tới|đến)\s+(?:\S+\s+){0,1}(?:mặt tiền|mặt phố|mt\b|đường lớn|đường chính|trục chính|mặt đường)"
                   r"(?:\s+[^\d\s.,;]+){0,4}?\s*(?:chỉ\s+|khoảng\s+|tầm\s+|chừng\s+|vỏn vẹn\s+)?(\d{1,4})\s*(?:m|mét)\b(?!2|²|\s*vuông)")


def dist_to_frontage(text):
    """Metres from the house to the street front / a main road (`cách mặt tiền 20m`, `50m ra mặt tiền`), 1 to 1000."""
    for m in _DIST.finditer(text):
        if re.search(r"(?:\d|hai|ba)\s+mặt (?:tiền|phố)", text[m.start():m.start(1)]):   # 'ra 2 mặt tiền 30m': a frontage count
            continue
        between = text[m.start():m.start(1)]
        if re.search(r"lộ giới|quy hoạch|\blg\b", between):          # 'cách đường lớn lộ giới 30m': a planned width
            continue
        if re.search(r"ngang|rộng|dài|diện tích|\bdt\b", between):    # 'ra mặt tiền - ngang 4m': a plot size
            continue
        v = float(m.group(1))
        if 1 <= v <= 1000:
            return v, m
    m = re.search(r"(?<![\d.,])(\d{1,4})\s*(?:m|mét)\s+(?:ra|tới|đến)\s+(?:mặt tiền|mặt phố|mt\b|đường lớn|đường chính)", text)
    if m and 1 <= float(m.group(1)) <= 1000:
        return float(m.group(1)), m
    return None, None


# ---------------------------------------------------------------- wide access: two cars pass, or a truck reaches the house
_CAR = r"(?:xe hơi|xe hoi|ô tô|oto|ôtô|xe tải|xe 4 bánh|xe 7 chỗ|xe lớn)"
_WIDE = re.compile(rf"(?:(?:2|hai|3|ba)\s*{_CAR}\s*(?:tránh|né)|{_CAR}\s*(?:tránh|né)(?: nhau)?|(?:(?:2|hai|3|ba)\s*xe\s*)?tránh nhau)|"
                   rf"(?:{ALLEY}|đường)\s+(?:\S+\s+){{0,1}}?(?:xe tải|container|xe cont\b)|xe tải\s*(?:vào|vô|tới|đến|đỗ|đậu)\s*(?:tận\s*)?(?:nhà|cửa)")
_CAR_BEFORE = re.compile(r"xe hơi|xe hoi|ô tô|oto|ôtô|hxh|xe tải|xe 4 bánh|xe lớn")
_NEAR5 = re.compile(r"(?<!\w)(?:cách|ra|gần|sát|tới|đến|lên|kế)\s+(?:\S+\s+){0,5}$")
_PLAN = re.compile(r"(?:quy hoạch|lộ giới|dự kiến|sắp|sẽ|tương lai)\s+(?:\S+\s+){0,3}$")


def wide_access(text):
    """True when the alley / road at the house lets two cars pass or a truck reach the house.  A wide road NEAR the house
    (`30m ra hẻm ô tô tránh`), a planned road (`quy hoạch hẻm xe tải`), a negation or a ban (`hẻm cấm xe tải`) gives nothing; a bare `tránh nhau` counts only when a car is
    named just before it (`hẻm xe hơi 6m tránh nhau`), never for motorbikes (`xe máy tránh nhau`)."""
    for m in _WIDE.finditer(text):
        before = text[max(0, m.start() - 36):m.start()]
        if _NEG.search(before) or _NEAR5.search(before) or _PLAN.search(before) or re.search(r"cấm|không|xe máy|xe gắn máy", m.group(0)):
            continue
        if not re.search(_CAR, m.group(0)) and "xe tải" not in m.group(0) and "container" not in m.group(0) and "cont" not in m.group(0):
            near = text[max(0, m.start() - 40):m.start()]
            if "xe máy" in near or not _CAR_BEFORE.search(near):
                continue
        return True, m
    return None, None


# ---------------------------------------------------------------- car parking inside the house / on the plot
_VEH = r"(?:ô tô|oto|ôtô|xe hơi|xe 4 bánh|xe 7 chỗ)"
_PARK = re.compile(rf"gara|garage|ga ra|ga-ra|"
                   rf"{_VEH}\s*(?:ngủ|đậu|đỗ|để)\s*(?:trong|ở trong)\s*(?:nhà|sân)|"
                   rf"{_VEH}\s*ngủ\s*(?:trong\s*)?nhà|{_VEH}\s*(?:vào|vô)\s*(?:trong\s*)?nhà\s*ngủ|"
                   rf"(?:đậu|đỗ|để)\s*(?:được\s*)?(?:\d\s*)?{_VEH}\s*(?:trong|ở trong)\s*nhà|"
                   rf"(?:chỗ|sân|bãi)(?:\s+riêng)?\s*(?:để|đậu|đỗ)\s*(?:được\s*)?(?:\d\s*)?(?:xe hơi|ô tô|oto|ôtô|xe 4 bánh)|"
                   rf"sân(?:\s+riêng)?\s+(?:\S+\s+){{0,2}}?(?:để|đậu|đỗ)\s*(?:được\s*)?(?:\d\s*)?{_VEH}|hầm (?:để|đậu|đỗ) xe")
_OUTSIDE = re.compile(r"(?:trước|ngoài|đối diện)\s+(?:nhà|cửa|hẻm)\s+(?:\S+\s+){0,2}$|(?:công cộng|bãi xe gần)\s*$")
_OUTSIDE_AFTER = re.compile(r"^\s*(?:\S+\s+){0,2}?(?:trước nhà|trước cửa|ngoài đường|ở hẻm|ngoài hẻm|dưới hẻm|đầu hẻm|công cộng)")


def car_parking(text):
    """True when a car can be parked inside the house or on its own plot (`gara`, `xe hơi ngủ trong nhà`, `sân riêng đậu ô tô`).
    `ô tô vào tận nhà`, `xe hơi vào nhà`, `xe hơi đỗ cửa` speak of access and are not read here; a place (`chỗ`, `bãi`) in front of
    the house or in the alley (`trước nhà có chỗ đậu ô tô`, `chỗ để xe hơi trước nhà`) is not on the plot."""
    for m in _PARK.finditer(text):
        before = text[max(0, m.start() - 24):m.start()]
        if _NEG.search(before) or _NEAR.search(before) or _PERMIT.search(before):
            continue
        if re.match(r"chỗ|bãi", m.group(0)) and (_OUTSIDE.search(before) or _OUTSIDE_AFTER.search(text[m.end():m.end() + 30])):
            continue
        return True, m
    return None, None


READERS = {"plot_shape": plot_shape, "floor_area": floor_area, "alley_through": alley_through,
           "dist_to_frontage": dist_to_frontage, "wide_access": wide_access, "car_parking": car_parking}


def derive(text, house_type_std, land, floors, car_access, tick_wider=None, tick_narrower=None, living_size=None):
    """The six added attributes for one source (called by clean_nhatot.py / clean_alonhadat.py).  Inputs are Series on the
    same index; the ticks and the floor-area box exist only on Nhà Tốt.  Returns (frame, steps) with steps = [(attribute,
    step, row mask)] so that the caller can count each step on any subset."""
    idx = text.index
    val = {k: text.map(f).map(lambda x: x[0]) for k, f in READERS.items()}
    E = pd.DataFrame(index=idx)
    steps = []
    alley = house_type_std == "Nhà hẻm"
    no = pd.Series(False, index=idx)

    # plot shape: Nhà Tốt tick (nở hậu / tóp hậu) and the text; an irregular tick wins over a text 'vuông vức'; opposite -> empty
    tw = tick_wider.fillna(False).astype(bool) if tick_wider is not None else no
    tn = tick_narrower.fillna(False).astype(bool) if tick_narrower is not None else no
    tick = pd.Series(np.select([tw & tn, tw, tn], ["both", "nở hậu", "tóp hậu"], ""), index=idx)
    txt = val["plot_shape"].fillna("")
    opposite = tick.isin(["nở hậu", "tóp hậu"]) & txt.isin(["nở hậu", "tóp hậu"]) & (tick != txt)
    shape = pd.Series(np.where(tick.isin(["nở hậu", "tóp hậu"]), tick, txt), index=idx).replace("", np.nan)
    shape[opposite | (tick == "both")] = np.nan
    E["plot_shape"] = shape
    E["plot_shape_src"] = np.select([shape.isna(), tick.isin(["nở hậu", "tóp hậu"]) & (txt == tick), tick.isin(["nở hậu", "tóp hậu"])],
                                    ["", "tick+text", "tick"], "text")
    if tick_wider is not None:
        steps += [("plot_shape", "tick and text say opposite shapes / both ticks -> empty", opposite | (tick == "both")),
                  ("plot_shape", "tick nở hậu / tóp hậu with text 'vuông vức' -> the tick", tick.isin(["nở hậu", "tóp hậu"]) & (txt == "vuông vức"))]
    steps += [("plot_shape", "from the text only", E.plot_shape_src == "text")]

    # floor area: the Nhà Tốt box `living_size` when plausible and not a copy of the land area; else the text
    box = living_size if living_size is not None else pd.Series(np.nan, index=idx)
    copy = box.notna() & (box == land) & (floors >= 2)
    box_ok = box.notna() & ~copy & pd.Series([floor_area_ok(v, a, f) for v, a, f in zip(box, land, floors)], index=idx)
    t = pd.to_numeric(val["floor_area"], errors="coerce")
    t_ok = t.notna() & pd.Series([floor_area_ok(v, a, f) for v, a, f in zip(t, land, floors)], index=idx)
    E["floor_area_m2"] = box.where(box_ok, t.where(t_ok))
    E["floor_area_src"] = np.select([box_ok, t_ok], ["field", "text"], "")
    if living_size is not None:
        steps += [("floor_area_m2", "box equals the land area on a house of 2+ floors (copied) -> not used", copy),
                  ("floor_area_m2", "box outside 0.3-2.0 x land x floors -> not used", box.notna() & ~copy & ~box_ok)]
    steps += [("floor_area_m2", "text value outside the plausible range -> not used", t.notna() & ~t_ok),
              ("floor_area_m2", "no usable box, filled from the text", ~box_ok & t_ok)]
    if living_size is not None:
        steps += [("floor_area_m2", "box and text both usable (agreement: next row / this row)", box_ok & t_ok),
                  ("floor_area_m2", "box and text both usable and within 5%", box_ok & t_ok & ((t - box).abs() <= .05 * box))]

    # through alley and distance to the street front: alley houses only (for other houses the question does not apply)
    at = val["alley_through"]
    E["alley_through"] = at.where(alley & at.notna()).astype("boolean")
    dist = pd.to_numeric(val["dist_to_frontage"], errors="coerce")
    E["dist_to_frontage_m"] = dist.where(alley)
    steps += [("alley_through", "stated on a house that is not an alley house -> not applicable, empty", ~alley & at.notna()),
              ("dist_to_frontage_m", "stated on a house that is not an alley house -> not applicable, empty", ~alley & dist.notna())]

    # wide access: True only; against car_access == False -> empty
    w = val["wide_access"]
    clash = w.notna() & (car_access == False)  # noqa: E712
    E["wide_access"] = w.where(~clash).astype("boolean")
    steps += [("wide_access", "text says two cars pass / truck, car_access says no car -> empty", clash)]
    E["car_parking_in_house"] = val["car_parking"].astype("boolean")
    return E, steps


# bounding boxes of the new TP.HCM (with Bình Dương and Bà Rịa - Vũng Tàu), and of Côn Đảo (an island special zone of TP.HCM).
# Inside a box only means the point is in the right area: it says nothing about how close the point is to the house.
COORD_BOXES = [((10.3, 11.6), (106.3, 107.7)), ((8.5, 8.85), (106.0, 106.8))]


def raw_coords(lat, lon, location, location_id):
    """Nhà Tốt map point -> latitude_raw / longitude_raw (empty when missing or outside every box), with the original text,
    a status (missing / out_of_box / in_box) and the origin of the point (osm_object / site_point)."""
    lat, lon = pd.to_numeric(lat, errors="coerce"), pd.to_numeric(lon, errors="coerce")
    inside = pd.Series(False, index=lat.index)
    for (a, b), (c, d) in COORD_BOXES:
        inside |= lat.between(a, b) & lon.between(c, d)
    E = pd.DataFrame(index=lat.index)
    E["coord_raw_original"] = location
    E["coord_raw_status"] = np.select([lat.isna() | lon.isna(), ~inside], ["missing", "out_of_box"], "in_box")
    E["latitude_raw"], E["longitude_raw"] = lat.where(inside), lon.where(inside)
    E["coord_raw_origin"] = pd.Series(np.where(location_id.astype(str).str.startswith("osm:"), "osm_object", "site_point"),
                                      index=lat.index).where(lat.notna())
    E["location_id"] = location_id
    return E


def nan_if_none(v):
    return np.nan if v is None else v


# ---------------------------------------------------------------- helpers shared by clean_nhatot.py and clean_alonhadat.py
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STUDY_AREA = {"nhatot": "TP Hồ Chí Minh", "alonhadat": "Hồ Chí Minh"}   # province_new as each site writes the new TP.HCM


def step_table(steps, keep):
    """Rows of the clean table affected by each step."""
    return pd.DataFrame([[a, st, int((m & keep).sum())] for a, st, m in steps], columns=["attribute", "step", "listings (clean table)"])


# ---------------------------------------------------------------- the clean tables are CSV (UTF-8, no index)
# CSV keeps no types, so a column is read back as: datetime when its name ends in `_at`; yes / no when every value is True or False;
# a number when every value is a number; text otherwise.  An empty cell is a missing value (also for text: '' and null are one thing).
def clean_path(source):
    return os.path.join(ROOT, "02_clean_raw", "out", source, f"{source}_clean.csv")


def _typed(df):
    for c in df.columns:
        v = df[c].dropna()
        if c.endswith("_at"):
            df[c] = pd.to_datetime(df[c])
        elif len(v) and v.isin(["True", "False"]).all():
            df[c] = df[c].map({"True": True, "False": False}).astype("boolean")
        elif len(v) and pd.to_numeric(v, errors="coerce").notna().all():
            if v.str.fullmatch(r"-?\d+").all():
                df[c] = df[c].astype("Int64")
            else:                                   # Python float(): exact round trip (the fast pandas parser is not)
                df[c] = df[c].map(float, na_action="ignore").astype("float64")
    return df


def read_clean(source, usecols=None):
    """A clean table with its column types (see above)."""
    df = pd.read_csv(clean_path(source), encoding="utf-8", dtype=str, keep_default_na=False, na_values=[""], usecols=usecols)
    return _typed(df)


def write_clean(df, source):
    """Write the clean table as CSV and check that reading it back gives the same record ids, values and missing cells."""
    df.to_csv(clean_path(source), index=False, encoding="utf-8")
    back = read_clean(source)
    assert list(back.columns) == list(df.columns) and (back.record_id.values == df.record_id.values).all()
    for c in df.columns:
        a = df[c].where(~df[c].astype(str).isin(["", "None", "nan", "NaT", "<NA>"]), None)
        b = back[c]
        assert (a.isna().values == b.isna().values).all(), f"{source}.{c}: missing cells differ after CSV"
        m = a.notna().values
        x, y = a[m], b[m]
        if pd.api.types.is_datetime64_any_dtype(y):
            ok = (pd.to_datetime(x).values == y.values).all()
        elif pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y):
            ok = (x.astype(float).values == y.astype(float).values).all()
        else:
            ok = (x.astype(str).values == y.astype(str).values).all()
        assert ok, f"{source}.{c}: values differ after CSV"
    return back
