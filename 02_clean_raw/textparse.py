"""Simple extractors that read facts out of a listing's title + description.

Every function takes text already passed through norm() and returns plain values (or NaN / empty list).
They do not look at the price.  Each one is checked in clean_nhatot.py by its agreement with the structured
field on the listings where both exist; see the report for the measured rates.

Rule for every reader: a wrong value is worse than an empty one.  A fact is set only when the text states it about
the house as it stands today; a negation gives False (where the fact has a False), and a possibility ('có thể làm
sân thượng'), a permit ('giấy phép xây 5 tầng'), a neighbour ('cách hẻm xe hơi 20m') or two statements that
contradict each other give nothing.
"""
import re
import unicodedata

import numpy as np

PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:(?:[ .\-–_*/()]{0,5}|\.{4,8})\d){8,10}(?!\d)")      # '0909.123.456', '0909 - 123 - 456', 'lh:09.......'; never 'x' (a size)
EMAIL = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)+")
# a deposit, a down payment or a loan is not the price: '(đặt) cọc 750 triệu', 'trả trước 1,5 tỷ', 'ngân hàng hỗ trợ vay 3 tỷ'
DEPOSIT = re.compile(r"(?<!\w)(?:đặt cọc|cọc|trả trước|thanh toán trước|trả góp|hỗ trợ vay|cho vay|vay)\s*(?:trước\s*|chỉ\s*|khoảng\s*|tối thiểu\s*|từ\s*)?[:\-]?\s*"
                     r"\d[\d.,]*\s*(?:tỷ|tỉ|ty|tỏi|triệu|trieu|tr)\w*(?:\s*\d{1,3}(?!\d))?")
_WORDNUM = {"một": "1", "hai": "2", "ba": "3", "bốn": "4", "năm": "5", "sáu": "6", "bảy": "7"}
_WORDNUM_RE = re.compile(r"\b(một|hai|ba|bốn|năm|sáu|bảy)\s+(?=tầng|lầu|tấm|phòng ngủ|pn\b|wc|toilet)")


def mask_phone(s):
    """Phone numbers -> [PHONE], e-mail addresses -> [EMAIL].  A value that is not text (None, NaN, a bool) is returned unchanged."""
    if not isinstance(s, str):
        return s
    return PHONE.sub("[PHONE]", EMAIL.sub("[EMAIL]", s))


def mask_frame(df):
    """mask_phone on every text cell of a table about to be written.  Id columns (`record_id`, `site_street_id` ...: hex or
    numeric codes, not contact details) are left as they are."""
    from pandas.api.types import is_string_dtype

    for col in df.columns:
        if not col.endswith("_id") and is_string_dtype(df[col].dtype):
            df[col] = df[col].map(mask_phone)
    return df


def squash(s):
    """Lower case with every non-word character removed, by Python's Unicode `re` (the duplicate key must not depend on the
    pandas string backend: under pyarrow `\\W` is ASCII and 'nhà' became 'nh').  A value that is not text is returned unchanged."""
    return re.sub(r"\W+", "", s.lower()) if isinstance(s, str) else s


def drop_deposits(text):
    """The text with deposits / down payments / loans blanked, before the amounts in it are compared with the price box."""
    return DEPOSIT.sub(lambda m: " " * len(m.group(0)), text)


def norm(title, body=""):
    """Lower case, NFC, phones masked (so their digits are never read as sizes), spaces collapsed."""
    t = unicodedata.normalize("NFC", f"{title or ''} . {body or ''}").lower()
    t = mask_phone(t)
    t = _WORDNUM_RE.sub(lambda m: _WORDNUM[m.group(1)] + " ", t)
    return re.sub(r"\s+", " ", t)


def _blank(rx, text):
    """Replace every match by spaces of the same length, so positions in the text stay valid."""
    return rx.sub(lambda m: " " * len(m.group(0)), text)


def _f(whole, dec=None, m_dec=None):
    """'4' / '4,5' / '4.5' / '4m5' / '4m50' / '4m07' -> float."""
    return float(whole) + (float("0." + (dec or m_dec)) if (dec or m_dec) else 0.0)


# A side of a plot may be written 4 | 4,5 | 4.5 | 4m5 | 4m50.  '4m2' depends on where it stands:
#   before 'x' or 'dài', or after 'dài'  -> a length, 4.2 m      ('4m2 x 15m', 'ngang 4m2 dài 15m', 'dài 9m2')
#   last number of 'a x b'               -> 'm2' is the unit of the product ('5x19m2' = 5 x 19)
_N1 = r"(\d{1,3})(?:[.,](\d{1,2})|m(\d{1,2})(?!\d))?"
_N2 = r"(\d{1,3})(?:[.,](\d{1,2})|m(\d{2}|[013-9])(?!\d))?"
_DIM_X = re.compile(rf"(?<![\d.,x×*/m]){_N1}\s*(?:m|mét)?\s*[x×*]\s*{_N2}(?!\d)(?![.,]\d)"
                    r"(?!\s*(?:m\s*)?(?:t\b|tầng|tang|lầu|tấm))")          # '35m2 x 3 tầng' is an area times floors, not two sides
_DIM_W = re.compile(rf"(?:ngang|chiều rộng|rộng|mặt tiền|mt)\s*:?\s*{_N1}\s*(?:m|mét)?[\s,;.\-x×]*"
                    rf"(?:chiều dài|dài|sâu)\s*:?\s*{_N1}")


def dims(text):
    """All 'a x b' and 'ngang a dài b' pairs in metres, in reading order.  Width = first number."""
    out = []
    for rx in (_DIM_X, _DIM_W):
        for m in rx.finditer(text):
            a, b = _f(*m.group(1, 2, 3)), _f(*m.group(4, 5, 6))
            if rx is _DIM_X and m.group(3) == "2" and a >= 20:      # '35m2 x 4': an area, not a side of 35.2 m
                continue
            if 1.5 <= min(a, b) <= 60 and 3 <= max(a, b) <= 300:
                out.append((m.start(), a, b))
    return [(a, b) for _, a, b in sorted(out)]


_AREA = re.compile(r"(?<![\d.,/])(\d{1,3}(?:[.,]\d{3})+|\d{1,5}(?:[.,]\d{1,2})?)\s*(?:m2|m²|m\^2|mét vuông|met vuong|m vuông)")
_FLOOR_CTX = re.compile(r"sử dụng|dtsd|sàn")
_BUILT_CTX = re.compile(r"xây dựng|dtxd")


def areas(text):
    """All areas in m² mentioned in the text, as (value, kind).  kind = 'floor' when the 25 characters before the
    number or the 10 after it speak of usable / floor area ('dtsd 150m2', '118m2 sàn'), 'built' when they speak of
    the built footprint ('xây dựng 60m2'), else 'any'."""
    out = []
    for m in _AREA.finditer(text):
        s = m.group(1)
        v = float(re.sub(r"[.,]", "", s)) if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", s) else float(s.replace(",", "."))
        near = text[max(0, m.start() - 25):m.start()] + " " + text[m.end():m.end() + 10]
        kind = "floor" if _FLOOR_CTX.search(near) else "built" if _BUILT_CTX.search(near) else "any"
        out.append((v, kind))
    return out


_TANG = re.compile(r"(?<![\d.,/])(\d{1,2})\s*(?:tầng|tấm)(?!\s*(?:hầm|lửng))")
# 'trệt 2 lầu', '1 trệt, 1 lửng, 3 lầu', 'trệt + 3 lầu': the ground floor is named, so the count is explicit
_TRET_LAU = re.compile(r"trệt(?:[^.\d]{0,8}\d?\s*(?:lửng|lững))?[^.\d]{0,20}?(\d{1,2})\s*lầu")
_SEP = r"[\s,+&\-]*"
_TRET_LAU0 = re.compile(rf"trệt{_SEP}(?:\d?\s*(?:lửng|lững){_SEP})?lầu")      # 'trệt lầu', 'trệt, lửng, lầu': one upper floor, no number
_LAU = re.compile(r"(?<![\d.,/])(\d{1,2})\s*lầu")
_CAP4 = re.compile(rf"cấp\s*(?:4|bốn|iv)\b|c4\b|nhà trệt(?!{_SEP}(?:\d\s*)?(?:(?:lửng|lững){_SEP})?(?:\d\s*)?lầu)")   # not 'nhà trệt 2 lầu'
# what may be built, not what stands: 'giấy phép xây dựng 5 tầng', 'xây được trệt 3 lầu', 'tiện xây mới 6 tầng', 'móng 4 tầng'
_FUTURE = re.compile(r"(?:gpxd|giấy phép|cấp phép|phép xây|được xây|cho xây|xây được|xây tối đa|có thể (?:xây|lên|nâng)|lên được|lên thêm|nâng thêm|"
                     r"tiện xây|tiện xd|thích hợp xây|phù hợp xây|xây tự do|quy hoạch (?:xây|được|cho|cao|tối đa)|qhxd|qh xây|chỉ tiêu|"
                     r"khu vực (?:xây|cho|được)|hàng xóm xây|xung quanh (?:toàn|đều|xây)|móng (?:thiết kế|chịu|lên|sẵn|chờ|cho|xây|\d)|"
                     r"phát triển công trình|dự kiến|sẽ xây)[^.;,]{0,30}$")


def _standing(rx, text):
    """First match of rx that speaks of the house as it stands, i.e. not introduced by a permit / possibility word."""
    for m in rx.finditer(text):
        if not _FUTURE.search(text[max(0, m.start() - 48):m.start()]):
            return m
    return None


def floors(text):
    """Number of floors of the house as it stands, and the pattern used.  Convention: ground floor + upper floors;
    mezzanine (lửng), rooftop terrace (sân thượng), tum and basement are not counted.
      'trệt ... N lầu' -> N + 1 ('tret_lau')      'trệt lầu' with no number -> 2 ('tret_lau0')
      'N tầng' / 'N tấm' -> N ('tang')            'cấp 4' / 'nhà trệt' -> 1 ('cap4')
    No value: 'N lầu' without 'trệt' (sellers mean N or N + 1 about equally: pattern 'lau'); 'cấp 4' next to a floor
    count that is not a permit ('conflict'); floors that may be built in the future are skipped."""
    cap4 = bool(_CAP4.search(text))
    m = _standing(_TRET_LAU, text)
    if m and 1 <= int(m.group(1)) <= 19:
        return (np.nan, "conflict") if cap4 else (float(m.group(1)) + 1, "tret_lau")
    m = _standing(_TANG, text)
    if m and 1 <= int(m.group(1)) <= 20:
        return (np.nan, "conflict") if cap4 and int(m.group(1)) > 1 else (float(m.group(1)), "tang")
    if _standing(_TRET_LAU0, text):
        return (np.nan, "conflict") if cap4 else (2.0, "tret_lau0")
    if _standing(_LAU, _blank(_TRET_LAU, text)):       # a 'lầu' inside a skipped 'trệt ... N lầu' permit is not a bare one
        return np.nan, "lau"
    return (1.0, "cap4") if cap4 else (np.nan, "")


_BED = re.compile(r"(?<![\d/.,])(\d{1,2})\s*(?:pn\b|phòng ngủ|phòng ngu|p\.?\s?ngủ|ngủ\b)")
_WC = re.compile(r"(?<![\d/.,])(\d{1,2})\s*(?:wc|toilet|tolet|nhà vệ sinh|phòng vệ sinh|vệ sinh|nvs|phòng tắm)\b")


_ROOMS_LATER = re.compile(r"(?<!\w)(?:có thể|dễ|dễ dàng|sau này|được phép|cho phép|muốn|sẽ|dự kiến|dự định)\s+(?:\w+\s+){0,3}$")


def _room_count(rx, text, top):
    """First count of rooms that is not a possibility ('có thể xây 4 phòng ngủ', 'sẽ làm 5 pn')."""
    for m in rx.finditer(text):
        if _ROOMS_LATER.search(text[max(0, m.start() - 30):m.start()]):
            continue
        return float(m.group(1)) if 1 <= int(m.group(1)) <= top else np.nan
    return np.nan


def bedrooms(text):
    return _room_count(_BED, text, 30)


def toilets(text):
    return _room_count(_WC, text, 20)


# "hẻm 5m", "đường trước nhà 5m5", "hẻm xe hơi rộng 3,5m", "ngõ ô tô 4 m"
_ROAD = re.compile(
    r"(đường|hẻm|hẽm|ngõ|ngách|kiệt)\s+"
    r"(?:(?:xe hơi|xe hoi|ô tô|oto|ôtô|ba gác|xe tải|rộng|trước nhà|thông|bê tông|nhựa|trải nhựa|vào|"
    r"hiện hữu|nội bộ|chính|lớn|ngang|khoảng|chừng|tầm|đến|tới|:)\s*){0,3}"
    r"(\d{1,2})(?:[.,](\d))?\s*(?:m|mét)(\d)?(?![a-zê²\d])")
# not the road in front as it is today: a distance to another road ('cách đường 20m', 'ra hẻm xe hơi 10m'), a planned
# width ('lộ giới đường 12m', 'quy hoạch mở đường 20m'), the pavement ('lề đường 3m'), the road behind
_ROAD_SKIP = re.compile(r"(?<!\w)(?:cách|ra|gần|sát|tới|đến|kế|cạnh|giáp|sau|(?<!không )(?<!ko )(?<!k )lộ giới|quy hoạch|qh|mở rộng|mở|làm|lề|"
                        r"vỉa hè|tương lai)\s*(?:là\s*|mặt tiền\s*|mt\s*|ngay\s*|thành\s*|lên\s*|đầu\s*)*$")


def road_width(text):
    """Width in metres of the road / alley in front of the house as it is today, and the word it was attached to
    (đường, hẻm, ngõ ...).  `lộ giới` (the planned width) is never used."""
    for m in _ROAD.finditer(text):
        v = _f(m.group(2), m.group(3), m.group(4))
        if 1 <= v <= 60 and not _ROAD_SKIP.search(text[max(0, m.start() - 28):m.start()]):
            return v, m.group(1)
    return np.nan, ""


_CAR_ALLEY = r"(?:hẻm|hẽm|ngõ|ngách|kiệt|đường)\s*(?:xe hơi|xe hoi|xh\b|ô tô|oto|ôtô|ô-tô|xe tải|xe 7 chỗ)|\bhxh\b|\bhxt\b"
_CAR_NAME = r"(?:ô tô|oto|ôtô|xe hơi|xe tải|xe 4 bánh|xe 7 chỗ)"
_CAR = re.compile(_CAR_ALLEY + "|" + _CAR_NAME + r"\s*(?:vào|vô|đỗ|đậu|tránh|đi|quay đầu|tới|đến|ngủ|chạy|ra vào|tận)")
_CAR_NEAR = re.compile(   # a car road NEAR the house, or a car that stops short of it: says nothing about the house itself
    r"(?<!\w)(?:cách|ra|gần|sát|tới|đến|kế|cạnh|lên)\s+(?:(?:mặt tiền|mt|đầu|ngay|được)\s+)?(?:" + _CAR_ALLEY + ")|"
    r"(?:" + _CAR_ALLEY + "|" + _CAR_NAME + r"\s*(?:đỗ|đậu|vào|tới|đến|dừng|để))[^.,;]{0,12}?cách\s*(?:nhà|căn|cửa)?\s*(?:chỉ\s*|khoảng\s*|chừng\s*|tầm\s*)?\d|"
    + _CAR_NAME + r"\s*(?:đỗ|đậu|để|dừng)\s*(?:ở\s*|qua đêm\s*)?(?:đầu|ngoài|gần|cách)")
_CAR_NO = re.compile(
    r"(?<!\w)(?:không|ko|k|chưa)\s+(?:phải\s+|có\s+|là\s+)*(?:" + _CAR_ALLEY + ")|"
    + _CAR_NAME + r"\s*(?:không|ko|chưa)\s*(?:vào|vô|tới|đến)|"
    r"(?:hẻm|hẽm|ngõ|ngách|kiệt) (?:xe máy|ba gác|xe ba gác|honda)")


def car_access(text):
    """Can a car reach the house?  Returns (value, kind):
      (True, 'yes')    the text says so ('hẻm xe hơi', 'ô tô vào tận nhà', 'ô tô đỗ cửa')
      (False, 'no')    the text says it cannot ('không phải hẻm xe hơi', 'hẻm ba gác', 'ngõ xe máy')
      (NaN, 'both')    it says both; (NaN, 'near') it only speaks of a car road near the house or a car parked away
      (NaN, '')        silent."""
    near = bool(_CAR_NEAR.search(text))
    t = _blank(_CAR_NEAR, text)
    no = bool(_CAR_NO.search(t))
    yes = bool(_CAR.search(_blank(_CAR_NO, t)))
    if yes and no:
        return np.nan, "both"
    return (True, "yes") if yes else (False, "no") if no else (np.nan, "near" if near else "")


# ---------------------------------------------------------------- legal status, direction, furnishing
# Each returns (label, match) so the report can show the words that decided; (None, None) when the text is silent.
_SO = r"sổ(?:\s+(?:hồng|đỏ))?(?:\s+riêng)?"
_LG_CMP = re.compile(   # a comparison or a denial of a weak title: 'rẻ hơn giấy tay', 'giá như nhà vi bằng', 'không phải sổ chung'
    r"(?<!\w)(?:hơn|như|không phải|ko phải|k phải|không|ko|chẳng)\s+(?:nhà\s+|là\s+|mua bán\s+|công chứng\s+)*"
    r"(?:giấy (?:tờ )?(?:viết )?tay|sổ (?:hồng |đỏ )?chung|vi bằng|đồng sở hữu)")
_LG_WAIT = re.compile(r"(?:(?:chờ|đợi)\s+(?:ra\s+|cấp\s+|làm\s+|tách\s+)?|đang\s+(?:ra|làm|tách|cấp|chờ|xin)\s+|chuẩn bị\s+(?:ra|có|cấp)\s+|"
                      rf"sắp\s+(?:ra|có|cấp|được cấp)\s+){_SO}|{_SO}\s+(?:đang làm(?! hoàn công)|đang chờ|đang ra|sắp ra|sắp có)")
_LG_NONE = re.compile(rf"(?<!\w)(?:chưa|không|ko|k)\s+(?:có\s+|được cấp\s+|ra\s+|cấp\s+)?{_SO}")
_LG_OWN = re.compile(r"sổ (?:hồng |đỏ )?riêng|\bshr\b|\bsh riêng|sổ (?:hồng|đỏ) chính chủ|\bsđcc\b|\bshcc\b")
_LG_HAND = re.compile(r"giấy (?:tờ )?(?:viết )?tay")
_LG_SHARED = re.compile(r"sổ (?:hồng |đỏ )?chung|vi bằng|đồng sở hữu")
_LG_HAS = re.compile(r"sổ (?:hồng|đỏ)|có sổ|sổ sẵn|giấy chứng nhận|gcn\b")


def legal(text):
    """Legal status in the site's own labels, only when the text points one way.
    Comparisons and denials of a weak title are dropped first.  Then: a title on its way ('sắp có sổ hồng riêng',
    'đang làm sổ') -> 'Đang chờ sổ'; 'chưa / không có sổ' with no word of waiting -> 'Không có sổ'; own title, shared
    title / vi bằng, hand-written paper -> their label; an own title stated next to a weak one ('mỗi nhà 1 sổ hồng
    riêng - đồng sở hữu - công chứng vi bằng') -> nothing.  A bare 'sổ hồng' / 'có sổ' counts only when nothing else is said."""
    t = _blank(_LG_CMP, text)
    wait = _LG_WAIT.search(t)
    t = _blank(_LG_WAIT, t)
    none = _LG_NONE.search(t)
    t = _blank(_LG_NONE, t)
    found = [(lab, m) for lab, m in [("Đang chờ sổ", wait), ("Không có sổ", None if wait else none), ("Đã có sổ", _LG_OWN.search(t)),
                                     ("Giấy tờ viết tay", _LG_HAND.search(t)), ("Sổ chung / công chứng vi bằng", _LG_SHARED.search(t))] if m]
    labs = {lab for lab, _ in found}
    weak = labs & {"Giấy tờ viết tay", "Sổ chung / công chứng vi bằng"}
    if weak and "Đã có sổ" not in labs and "Đang chờ sổ" not in labs:      # 'chưa có sổ, mua bán vi bằng', 'giấy tay, vi bằng': one weak title
        lab = "Giấy tờ viết tay" if "Giấy tờ viết tay" in weak else "Sổ chung / công chứng vi bằng"
        return next(f for f in found if f[0] == lab)
    if len(found) == 1:
        return found[0]
    if found:
        return None, None
    m = _LG_HAS.search(t)
    return ("Đã có sổ", m) if m else (None, None)


_DIR_AB = {"đn": "Đông Nam", "đb": "Đông Bắc", "tn": "Tây Nam", "tb": "Tây Bắc"}
_DIR = re.compile(
    r"hướng\s*(?:nhà|cửa|chính|đất)?\s*[:\-]?\s*(?:chính\s+)?"
    r"(đông\s*[\-–]?\s*nam|đông\s*[\-–]?\s*bắc|tây\s*[\-–]?\s*nam|tây\s*[\-–]?\s*bắc|đông|tây|nam|bắc|đn|đb|tn|tb)\b"
    r"(?!\s*(?:ninh|kỳ|định|giang|hà|sơn|á|âu|mỹ|bộ|trung|sài|nguyên|hồ|ban|tứ))")   # 'hướng tây ninh', 'hướng nam kỳ ...'


def direction(text):
    """Direction the house faces ('hướng đông nam', 'hướng: TB'), only when the text names exactly one."""
    found = {}
    for m in _DIR.finditer(text):
        d = re.sub(r"\s*[\-–]\s*|\s+", " ", m.group(1))
        found.setdefault(_DIR_AB.get(d, d.title()), m)
    return next(iter(found.items())) if len(found) == 1 else (None, None)


_FURNISH = [  # first pattern that matches wins
    ("Nội thất cao cấp", re.compile(r"nội thất (?:cao cấp|sang trọng|xịn|nhập khẩu|đẳng cấp|luxury|5 sao|5\*|vip)|"
                                    r"(?:full|tặng|để lại) (?:toàn bộ )?nội thất (?:cao cấp|xịn|sang)")),
    ("Nội thất đầy đủ", re.compile(r"full nội thất|full nt\b|nội thất (?:đầy đủ|full)|đủ nội thất|"
                                   r"(?:đầy đủ|tặng|bao|để lại|kèm|tặng lại|có sẵn|trang bị) (?:toàn bộ |full |hết |lại )?nội thất")),
    ("Hoàn thiện cơ bản", re.compile(r"hoàn thiện cơ bản|nội thất cơ bản|nội thất (?:dính|liền) tường")),
    ("Bàn giao thô", re.compile(r"(?:nhà|bàn giao|giao|xây|hoàn thiện) thô\b|thô chưa hoàn thiện")),
]
FURNISH2 = {"Nội thất cao cấp": "Full", "Nội thất đầy đủ": "Full", "Hoàn thiện cơ bản": "Basic", "Bàn giao thô": "Basic"}


_FURNISH_NO = re.compile(r"(?<!\w)(?:không|ko|chưa|k)\s+(?:có\s+|tặng\s+|kèm\s+|bao\s+|bao gồm\s+|để lại\s+|bàn giao\s+|gồm\s+)?"
                         r"(?:full\s+|toàn bộ\s+|đầy đủ\s+)?nội thất(?:\s+(?:cao cấp|đầy đủ|full|xịn))?")


def furnish_level(text):
    """Furnishing in the site's four labels.  The level (cao cấp / đầy đủ) is NOT reliable from text (see the report);
    FURNISH2 collapses the four labels to Full / Basic, which is.  A negation ('không tặng nội thất') gives nothing."""
    text = _blank(_FURNISH_NO, text)
    for label, rx in _FURNISH:
        m = rx.search(text)
        if m:
            return label, m
    return None, None


# ---------------------------------------------------------------- extra facts and scope
# Each returns (value, match).  Value None = the text does not say; nothing is ever set to False just because the
# text is silent.
_NO = r"(?<!\w)(?:không|ko|k|chưa)\s+(?:có\s+|phải\s+|là\s+|làm\s+)*"
_MAYBE = r"(?<!\w)(?:có thể|tiện(?! ích| nghi)|dễ|dễ dàng|sau này|được phép|cho phép|muốn)\s+(?:\w+\s+){0,3}?"
_BESIDE = r"(?<!\w)(?:gần|cách|kế|kế bên|sát|cạnh|bên cạnh|đối diện|liền kề)\s+(?:với\s+)?(?:\d+\s+căn\s+)?"
_ELEV = re.compile(r"thang máy")
_ELEV_NO = re.compile(   # a shaft left for later, or 'no elevator': the house has none today
    r"(?<!\w)(?:(?:ô|hố|giếng trời|vị trí|chỗ) (?:chờ|để|lắp|làm) (?:sẵn )?(?:lắp |làm )?thang máy|"
    r"(?:chờ|chừa|trừ) (?:sẵn )?(?:ô |hố |vị trí |chỗ )?(?:lắp |làm |để lắp )?thang máy|"
    r"(?:có thể|tiện|dễ|dễ dàng|sau này|sửa|thêm tầng) (?:lắp|làm|gắn|thiết kế|bố trí) (?:thêm |đặt )?thang máy|"
    r"(?:lắp|làm|gắn) thang máy (?:thoải mái|được|sau|dễ)|(?:không|chưa|ko) (?:có )?thang máy)")
_CORNER_W = r"căn góc|lô góc|nhà góc"
_CORNER = re.compile(_CORNER_W + r"|góc (?:2|hai|3|ba) mặt|(?<![\dm.,])(?:2|hai|3|ba) mặt tiền|(?<![\dm.,])(?:2|hai) mt\b|"
                     r"(?<![\dm.,])2mt\b|(?<![\dm.,])(?:2|hai|3|ba) mặt (?:đường|hẻm|phố|ngõ)")
_ROOFTOP_W = r"sân thượng|sân thương"
_ROOFTOP = re.compile(_ROOFTOP_W + r"|(?:lầu|lửng|tầng|tấm)\W{0,3}st\b")
_MEZZ_W = r"(?:gác )?(?:lửng|lững)|gác (?:suốt|đúc|gỗ|xép)"
_MEZZ = re.compile(_MEZZ_W + r"|có gác")
_FURN_NEW = re.compile(   # new furniture / paint / rooms, not a new house: 'nội thất mới 100%', 'máy lạnh mới tinh'
    r"(?:nội thất|\bnt\b|đồ đạc|đồ dùng|thiết bị|máy lạnh|tủ|bếp|giường|sofa|sơn)(?:(?!\bnhà\b)[^.;]){0,25}?mới (?:100|tinh|keng|toanh)")
_NEW = re.compile(r"mới xây|(?<!xây )(?<!xây dựng )(?<!xây lại )(?<!làm )(?<!cất )(?<!cần )(?<!mua )nhà mới(?! sửa)|mới 100|mới tinh|mới keng|mới toanh|"
                  r"xây mới (?:năm|20\d\d|hoàn toàn|100|tinh)|nhà (?:vừa )?xây mới")
# 'bán đất tặng nhà', 'bán giá đất', 'tiện xây mới' are selling slogans, not evidence that the house is old -> not used
_OLD = re.compile(r"nhà cũ(?!ng)|nhà nát|nhà đã cũ|nhà xuống cấp|cấp 4 cũ|nhà (?:\d tầng |cấp 4 )?(?:đã )?cũ\b|xác nhà")
_HC = re.compile(r"hoàn công")
_HC_NO = re.compile(r"(?<!\w)(?:(?:chưa|không|ko|k) (?:có |kịp |làm |được )?|đang (?:làm |chờ |xin |tiến hành )?(?:thủ tục |hồ sơ |giấy )?|"
                    r"(?:chờ|đợi|sẽ|sắp) (?:làm )?)hoàn công")
_HC_SOFT = re.compile(   # an offer or a cost, not a statement that it is done: 'hỗ trợ hoàn công', 'bao hoàn công', 'phí hoàn công'
    r"(?<!\w)(?:hỗ trợ|bao|cam kết|lo|giúp|tặng|làm|xin|phí|chi phí|thủ tục|hồ sơ|có thể|dễ|tiện|kịp)\s+"
    r"(?:làm\s+|xin\s+|thủ tục\s+|hồ sơ\s+|chi phí\s+|phí\s+|giấy\s+)*hoàn công")


_ELEV_LATER = re.compile(r"(?<!\w)(?:sẽ|sắp|dự kiến|dự định|đang) (?:lắp|làm|gắn|đặt|thi công|bố trí) (?:đặt |thêm )?thang máy")


def elevator(text):
    """True = the text says the house has one; False = it says there is none today (a shaft left for later, 'không
    thang máy'); None = silent, a plan ('sẽ lắp thang máy'), or it says both."""
    text = _blank(_ELEV_LATER, text)
    no = _ELEV_NO.search(text)
    rest = _ELEV.search(_blank(_ELEV_NO, text)) if no else _ELEV.search(text)
    if no:
        return (None, None) if rest else (False, no)
    return (True, rest) if rest else (None, None)


def _tri(pos, neg, soft):
    """Reader of a yes / no fact.  Phrases matched by `soft` (a possibility, a neighbour's house) are ignored.  Then
    True = only stated, False = only denied, None = silent or both."""
    def f(text):
        t = _blank(soft, text)
        n = neg.search(t)
        p = pos.search(_blank(neg, t))
        if p and n:
            return None, None
        return (True, p) if p else (False, n) if n else (None, None)
    return f


# corner house, or two / three frontages (streets or alleys); not 'kế căn góc', 'cách lô góc 1 căn'
corner = _tri(_CORNER, re.compile(_NO + "(?:" + _CORNER_W + ")"), re.compile(_BESIDE + "(?:" + _CORNER_W + ")"))
# sân thượng, also written 'st' after the floors ('trệt 2 lầu st'); not 'có thể làm sân thượng'
rooftop = _tri(_ROOFTOP, re.compile(_NO + "(?:" + _ROOFTOP_W + ")"), re.compile(_MAYBE + "(?:" + _ROOFTOP_W + ")"))
# lửng / gác; not 'có thể làm gác lửng'
mezzanine = _tri(_MEZZ, re.compile(_NO + "(?:" + _MEZZ_W + r"|gác\b)"), re.compile(_MAYBE + "(?:" + _MEZZ_W + ")"))


def condition(text):
    """'new' / 'old' for the HOUSE, only when the text is clear and does not say both.  New furniture ('nội thất mới
    100%') says nothing about the house; 'tiện xây mới' decides nothing."""
    t = _blank(_FURN_NEW, text)
    new, old = _NEW.search(t), _OLD.search(t)
    if new and old:
        return None, None
    return ("new", new) if new else ("old", old) if old else (None, None)


def completion(text):
    """Hoàn công: False when the text says it is not done or still under way ('chưa hoàn công', 'đang làm thủ tục hoàn
    công'); True when it states it with no such word ('đã hoàn công', 'sổ hồng hoàn công đầy đủ'); an offer or a cost
    ('hỗ trợ hoàn công', 'bao hoàn công') says nothing; both -> nothing."""
    no = _HC_NO.search(text)
    yes = _HC.search(_blank(_HC_SOFT, _blank(_HC_NO, text)))
    if no and yes:
        return None, None
    return (False, no) if no else (True, yes) if yes else (None, None)


# ---------------------------------------------------------------- scope of the study
# The study predicts the asking price of ONE detached house (street house, alley house, villa, terraced house).
# scope() applies one definition to every source.  It never looks at the price, and its result is not a model feature.
_ASSET_TYPE = (r"khách sạn|\bks\b|nhà nghỉ(?! dưỡng)|hotel|motel|homestay|dãy (?:nhà )?trọ|nhà trọ|dãy phòng|\bchdv\b|"
               r"căn hộ dịch vụ|\bccmn\b|chung cư mini|tòa (?:nhà )?căn hộ|toà (?:nhà )?căn hộ")
_ASSET = _ASSET_TYPE + r"|phòng trọ"      # 'phòng trọ' alone may be a few rooms behind an ordinary house
_ASSET_RX = re.compile(_ASSET)
_ASSET_TYPE_RX = re.compile(_ASSET_TYPE)
_ASSET_POT = re.compile(   # the word names a possibility or a neighbour, not the thing sold
    r"(?:xây|làm|mở|phù hợp|thích hợp|tiện|hoặc|hay|lên|đầu tư|kdoanh|kinh doanh|kd|dạng|kiểu|như)\W+(?:[\w.]+\W+){0,3}?(?:" + _ASSET + ")|"
    r"(?:gần|sát|cạnh|đối diện|khu|view|sau|bên|giữa|nhiều|toàn|phố)\W+(?:[\w.]+\W+){0,1}?(?:" + _ASSET + ")")
_LEAD = r"^\W*(?:cần |chính chủ |chủ |gấp |kẹt tiền |ngộp |em |tôi |mình |gia đình |\W)*"
_SELL = r"(?:cần )?(?:bán|sang nhượng|sang|chuyển nhượng)(?: gấp| nhanh| lỗ| rẻ| lại)*"
_ASSET_FIRST = re.compile(   # the title begins with the asset: 'bán dãy trọ ...', 'cần bán gấp khách sạn ...', 'chdv mặt tiền ...', 'bán nhà chdv ...'
    _LEAD + "(?:" + _SELL + r"(?: căn| tòa| toà| nhà| dãy)*\s*)?(?:" + _ASSET_TYPE + ")")   # only spaces in between: 'bán nhà + dãy trọ' is a house with rooms
_ASSET_TOWER = re.compile(r"(?:tòa|toà) (?:nhà )?(?:" + _ASSET_TYPE + r")|(?:tòa|toà) (?:nhà )?căn hộ")   # 'tòa chdv', 'toà nhà trọ', 'toà căn hộ'
_ASSET_NOW = re.compile(r"(?:đang|hiện) (?:[\w.]+ ){0,3}?(?:" + _ASSET_TYPE + ")")   # 'đang kinh doanh chdv'
_RENT_ROOMS = re.compile(r"(?<![\d.,/])(\d{1,3})\s*(?:phòng trọ|phòng cho thuê|phòng khép kín|p trọ|phòng chdv|chdv|căn hộ dịch vụ|"
                         r"căn hộ|phòng kinh doanh|phòng kd|phòng khách sạn|phòng ks|phòng đang cho thuê|phòng thuê|căn trọ)")
_HOUSE_WORD = re.compile(r"\bnhà\b|biệt thự|villa")
_ASSET_NHA = re.compile(r"(?:tòa|toà) nhà|nhà (?:trọ|nghỉ|chdv|căn hộ dịch vụ|dịch vụ)")    # 'nhà' that belongs to the asset's own name
# 'bán căn hộ chung cư ...', 'bán chung cư ...'.  'căn hộ' alone is not enough: sellers call a house of rooms to let 'căn hộ 5 tầng'
_APART_FIRST = re.compile(_LEAD + r"(?:" + _SELL + r"\W*)?(?:căn hộ\s+)?chung cư(?! mini)")
_LAND_FIRST = re.compile(_LEAD + _SELL + r"\W*(?:lô |miếng |mảnh |thửa |nền |\d+ ?(?:lô|nền) )?(?:đất|nền)\b|"
                         + _LEAD + r"(?:lô |miếng |mảnh |thửa )?đất (?:nền|thổ cư|mặt tiền|đẹp|vườn|ở|vàng|\d)")
_GIFT = r"(?:tặng|biếu|cho không)\W*(?:luôn |kèm |thêm |ngay |lại )*(?:\d+ )?(?:căn |dãy )?(?:nhà|biệt thự|phòng trọ|trọ|ki)"
_LAND_GIFT_T = re.compile(r"đất[^.]{0,20}" + _GIFT)        # in a title: 'bán đất tặng nhà', 'đất tặng nhà c4'
_GIFT_RX = re.compile(_GIFT)
_HOUSE_FACT = re.compile(r"phòng ngủ|\bpn\b|\d\s*(?:tầng|lầu|tấm)|nhà (?:cấp 4|c4|ở|\d)|căn nhà|(?:có|sẵn|kèm|và) nhà|wc|toilet|trệt")
_RENT_FIRST = re.compile(_LEAD + r"(?:cần )?cho thuê")
_BUSINESS = re.compile(r"sang (?:nhượng |lại |gấp )*(?:quán|mặt bằng|mb\b|shop|tiệm|spa|salon|cửa hàng|nhà hàng|karaoke|kiot|ki ốt|sạp)")
_MOBILE = re.compile(r"nhà (?:tiền chế )?di động|nhà lắp ghép|nhà container|nhà gỗ lắp ghép")
_FROM_PRICE = re.compile(r"(?:giá )?(?:chỉ )?từ\s*\d[\d.,]*\s*(?:tỷ|tỉ|ty\b|tr\b|triệu)(?!\s*\d*\s*(?:xuống|còn|về|->|→|-|–))|mở bán")   # 'chỉ từ 3,8 tỷ', 'mở bán 24 căn'; not 'giảm từ 7 tỷ xuống 6 tỷ'
_PER_UNIT = re.compile(r"(?:tỷ|tỉ|ty)\s*/\s*căn")
_PROJECT_TXT = re.compile(r"mở bán|giỏ hàng|quỹ căn|bảng hàng|chủ đầu tư|\bcđt\b")
_PROJECT_MANY = re.compile(r"mở bán|giỏ hàng|quỹ căn|bảng hàng|bảng giá|nhiều căn|nhiều lựa chọn|nhiều vị trí|nhiều diện tích|booking|giữ chỗ|đặt chỗ|"
                           r"chủ đầu tư|\bcđt\b|\d+\s*căn (?:cuối|đầu|duy nhất)")     # several units on offer, not one house


def rental_rooms(text):
    """Largest number of rental rooms / units the text states (0 when none)."""
    return max([int(x) for x in _RENT_ROOMS.findall(text)] or [0])


def scope(title, text, no_house_box=False):
    """Is the listing the sale of one detached house?  Returns (action, reason); action = 'remove', 'review' or ''.
    title = norm(title); text = norm(title, description); no_house_box = the floors AND bedrooms boxes are both empty.

    remove (the title states what is sold, and it is not a house):
      - hotel / guest house / homestay / serviced-apartment building / mini apartment block / boarding house:
        the title begins with it ('bán dãy trọ ...', 'chdv 5 tầng ...', 'bán nhà trọ ...'), or calls it a 'tòa ...',
        or names it, states 5+ rental rooms in the text and has no house word of its own ('30 phòng chdv thang máy ...');
      - land: the title begins with a land sale and nothing describes a house, or the house is a gift ('bán đất tặng nhà');
      - 'cho thuê ...' (rent), 'sang nhượng quán ...' (a business), a mobile / prefab house, a project advert with no
        single house and price: 'mở bán 24 căn', or a starting price ('chỉ từ 3,8 tỷ') together with words of several
        units on offer (giỏ hàng, quỹ căn, bảng giá, chủ đầu tư ...).  'chỉ từ' alone only marks the listing.
    review (kept, marked): the title names a rental asset next to a house ('bán nhà + dãy trọ'), or the text states 5+
      rental rooms or says the house is run as one today; the title sells land but the text describes a house; rent or
      sale; a project price per unit.  A number of rooms alone never removes a listing.
    untouched: a house that is good for business, rented out whole, 'tiện xây CHDV', 'gần khách sạn', with a few rooms let."""
    if _RENT_FIRST.search(title):
        return ("review", "rent or sale?") if re.search(r"\bbán\b", title) else ("remove", "for rent")
    if _BUSINESS.search(title):
        return "remove", "business transfer"
    if _MOBILE.search(title):
        return "remove", "mobile / prefab house"
    pot = bool(_ASSET_POT.search(title))
    named = bool(_ASSET_TYPE_RX.search(title)) and not pot
    rooms = rental_rooms(text)
    own_house_word = bool(_HOUSE_WORD.search(_blank(_ASSET_NHA, title)))
    if _ASSET_FIRST.search(title) or (named and _ASSET_TOWER.search(title)) or (named and rooms >= 5 and not own_house_word):
        return "remove", "hotel / serviced-apartment building / boarding house"
    if _APART_FIRST.search(title):
        return "remove", "apartment"
    land_first = bool(_LAND_FIRST.search(title))
    if _LAND_GIFT_T.search(title) or (land_first and _GIFT_RX.search(text)):
        return "remove", "land sold with a house as a gift"
    if land_first:
        if no_house_box or not _HOUSE_FACT.search(text):
            return "remove", "land only"
        return "review", "land sale with a house?"
    from_price = bool(_FROM_PRICE.search(title))
    if "mở bán" in title or (from_price and _PROJECT_MANY.search(text)):      # 'chỉ từ ...' alone does not remove
        return "remove", "project advert (no single house and price)"
    if named or (bool(_ASSET_RX.search(title)) and not pot) or rooms >= 5 or _ASSET_NOW.search(text):
        return "review", "rental asset?"
    if from_price or _PER_UNIT.search(title) or (_FROM_PRICE.search(text) and _PROJECT_TXT.search(text)):
        return "review", "project advert?"
    return "", ""
