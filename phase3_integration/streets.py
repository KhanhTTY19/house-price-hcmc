"""Split the street text of a listing into street name and alley.  Writes nothing."""
import re

from address_text import norm

ALLEY = r"(?:hẻm|hẽm|ngõ|ngách|kiệt|hxh|hẻm xe hơi)"
NUM = r"\d+[a-z]{0,2}(?:/\d+[a-z]{0,2})*"
# words that describe a road instead of naming it
DATES = {"3/2": "3 tháng 2", "ba tháng hai": "3 tháng 2", "30/4": "30 tháng 4", "26/3": "26 tháng 3", "27/4": "27 tháng 4", "22/12": "22 tháng 12", "2/9": "2 tháng 9",
         "cách mạng tháng tám": "cách mạng tháng 8", "cmt8": "cách mạng tháng 8", "cmt 8": "cách mạng tháng 8"}
NOT_A_NAME = re.compile(r"(?:đường\s+)?(?:nhựa|bê tông|đất|nội bộ|xe hơi|ô tô|oto|rộng|lớn|chính|hẻm|không tên|chưa (?:có tên|đặt tên)|tên khác|khác)"
                        r"(?:\s+(?:xe hơi|ô tô|nhựa|bê tông|lớn|rộng|thông|\d+\s*m?|kdc|khu dân cư))*")


def split_street(raw):
    """-> (street name or None, alley number or None, note).  'hẻm 549 lê văn thọ' -> ('lê văn thọ', '549', 'alley in street')"""
    if not isinstance(raw, str):
        return None, None, "missing"
    s = re.sub(r"[\s.,;:-]+$", "", norm(raw))
    alley, note = None, "plain"
    m = re.match(rf"(?:đường\s+)?{ALLEY}\s*(?:số\s*)?({NUM})?\s*[,-]?\s*(.*)$", s)
    if m and not s.startswith("đường kiệt"):
        alley, rest = m.groups()
        s, note = rest, "alley in street"
    s = re.sub(r"^(?:(?:đường|phố)\s+)+", "", s.split(",")[0]).strip()                 # text after a comma: ward, district
    if re.fullmatch(r"(?:số\s+)?\d+(?:[.,]\d+)?\s*(?:m|mét)(?:\s.*)?", s):                # a road width, not a name
        return None, alley, "not a name"
    if not s:
        return None, alley, "alley without street" if note != "plain" else "missing"
    if NOT_A_NAME.fullmatch(s):
        return None, alley, "not a name"
    s = re.sub(r"^(?:số\s*)?0*(\d+[a-z]?)$", r"số \1", s)              # 'đường 2', 'số 02', 'số4' -> 'số 2', 'số 4'
    s = re.sub(r"^(?:ql|quốc lộ)\s*0*(\d+\s*[a-z]?)$", lambda k: "quốc lộ " + k[1].replace(" ", ""), s)
    s = re.sub(r"^(?:tl|tỉnh lộ)\s*0*(\d+\s*[a-z]?)$", lambda k: "tỉnh lộ " + k[1].replace(" ", ""), s)
    s = re.sub(r"^(?:đt|dt)\s*-?\s*0*(\d+\s*[a-z]?)$", lambda k: "đt" + k[1].replace(" ", ""), s)
    s = re.sub(r"^(?:hl|hương lộ)\s*0*(\d+\s*[a-z]?)$", lambda k: "hương lộ " + k[1].replace(" ", ""), s)
    s = re.sub(r"(?<=[^\W\d] )0+(?=\d)", "", s)                                           # 'hiệp thành 07' -> 'hiệp thành 7'
    return DATES.get(s, s), alley, note
