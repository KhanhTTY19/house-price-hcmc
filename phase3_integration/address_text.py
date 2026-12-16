"""Text normalisation shared by the address scripts of Phase 3.  It never removes accents."""
import re
import unicodedata

_OLD = "òóỏõọ òóỏõọ ùúủũụ".split()                       # tone on the first vowel: hòa, khỏe, thúy
_NEW = "oàoáoảoãoạ oèoéoẻoẽoẹ uỳuýuỷuỹuỵ".split()        # tone on the second vowel: hoà, khoẻ, thuý
_TONE = {}
for olds, news, last in zip(_OLD, _NEW, "aey"):
    for i, o in enumerate(olds):
        _TONE[news[2 * i:2 * i + 2]] = o + last
_TONE_RX = re.compile(r"(?<!q)(" + "|".join(_TONE) + r")(?!\w)")


def norm(s):
    """NFC, lower case, single spaces, one convention for the place of the tone mark (hoà = hòa)."""
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip().lower()
    return _TONE_RX.sub(lambda m: _TONE[m.group(1)], s)
