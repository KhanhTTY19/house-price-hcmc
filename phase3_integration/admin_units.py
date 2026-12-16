"""Match the administrative address of a listing to the official lists: old unit of 30/06/2025 and new ward."""
import os
import re

import pandas as pd

from address_text import norm

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference")
UNIT = r"^(?:phường|xã|thị trấn|đặc khu|quận|huyện|thị xã|thành phố)\s+"
DISTRICT_ALIAS = {"long điền": "long đất", "đất đỏ": "long đất"}   # merged into Huyện Long Đất on 01/01/2025 (Resolution 1256)


def bare(s):
    """Name without the unit word and without a note in brackets: 'Phường Phú Hữu (Quận 9 cũ)' -> 'phú hữu', 'Phường 08' -> '8'."""
    return re.sub(r"^0(?=\d$)", "", re.sub(UNIT, "", re.sub(r"\s*\(.*?\)", "", norm(s))))


class Reference:
    def __init__(self):
        read = lambda f: pd.read_csv(os.path.join(REF, f), dtype=str)
        t, m, new = read("old_to_new_units.csv"), read("earlier_mergers.csv"), read("nso_new_units_2026-12-05.csv")
        self.districts = {bare(d): d for d in t.district_old_ref}
        self.new = {bare(n): c for n, c in zip(new.TenPhuongXa, new.MaPhuongXa)}
        self.new_name = dict(zip(new.MaPhuongXa, new.TenPhuongXa))
        self.current = {}                                         # unit of 30/06/2025: (district, ward) -> its code
        self.code_new = {}                                        # code of 30/06/2025 -> set of new codes
        for d, w, a, b in zip(t.district_old_ref, t.ward_old_ref, t.ward_old_code, t.ward_new_code):
            self.current[(bare(d), bare(w))] = a
            self.code_new.setdefault(a, set()).add(b)
        self.before = {}                                          # unit changed before 30/06/2025 -> set of codes of 30/06/2025
        for d, a, b in zip(m.district_old_ref, m.ward_before, m.ward_after):
            self.before.setdefault((bare(d), bare(a)), set()).add(self.current[(bare(d), bare(b))])
        self.district_new = {}                                    # district -> new codes that contain a part of it
        for (d, _), c in self.current.items():
            self.district_new.setdefault(d, set()).update(self.code_new[c])

    def match(self, district_old, ward_old, ward_new):
        """-> district (official name), old_codes (possible units of 30/06/2025), options (possible new codes),
        code (new ward written by the source), old_ward_is, status"""
        d = bare(district_old)
        d = DISTRICT_ALIAS.get(d, d)
        w = bare(ward_old) if isinstance(ward_old, str) else None
        wn = bare(ward_new) if isinstance(ward_new, str) else None
        code = self.new.get(wn)
        # a name that survived a boundary change stands for all its parts, so 'before' comes first
        old = self.before.get((d, w)) or ({self.current[(d, w)]} if (d, w) in self.current else set())
        options = set().union(*(self.code_new[c] for c in old))
        kind = ("changed before 07/2025" if (d, w) in self.before else "unit of 30/06/2025" if old else "missing" if w is None
                else "same new name in both fields" if w == wn else "unknown name")
        if options:
            status = ("ambiguous" if len(options) > 1 else "confirmed") if code in options else "conflict"
        elif code is None or kind == "unknown name" or code not in self.district_new.get(d, ()):
            status = "conflict"
        else:
            status = "new ward only"
        return {"district": self.districts.get(d), "old_codes": old, "options": options, "code": code, "old_ward_is": kind, "status": status}

    def resolve(self, district_old, ward_old, ward_new, evidence=None):
        """The rules -> (district_old_ref, ward_old_code, ward_new_code, ward_new_status).
        evidence: (verdict, new code) of reference/ward_text_evidence.csv for this listing, or None."""
        m = self.match(district_old, ward_old, ward_new)
        old, new, status = m["old_codes"], None, m["status"]
        verdict, said = evidence or (None, None)
        if status in ("confirmed", "new ward only"):
            new = m["code"]
        elif status == "conflict" and len(m["options"]) == 1:
            new, status = next(iter(m["options"])), "corrected"
        elif verdict == "used" and said in (m["options"] or self.district_new[DISTRICT_ALIAS.get(bare(district_old), bare(district_old))]):
            new, status = said, "from text"
            old = {c for c in old if said in self.code_new[c]}
        return m["district"], next(iter(old)) if len(old) == 1 else None, new, status
