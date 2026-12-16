"""The price written in the title and description of a listing, compared with the price field.

clean_nhatot.py and clean_alonhadat.py write the result to the column `price_text_check`.  The price itself is never changed by it.
Counts (run after the two cleaning programs):  python 02_clean_raw/price_text.py     -> tables/price_text_check.csv
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import textparse as tp  # noqa: E402
import extra_fields as X  # noqa: E402

NOT_LETTER = r"(?![^\W\d_])"

# an amount in tỷ, with an optional tail ('5 tỷ 2', '5ty250', '5 tỷ 200 triệu'), or in triệu
AMT_TY = re.compile(r"(?<![\d.,])(\d{1,3}(?:[.,]\d{1,3})?)\s*(?:tỷ|tỉ|ty|tỏi|ti(?=\s*\d))" + NOT_LETTER +
                    r"(?:\s*(\d{1,3})\s*(?:triệu|trieu|tr)" + NOT_LETTER +
                    r"|\s*(\d{1,3})(?![\d.,])(?!\s*(?:m\b|m2|m²|mét|tầng|lầu|pn|wc|phòng|%|x\b|sẹc|xẹt|căn|lô)))?")
AMT_TR = re.compile(r"(?<![\d.,])(\d{1,3}(?:[.,]\d{3})?|\d{1,3}[.,]\d)\s*(?:triệu|trieu|tr)" + NOT_LETTER)
KINDS = ["total", "per_m2", "rent_income", "old_price", "from_price", "discount", "finance", "small_amount"]


def amounts(text):
    """Every money amount in the text with its kind (see KINDS) and whether it is approximate / negotiable."""
    out, taken = [], []
    for m in AMT_TY.finditer(text):
        a = float(m.group(1).replace(",", "."))
        tail = m.group(2) or m.group(3)
        v = a + (int(m.group(2)) / 1000 if m.group(2) else int(tail) / 10 ** len(tail) if tail else 0)
        out.append((v * 1e9, m.start(), m.end()))
        taken.append((m.start(), m.end()))
    for m in AMT_TR.finditer(text):
        if any(s <= m.start() < e for s, e in taken):
            continue
        out.append((float(m.group(1).replace(".", "").replace(",", "")) * 1e6 if re.fullmatch(r"\d{1,3}[.,]\d{3}", m.group(1))
                    else float(m.group(1).replace(",", ".")) * 1e6, m.start(), m.end()))
    res = []
    for v, s, e in out:
        before, after = text[max(0, s - 35):s], text[e:e + 20]
        prev_end = max([pe for _, ps, pe in out if pe <= s], default=0)            # words after the previous amount only
        before = text[max(0, s - 35, prev_end):s]
        before = re.split(r"[,;|\n!?]|\.\s|\s-\s|–", before)[-1]              # ... and only the current phrase
        if re.match(r"\s*(?:/|một|mỗi|trên)\s*(?:m2|m²|m\b|mét|m vuông)", after) or re.search(r"đơn giá\s*:?\s*$", before):
            k = "per_m2"
        elif re.search(r"thuê|thu nhập|dòng tiền|doanh thu|lợi nhuận|thu về|thu nhập", before) or \
                re.match(r"\s*(?:/|một|mỗi)?\s*(?:tháng|th\b|năm)", after):
            k = "rent_income"
        elif re.search(r"giá cũ|giá trước|trước đây|ban đầu|từ giá|giảm từ|hạ từ|đã giảm từ|ngộp từ", before):
            k = "old_price"
        elif re.search(r"(?:chỉ\s+)?từ\s*$", before):
            k = "from_price"
        elif re.search(r"(?:giảm|hạ|bớt|chiết khấu|lỗ|rẻ hơn)(?:\s+(?!còn)\S+){0,3}\s*$", before):     # 'giảm sốc', 'hạ giá', 'rẻ hơn thị trường'; not '… còn 5 tỷ'
            k = "discount"
        elif re.search(r"vay|ngân hàng|bank|hỗ trợ|trả|cọc|thanh toán|góp|định giá|nợ|lãi|chênh|đầu tư thêm|xây thêm|chi phí", before) or \
                re.match(r"\s*(?:là\s*|đã\s*|là đã\s*)?(?:sở hữu|nhận nhà)", after):                        # 'chậm trả 1 tỷ', '700 triệu sở hữu ngay'
            k = "finance"
        elif v < 100e6:
            k = "small_amount"
        else:
            k = "total"
        approx = bool(re.search(r"(?:nhỉnh|hơn|gần|khoảng|tầm|trên|dưới|chừng|xấp xỉ|~)\s*$", before))
        nego = bool(re.search(r"^\s*(?:\(?\s*(?:tl|thương lượng|còn thương lượng|có thương lượng|bớt lộc))", after))
        res.append((k, v, approx, nego))
    return res


def text_price(text):
    """(status, value): the asking price stated in the text, only when every 'total' amount agrees within 1 %."""
    a = amounts(text)
    tot = [v for k, v, _, _ in a if k == "total"]
    if not tot:
        return ("no_amount" if not a else "no_total"), np.nan, a
    if max(tot) > min(tot) * 1.01:
        return "ambiguous", np.nan, a
    return "one_value", float(np.median(tot)), a


def compare(text_v, price):
    r = text_v / price
    if 900 <= r <= 1100 or 1 / 1100 <= r <= 1 / 900:
        return "unit (~1000x)"
    d = abs(r - 1)
    return "match (<=5%)" if d <= .05 else "differs 5-50%" if d <= .5 else "differs >50%"


def text_check(text, price):
    """The flag `price_text_check` of the clean tables: how the price stated in the text compares with the structured price.
    no_amount / no_total / ambiguous (the text gives no single asking price), else one of the compare() classes.
    A flag only: the price is never changed by it."""
    out = []
    for t, p in zip(text, price):
        st, v, _ = text_price(t)
        out.append(compare(v, p) if st == "one_value" and p == p and p > 0 else st)
    return out


def main():
    d = pd.concat([X.read_clean(s, usecols=["source", "price_vnd", "title", "description", "price_text_check"]) for s in ("nhatot", "alonhadat")], ignore_index=True)
    text = [tp.norm(a, b) for a, b in zip(d.title.fillna(""), d.description.fillna(""))]
    d["approximate"] = [any(ap for k, _, ap, _ in amounts(t) if k == "total") for t in text]          # 'hơn 5 tỷ', 'khoảng 5 tỷ'
    t = d.groupby("price_text_check").agg(nhatot=("source", lambda s: s.eq("nhatot").sum()), alonhadat=("source", lambda s: s.eq("alonhadat").sum()), listings=("source", "size"),
                                          text_price_approximate=("approximate", "sum"))
    t.insert(3, "pct", (100 * t.listings / len(d)).round(1))
    t.to_csv(os.path.join(os.path.dirname(__file__), "tables", "price_text_check.csv"))
    print(t)


if __name__ == "__main__":
    main()
