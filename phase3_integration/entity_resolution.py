"""Phase 3: estimate which listings are of one house and give them one house_group_id.  The price is never used.

Three rules link two listings; every link needs the same old district and compatible full house numbers.
  address  same street, same alley house number (such as 343/43), area within 15 %
  text     area within 5 %, and the price-free texts share at least half of their 4-word groups (same street, at most one
           attribute differs), or at least 70 % of them (street missing or different, no attribute differs)
  size     same street, area within 5 %, at least three of the five attributes agree, none differs, alley numbers do not
           differ, and chance <= 0.01 (estimated number of agreeing listings on that street; not the probability of a wrong link)
Attributes: width, length, floors, bedrooms, toilets.  Houses of a housing project share designs and texts, so only the
address rule may link them.  Two groups are joined only if no listing of one contradicts a listing of the other.
"""
import collections
import re

import numpy as np
import pandas as pd

from address_text import norm

ATTR = ["width_m", "length_m", "floors", "bedrooms", "toilets"]
TOL = np.array([.1, .25, 0, 0, 0]) + 1e-6                      # sellers round the width and the length
MAX_CHANCE, TEXT_SAME_STREET, TEXT_OTHER_STREET = .01, .5, .7
MONEY = re.compile(r"\d+(?:[.,x]\d+)*\s*(?:tỷ|tỉ|tỹ|tý|tỏi|ty|ti|triệu|tr|đồng|vnđ|đ)(?:x+|tl)?(?:\s*\d+(?:[.,]\d+)*(?:\s*(?:triệu|tr|tỷ))?)?(?!\w)"
                   r"|\d{1,3}(?:[.,]\d{3}){2,}")
NUM = r"\d+[a-k]?(?:/\d+[a-k]?)*(?![a-z\d])"
OTHER_NUMBERS = re.compile(r"(?<!\w)(?:quận|q|phường|p|f|ngã|ngõ ba|hương lộ|tỉnh lộ|quốc lộ|đường số|khu phố|kp|ấp|tổ)[\s.]*\d+(?!\w)")
PROJECT = re.compile(r"vinhomes|cityland|khang điền|compound|khu đô thị|căn mẫu|chủ đầu tư")


def numbers(D, S, text):
    """Full house number and alley number, from the address fields, else from the number written before the street name."""
    H, L = [], []
    for field, inside, alley, street, x, kind in zip(D.house_number, S.number_in_street, S.alley_no, S.street_name, text, D.house_type_std):
        h = norm(field) if isinstance(field, str) and field != "0" else inside
        h = h if isinstance(h, str) and re.fullmatch(NUM, h) else None
        alley = alley if isinstance(alley, str) else None
        if isinstance(street, str) and not street.startswith("số "):
            m = re.search(rf"(hẻm|hẽm|hxh|ngõ|kiệt|hẻm xe hơi)?\s*(?:số\s*)?(?<![\w/.,])({NUM})\s*,?\s*(?:đường\s+)?{re.escape(street)}(?!\w)", OTHER_NUMBERS.sub(" ; ", x))
            if m and m[1]:
                alley = alley or m[2]
            elif m and h is None:
                h = m[2]
        if h and "/" in h:
            alley = h.split("/")[0]
        elif h and kind == "Nhà hẻm":                           # an alley house with a number without "/": the number of the alley
            h, alley = None, alley or h
        H.append(h)
        L.append(alley.split("/")[0] if alley else None)
    return H, L


def compare(x, y):
    if not x or not y:
        return "unknown"
    return "same" if x == y else "unknown" if f"/{y}/" in f"/{x}/" or f"/{x}/" in f"/{y}/" else "different"


def text_pairs(D, grams, least=.5):
    """Similarity of every pair in one old district that shares at least half of its 4-word groups."""
    out = {}
    for idx in D.groupby("district_old_ref").indices.values():
        where, common = collections.defaultdict(list), collections.Counter()
        for i in idx:
            for g in grams[i]:
                where[g].append(i)
        for v in where.values():
            if 2 <= len(v) <= 60:                               # a group in more than 60 listings is a stock phrase
                common.update((v[a], v[b]) for a in range(len(v)) for b in range(a + 1, len(v)))
        for (i, j), n in common.items():
            if 2 * n >= least * (len(grams[i]) + len(grams[j])) * .5:
                s = len(grams[i] & grams[j]) / len(grams[i] | grams[j])
                if s >= least:
                    out[min(i, j), max(i, j)] = s
    return out


def pairs(D, S):
    """Candidate pairs with their evidence and the rule that links them (None: no link)."""
    text = [norm(f"{a} . {b}") for a, b in zip(D.title.fillna(""), D.description.fillna(""))]
    words = [re.findall(r"\w+", MONEY.sub(" ", t)) for t in text]
    sim = text_pairs(D, [frozenset(tuple(w[i:i + 4]) for i in range(len(w) - 3)) for w in words])
    H, L = numbers(D, S, text)
    project = D.project_name.notna().values | np.array([bool(PROJECT.search(t)) for t in text])
    A, V, key = D.land_area_m2.astype(float).values, D[ATTR].astype(float).values, D.street_key.values
    at_least = np.column_stack([np.zeros((len(D), 3), bool), D.bedrooms_is_more_than_10.fillna(False).astype(bool), D.toilets_is_7_or_more.fillna(False).astype(bool)])
    cand = set(sim)
    for idx in D.groupby("street_key").indices.values():
        idx = idx[np.argsort(A[idx], kind="stable")]
        for a, i in enumerate(idx):
            for j in idx[a + 1:]:
                if A[j] > 1.15 * A[i]:
                    break
                cand.add((min(i, j), max(i, j)))
    P = pd.DataFrame(sorted(cand), columns=["i", "j"])
    i, j = P.i.values, P.j.values
    P["sources"] = np.where(D.source.values[i] == D.source.values[j], D.source.values[i], "across")
    P["sim"] = [sim.get(p, np.nan) for p in zip(i, j)]
    P["same_street"] = (key[i] == key[j]) & pd.notna(key[i])
    P["ratio"] = np.maximum(A[i], A[j]) / np.minimum(A[i], A[j])
    P["house"], P["alley"] = [compare(H[a], H[b]) for a, b in zip(i, j)], [compare(L[a], L[b]) for a, b in zip(i, j)]
    known = ~(np.isnan(V[i]) | np.isnan(V[j]))
    agree = known & (np.abs(V[i] - V[j]) <= TOL)
    open_end = (at_least[i] & (V[j] >= V[i])) | (at_least[j] & (V[i] >= V[j]))      # "7 or more" against 9: not a difference, not an agreement
    agree, differ = agree & ~open_end, known & ~agree & ~open_end
    P["n_agree"], P["n_differ"], P["project"] = agree.sum(1), differ.sum(1), project[i] | project[j]

    # chance = share of listings on other streets that agree as this pair does x listings on this street
    on_street = D.groupby("street_key").record_id.transform("size").values
    P["chance"] = np.nan
    for k in P.index[P.same_street & (P.ratio <= 1.05) & (P.n_differ == 0) & (P.n_agree >= 3)]:
        cols, share = np.flatnonzero(agree[k]), []
        have = ~np.isnan(V[:, cols]).any(1) & (key != key[i[k]])
        for r in (i[k], j[k]):
            near = (np.maximum(A, A[r]) <= 1.05 * np.minimum(A, A[r])) & (np.abs(V[:, cols] - V[r, cols]) <= TOL[cols]).all(1)
            share.append((near & have).sum() / have.sum())
        P.loc[k, "chance"] = max(share) * on_street[i[k]]

    full = np.array([bool(h) and "/" in h for h in H])
    close = (P.ratio <= 1.05) & ~P.project
    size = close & P.chance.notna() & P.alley.ne("different")
    P["size_before_house_number"] = size                          # for the house-number check
    rule = {"address": P.same_street & P.house.eq("same") & full[i] & (P.ratio <= 1.15),
            "text": close & P.house.ne("different") & ((P.same_street & (P.sim >= TEXT_SAME_STREET) & (P.n_differ <= 1)) | (~P.same_street & (P.sim >= TEXT_OTHER_STREET) & (P.n_differ == 0))),
            "size": size & P.house.ne("different") & (P.chance <= MAX_CHANCE)}
    P["rule"] = np.select(list(rule.values()), list(rule), default="")
    return P, A, V, H


def group(P, A, V, H):
    """Strongest links first; two groups are joined only if no pair across them is contradictory."""
    def contradictory(a, b):
        return (max(A[a], A[b]) > 1.15 * min(A[a], A[b]) or compare(H[a], H[b]) == "different"
                or (np.abs(V[a] - V[b]) > TOL).sum() >= 3)
    g, members, refused = np.arange(len(A)), {k: [k] for k in range(len(A))}, 0
    L = P[P.rule.ne("")].assign(order=P.rule.map({"address": 0, "text": 1, "size": 2})).sort_values(["order", "chance", "i", "j"])
    for i, j in zip(L.i, L.j):
        a, b = g[i], g[j]
        if a == b:
            continue
        if any(contradictory(x, y) for x in members[a] for y in members[b]):
            refused += 1
            continue
        g[members[b]] = a
        members[a] += members.pop(b)
    return g, refused


def house_groups(D, S):
    """house_group_id of every listing, the pairs, and the number of joins refused."""
    P, A, V, H = pairs(D, S)
    g, refused = group(P, A, V, H)
    return pd.Series([f"H{n + 1:05d}" for n in pd.factorize(g)[0]], index=D.index), P, refused
