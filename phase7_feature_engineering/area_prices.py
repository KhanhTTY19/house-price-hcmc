"""Area-level Price Features: empirical Bayes target encoding of ln(price per m²) for district, ward and street.

Random-intercept model per level, one value per house group and area:   y = mu + u_area + e
    weight   = n * var_between / (n * var_between + var_within)          n = number of house groups in the area
    encoding = mu + weight * (mean of the area - mu)                     the same as smoothing with m = var_within / var_between
mu (the estimated global intercept, not the plain average) and the two variances are estimated by REML (statsmodels MixedLM) on the given training part only.
Method: Pargent et al. (2022), https://doi.org/10.1007/s00180-022-01207-6
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.regression.mixed_linear_model import MixedLM

from folds import group_folds

AREAS = {"district_log_price_m2": "district_old_ref", "ward_log_price_m2": "ward_new_code", "street_log_price_m2": "street_key"}
COUNT = "street_house_group_count"


def fit_level(y, area, house_group):
    """-> mu, encoding per area, house groups per area, and the estimates for the report"""
    groups = y.groupby([area, house_group]).mean()                 # listings without this area name are left out
    codes = groups.index.get_level_values(0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = MixedLM(groups.to_numpy(), np.ones(len(groups)), groups=codes).fit(reml=True)
    mu, between, within = float(r.fe_params[0]), float(r.cov_re[0, 0]), float(r.scale)
    if not r.converged or not np.isfinite([mu, between, within]).all() or between < 0 or within < 0:
        raise RuntimeError(f"MixedLM failed for {area.name}: converged={r.converged}, mu={mu}, between={between}, within={within}")
    by_area = groups.groupby(level=0)
    n, mean = by_area.size(), by_area.mean()
    total = n * between + within
    weight = (n * between / total).where(total > 0, 0.0)
    return mu, mu + weight * (mean - mu), n, {
        "level": area.name, "house_groups": len(groups), "areas": len(n), "areas_with_one_house_group": int((n == 1).sum()), "mu": mu,
        "variance_between": between, "variance_within": within, "smoothing_m": within / between if between > 0 else np.inf,
        "weight_one_house_group": between / (between + within) if between + within > 0 else 0.0, "converged": r.converged, "warnings": "; ".join(sorted({str(w.message) for w in caught}))}


def fit(train):
    y = np.log(train["price_vnd"] / train["land_area_m2"])
    return {name: fit_level(y, train[area], train["house_group_id"]) for name, area in AREAS.items()}


def transform(learned, areas):
    """Needs only the area names.  Known name without a reference house: mu (count 0).  Missing name: missing."""
    out = pd.DataFrame(index=areas.index)
    for name, area in AREAS.items():
        mu, encoding, n, _ = learned[name]
        out[name] = areas[area].map(encoding).astype(float).fillna(mu).where(areas[area].notna())
        if area == "street_key":
            out[COUNT] = areas[area].map(n).astype(float).fillna(0).where(areas[area].notna())
    return out


def estimates(learned):
    return pd.DataFrame([level[3] for level in learned.values()])


def features(train, held_out):
    """-> features of the training part (out-of-fold), features of the held-out part (learned from the whole training part), estimates"""
    names = list(AREAS.values())                                   # prices never reach transform()
    parts, log = [], []
    for k, (a, b) in enumerate(group_folds(train), 1):
        learned = fit(train.iloc[a])
        parts.append(transform(learned, train.iloc[b][names]))
        log.append(estimates(learned).assign(inner_fold=str(k)))
    learned = fit(train)
    log.append(estimates(learned).assign(inner_fold="whole training part"))
    return pd.concat(parts).loc[train.index], transform(learned, held_out[names]), pd.concat(log)
