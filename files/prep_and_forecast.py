"""
Step 1 of 2: clean the NOAA Storm Events tornado data and build the 2026 forecast.

Usage:   python prep_and_forecast.py [folder_containing_tornado.csv]
Outputs: data/tornado_clean.csv, data/yearly_summary.csv, data/forecast_2026.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SRC_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT_DIR = Path("data")
OUT_DIR.mkdir(exist_ok=True)

YEARS = (2015, 2025)
NON_STATES = {"PUERTO RICO", "VIRGIN ISLANDS"}  # not on the county/state map
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
          5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall",
          10: "Fall", 11: "Fall"}


def money(s):
    """'10.00K' -> 10000.0, '2.00M' -> 2e6, '1.60B' -> 1.6e9, '70000' -> 70000.0"""
    if pd.isna(s):
        return 0.0
    s = str(s).strip().upper()
    if s in ("", "0"):
        return 0.0
    m = re.fullmatch(r"([\d.]+)([KMB]?)", s)
    if not m:
        return np.nan
    return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[m.group(2)]


# ----------------------------------------------------------------- cleaning
raw = pd.read_csv(SRC_DIR / "tornado.csv", low_memory=False)
print(f"raw rows: {len(raw):,}  columns: {raw.shape[1]}")

df = raw[(raw.EVENT_TYPE == "Tornado") & raw.YEAR.between(*YEARS)].copy()
df = df.dropna(subset=["BEGIN_LAT", "BEGIN_LON"])
df = df[~df.STATE.isin(NON_STATES)]

clean = pd.DataFrame({
    "event_id": df.EVENT_ID,
    "date": pd.to_datetime(df.BEGIN_DATE_TIME, format="%d-%b-%y %H:%M:%S"),
    "year": df.YEAR,
    "month": df.MONTH_NAME,
    "state": df.STATE.str.title(),
    "county_fips": df.STATE_FIPS.astype(int).astype(str).str.zfill(2)
                   + df.CZ_FIPS.astype(int).astype(str).str.zfill(3),
    "ef": df.TOR_F_SCALE,
    "length_mi": df.TOR_LENGTH,
    "width_yd": df.TOR_WIDTH,
    "begin_lat": df.BEGIN_LAT, "begin_lon": df.BEGIN_LON,
    "end_lat": df.END_LAT, "end_lon": df.END_LON,
    "source": df.SOURCE,
    "property_damage": df.DAMAGE_PROPERTY.map(money),
    "crop_damage": df.DAMAGE_CROPS.map(money),
    "injuries": df.INJURIES_DIRECT + df.INJURIES_INDIRECT,
    "deaths": df.DEATHS_DIRECT + df.DEATHS_INDIRECT,
})
end = pd.to_datetime(df.END_DATE_TIME, format="%d-%b-%y %H:%M:%S")
clean["duration_min"] = (end - clean["date"]).dt.total_seconds() / 60
clean["casualties"] = clean.injuries + clean.deaths            # proposal: 4 cols -> 1
clean["total_damage"] = clean.property_damage + clean.crop_damage
clean["month_num"] = clean.date.dt.month
clean["season"] = clean.month_num.map(SEASON)
clean["path_area_sq_mi"] = clean.length_mi * clean.width_yd / 1760  # yd -> mi
clean["ef_num"] = clean.ef.str.extract(r"EF(\d)").astype(float)     # EFU -> NaN
clean["ef3_plus"] = clean.ef_num >= 3
clean["has_casualty"] = clean.casualties > 0

assert clean.total_damage.notna().all()
assert clean.month.isin(MONTHS).all()
clean.to_csv(OUT_DIR / "tornado_clean.csv", index=False)
print(f"clean rows: {len(clean):,}  features: {clean.shape[1]}")

# --------------------------------------------------------- headline numbers
g = clean.groupby("ef").agg(n=("event_id", "size"), damage=("total_damage", "sum"),
                            cas=("casualties", "sum"))
share = (g / g.sum() * 100).round(1)
print("\nShare (%) of tornadoes / damage / casualties by EF rating:\n", share)
hi = clean.ef3_plus
print(f"\nEF3+ = {hi.mean():.1%} of tornadoes, "
      f"{clean.total_damage[hi].sum() / clean.total_damage.sum():.1%} of damage, "
      f"{clean.casualties[hi].sum() / clean.casualties.sum():.1%} of casualties")

# ------------------------------------------------------------ yearly table
yearly = clean.groupby("year").agg(
    tornadoes=("event_id", "size"),
    total_damage=("total_damage", "sum"),
    casualties=("casualties", "sum"),
    ef3_plus=("ef3_plus", "sum"),
).reset_index()
yearly.to_csv(OUT_DIR / "yearly_summary.csv", index=False)
print("\n", yearly.to_string(index=False))

# --------------------------------------------------------------- 2026 model
# Counts: OLS linear trend on the 11 annual totals, with a 95% prediction interval.
# Damage: Monte-Carlo.  N ~ Normal(trend forecast, prediction sd); each tornado's
#         damage is resampled from the 2015-2025 empirical distribution.
x, y = yearly.year.values, yearly.tornadoes.values
fit = stats.linregress(x, y)
n = len(x)
resid_sd = np.sqrt(np.sum((y - (fit.intercept + fit.slope * x)) ** 2) / (n - 2))
x0 = 2026
yhat = fit.intercept + fit.slope * x0
se_pred = resid_sd * np.sqrt(1 + 1 / n + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
t95, t80 = stats.t.ppf(0.975, n - 2), stats.t.ppf(0.90, n - 2)

rng = np.random.default_rng(42)
sims = 20000
N = np.clip(rng.normal(yhat, se_pred, sims), 0, None).round().astype(int)
pool = clean.total_damage.values
tot = np.array([rng.choice(pool, k).sum() for k in N])
ef3_share = clean.ef3_plus.mean()

forecast = {
    "trend_slope_per_year": round(fit.slope, 1),
    "trend_p_value": round(fit.pvalue, 3),
    "tornadoes_2026": {"point": round(yhat), "lo95": round(yhat - t95 * se_pred),
                       "hi95": round(yhat + t95 * se_pred),
                       "lo80": round(yhat - t80 * se_pred), "hi80": round(yhat + t80 * se_pred)},
    "ef3_plus_2026_expected": round(yhat * ef3_share),
    "damage_2026_usd": {"median": float(np.median(tot)),
                        "p10": float(np.percentile(tot, 10)),
                        "p90": float(np.percentile(tot, 90)),
                        "p2_5": float(np.percentile(tot, 2.5)),
                        "p97_5": float(np.percentile(tot, 97.5))},
    "observed_damage_range_usd": [float(yearly.total_damage.min()), float(yearly.total_damage.max())],
}
json.dump(forecast, open(OUT_DIR / "forecast_2026.json", "w"), indent=2)
print("\n2026 forecast:\n", json.dumps(forecast, indent=2))
