"""
Step 2 of 2: build the Altair visualizations (needs Altair >= 5, geopandas, vl-convert-python).

    pip install altair geopandas pyogrio vl-convert-python
    python prep_and_forecast.py            # creates ./data/*
    python make_visualizations.py [path/to/tl_2026_us_county.zip]

Story: WHERE (V1) -> WHEN (V2) -> HOW OFTEN vs HOW BAD (V3) -> WHICH ONES COST (V4, V5)
       -> WHAT NEXT (V6).
V1, V2, V3 are static; V4, V5, V6 are interactive.
Outputs: ./figures/*.html (all) and ./figures/*.png (static ones).
"""
import json
import sys
from pathlib import Path

import altair as alt
import geopandas as gpd
import pandas as pd

alt.data_transformers.disable_max_rows()

DATA = Path("data")
OUT = Path("figures")
OUT.mkdir(exist_ok=True)
COUNTY_ZIP = sys.argv[1] if len(sys.argv) > 1 else "tl_2026_us_county.zip"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
EF_ORDER = ["EFU", "EF0", "EF1", "EF2", "EF3", "EF4", "EF5"]
# One consistent colour story: grey = unrated, light->dark orange/brown = weak->violent.
EF_COLORS = ["#9e9e9e", "#fee391", "#fec44f", "#fe9929", "#d95f0e", "#993404", "#4a1a02"]
EF_SCALE = alt.Scale(domain=EF_ORDER, range=EF_COLORS)
SEQ = "orangered"  # sequential scheme for all heatmap-style encodings
W = 760

df = pd.read_csv(DATA / "tornado_clean.csv", parse_dates=["date"])
yearly = pd.read_csv(DATA / "yearly_summary.csv")
fc = json.load(open(DATA / "forecast_2026.json"))


def finish(chart):
    """Same fonts/titles/axes on every figure."""
    return (chart
            .configure_title(fontSize=16, anchor="start", font="Helvetica", color="#222")
            .configure_axis(labelFontSize=11, titleFontSize=12, grid=False)
            .configure_legend(titleFontSize=12, labelFontSize=11)
            .configure_view(stroke=None))


def save(chart, name, png=False):
    chart.save(OUT / f"{name}.html")
    if png:
        chart.save(OUT / f"{name}.png", scale_factor=2)  # needs vl-convert-python
    print("saved", name)


# ------------------------------------------------ geography (county shapefile)
cache_c, cache_s = DATA / "counties.geojson", DATA / "states.geojson"
if not cache_c.exists():
    cty = gpd.read_file(COUNTY_ZIP)
    cty = cty[cty.STATEFP.astype(int) <= 56].to_crs(4326)       # 50 states + DC
    area = cty.ALAND / 2.59e6                                    # m2 -> sq mi
    cty = cty.assign(area_sq_mi=area)[["GEOID", "NAME", "area_sq_mi", "STATEFP", "geometry"]]
    cty["geometry"] = cty.geometry.simplify(0.02, preserve_topology=True)
    states = cty.dissolve(by="STATEFP", as_index=False)[["STATEFP", "geometry"]]
    cty.drop(columns="STATEFP").to_file(cache_c, driver="GeoJSON")
    states.to_file(cache_s, driver="GeoJSON")
counties, states = gpd.read_file(cache_c), gpd.read_file(cache_s)

# =============================================================================
# V1  STATIC MAP - where do tornadoes strike?  County-level density 2015-2025
# =============================================================================
cnt = df.groupby("county_fips").size().rename("tornadoes").reset_index()
cmap_df = counties.merge(cnt, left_on="GEOID", right_on="county_fips", how="left")
cmap_df["tornadoes"] = cmap_df.tornadoes.fillna(0)
cmap_df["per_1000_sq_mi"] = (cmap_df.tornadoes / cmap_df.area_sq_mi * 1000).round(1)
cmap_df = cmap_df[["GEOID", "NAME", "tornadoes", "per_1000_sq_mi", "geometry"]]

v1 = (alt.layer(
        alt.Chart(cmap_df).mark_geoshape(stroke="white", strokeWidth=0.15).encode(
            color=alt.Color("per_1000_sq_mi:Q", title="Tornadoes per 1,000 sq mi",
                            scale=alt.Scale(scheme=SEQ, type="sqrt"),
                            legend=alt.Legend(orient="bottom", gradientLength=300)),
            tooltip=[alt.Tooltip("NAME:N", title="County"),
                     alt.Tooltip("tornadoes:Q", title="Tornadoes 2015-25"),
                     alt.Tooltip("per_1000_sq_mi:Q", title="Per 1,000 sq mi")]),
        alt.Chart(states).mark_geoshape(fill=None, stroke="#555", strokeWidth=0.6))
      .project("albersUsa")
      .properties(width=W, height=470,
                  title="Where tornadoes strike: Plains and Southeast counties dominate (2015-2025)"))
save(finish(v1), "v1_county_density_map", png=True)

# =============================================================================
# V2  STATIC HEATMAP - when?  Year x month
# =============================================================================
hm = df.groupby(["year", "month"]).size().rename("n").reset_index()
base = alt.Chart(hm).encode(
    x=alt.X("month:N", sort=MONTHS, title="Month", axis=alt.Axis(labelAngle=-40)),
    y=alt.Y("year:O", title="Year"))
heat = base.mark_rect().encode(
    color=alt.Color("n:Q", title="Tornadoes", scale=alt.Scale(scheme=SEQ)),
    tooltip=[alt.Tooltip("year:O"), alt.Tooltip("month:N"), alt.Tooltip("n:Q", title="Tornadoes")])
txt = base.mark_text(fontSize=10).encode(
    text="n:Q",
    color=alt.condition(alt.datum.n > 280, alt.value("white"), alt.value("#222")))
v2 = (heat + txt).properties(
    width=W, height=330,
    title="When: tornado season peaks April-June, with a few extreme months (e.g. May 2024, May 2019)")
save(finish(v2), "v2_year_month_heatmap", png=True)

# =============================================================================
# V3  STATIC BAR - frequency is not risk: share of tornadoes vs damage vs casualties
# =============================================================================
g = df.groupby("ef").agg(Tornadoes=("event_id", "size"), Damage=("total_damage", "sum"),
                         Casualties=("casualties", "sum"))
g = (g / g.sum()).reset_index().melt("ef", var_name="Measure", value_name="share")
v3 = (alt.Chart(g).mark_bar().encode(
        x=alt.X("ef:N", sort=EF_ORDER, title="EF rating (EFU = unrated)", axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Measure:N", sort=["Tornadoes", "Damage", "Casualties"]),
        y=alt.Y("share:Q", title="Share of 2015-2025 total", axis=alt.Axis(format="%")),
        color=alt.Color("Measure:N", sort=["Tornadoes", "Damage", "Casualties"],
                        scale=alt.Scale(range=["#9e9e9e", "#d95f0e", "#4a1a02"])),
        tooltip=["ef:N", "Measure:N", alt.Tooltip("share:Q", format=".1%")])
      .properties(width=W, height=330,
                  title="Frequency is not risk: EF3+ is ~2% of tornadoes but ~61% of damage, ~67% of casualties"))
save(finish(v3), "v3_ef_share_bars", png=True)

# =============================================================================
# V4  INTERACTIVE MAP - damage footprint, linked to a year brush + legend filter
#     interactions: (1) drag a year range on the bar chart, (2) click EF legend, (3) tooltips
# =============================================================================
pts = df[["event_id", "begin_lon", "begin_lat", "year", "month", "state", "ef",
          "total_damage", "casualties"]].copy()
pts["damage_m"] = (pts.total_damage / 1e6).round(2)

brush = alt.selection_interval(encodings=["x"], name="year_brush")
ef_sel = alt.selection_point(fields=["ef"], bind="legend")

dots = (alt.Chart(pts).mark_circle(stroke="black", strokeWidth=0.2).encode(
            longitude="begin_lon:Q", latitude="begin_lat:Q",
            size=alt.Size("damage_m:Q", title="Damage ($M)",
                          scale=alt.Scale(type="sqrt", range=[6, 1200], domain=[0, 1600])),
            color=alt.Color("ef:N", title="EF rating (click to filter)", scale=EF_SCALE,
                            sort=EF_ORDER),
            opacity=alt.condition(ef_sel, alt.value(0.7), alt.value(0.03)),
            tooltip=[alt.Tooltip("state:N"), alt.Tooltip("year:O"), alt.Tooltip("month:N"),
                     alt.Tooltip("ef:N", title="EF"),
                     alt.Tooltip("damage_m:Q", title="Damage ($M)"),
                     alt.Tooltip("casualties:Q")])
        .add_params(ef_sel).transform_filter(brush))

map4 = (alt.layer(
            alt.Chart(states).mark_geoshape(fill="#f4f4f4", stroke="#888", strokeWidth=0.5),
            dots)
        .project("albersUsa")
        .properties(width=W, height=450,
                    title="Damage footprint: a handful of large circles carry most of the cost"))

bar_df = yearly.copy()
bars = (alt.Chart(bar_df).mark_bar(size=34, color="#d95f0e").encode(
            x=alt.X("year:Q", title="Drag across years to filter the map",
                    scale=alt.Scale(domain=[2014.4, 2025.6]), axis=alt.Axis(format="d", tickCount=11)),
            y=alt.Y("tornadoes:Q", title="Tornadoes"),
            tooltip=["year:O", "tornadoes:Q"])
        .add_params(brush)
        .properties(width=W, height=110))
v4 = alt.vconcat(map4, bars, spacing=8)
save(finish(v4), "v4_interactive_damage_map")

# =============================================================================
# V5  INTERACTIVE SCATTER - casualties vs damage (zoom/pan, legend filter, tooltip)
# =============================================================================
sc = df[df.total_damage > 0][["state", "year", "month", "ef", "total_damage", "casualties",
                              "length_mi", "width_yd"]].copy()
sc_sel = alt.selection_point(fields=["ef"], bind="legend")
v5 = (alt.Chart(sc).mark_circle().encode(
        x=alt.X("total_damage:Q", title="Damage ($, symlog scale)",
                scale=alt.Scale(type="symlog", constant=1000),
                axis=alt.Axis(format="~s", values=[1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9])),
        y=alt.Y("casualties:Q", title="Casualties (injuries + deaths, symlog scale)",
                scale=alt.Scale(type="symlog", constant=1),
                axis=alt.Axis(values=[0, 1, 3, 10, 30, 100, 300])),
        color=alt.Color("ef:N", title="EF rating (click to filter)", scale=EF_SCALE, sort=EF_ORDER),
        size=alt.Size("width_yd:Q", title="Path width (yd)", scale=alt.Scale(range=[15, 400])),
        opacity=alt.condition(sc_sel, alt.value(0.6), alt.value(0.04)),
        tooltip=["state:N", "year:O", "month:N", "ef:N",
                 alt.Tooltip("total_damage:Q", format="$,.0f", title="Damage"),
                 "casualties:Q", alt.Tooltip("length_mi:Q", title="Length (mi)")])
      .add_params(sc_sel)
      .interactive()
      .properties(width=W, height=430,
                  title="Damage and casualties are only moderately linked (Spearman 0.34, n = 7,803 with damage > 0)"))
save(finish(v5), "v5_damage_vs_casualties_scatter")

# =============================================================================
# V6  INTERACTIVE FORECAST - 2026 outlook with uncertainty (tooltips + interval toggle)
# =============================================================================
t = fc["tornadoes_2026"]
cnt_obs = yearly.assign(kind="Observed")[["year", "tornadoes", "kind"]]
# trend line from the same OLS fit used in prep_and_forecast.py
import numpy as np
slope, icpt = np.polyfit(yearly.year, yearly.tornadoes, 1)
trend = pd.DataFrame({"year": range(2015, 2027)})
trend["fit"] = icpt + slope * trend.year
fc_pt = pd.DataFrame({"year": [2026], "tornadoes": [t["point"]], "lo80": [t["lo80"]],
                      "hi80": [t["hi80"]], "lo95": [t["lo95"]], "hi95": [t["hi95"]]})

interval = alt.binding_select(options=["95%", "80%"], name="Prediction interval: ")
iv = alt.param(value="95%", bind=interval)
fc_pt["lo"] = fc_pt.lo95
fc_pt["hi"] = fc_pt.hi95
fc_long = pd.concat([fc_pt.assign(level="95%", lo=fc_pt.lo95, hi=fc_pt.hi95),
                     fc_pt.assign(level="80%", lo=fc_pt.lo80, hi=fc_pt.hi80)])

x_enc = alt.X("year:Q", title="Year", axis=alt.Axis(format="d", tickCount=12),
              scale=alt.Scale(domain=[2014.5, 2026.5]))
left_obs = alt.Chart(cnt_obs).mark_bar(size=22, color="#d95f0e").encode(
    x=x_enc, y=alt.Y("tornadoes:Q", title="Tornadoes per year"),
    tooltip=["year:O", "tornadoes:Q"])
left_line = alt.Chart(trend).mark_line(color="#333", strokeDash=[5, 4]).encode(x="year:Q", y="fit:Q")
left_fc = alt.Chart(fc_pt).mark_bar(size=22, color="#993404", opacity=0.55).encode(
    x="year:Q", y="tornadoes:Q", tooltip=[alt.Tooltip("tornadoes:Q", title="2026 forecast")])
left_err = (alt.Chart(fc_long).mark_rule(color="#222", strokeWidth=3)
            .encode(x="year:Q", y="lo:Q", y2="hi:Q",
                    tooltip=[alt.Tooltip("level:N", title="Interval"),
                             alt.Tooltip("lo:Q", format=",.0f"), alt.Tooltip("hi:Q", format=",.0f")])
            .transform_filter(alt.datum.level == iv))
left = (left_obs + left_line + left_fc + left_err).properties(
    width=W // 2 - 20, height=360,
    title=f"Count: trend +{fc['trend_slope_per_year']:.0f}/yr (p={fc['trend_p_value']:.2f}, not significant)")

d = fc["damage_2026_usd"]
dmg_obs = yearly.assign(damage_b=yearly.total_damage / 1e9)
dmg_fc = pd.DataFrame({"year": [2026], "median": [d["median"] / 1e9],
                       "p10": [d["p10"] / 1e9], "p90": [d["p90"] / 1e9],
                       "p2_5": [d["p2_5"] / 1e9], "p97_5": [d["p97_5"] / 1e9]})
dmg_long = pd.concat([dmg_fc.assign(level="95%", lo=dmg_fc.p2_5, hi=dmg_fc.p97_5),
                      dmg_fc.assign(level="80%", lo=dmg_fc.p10, hi=dmg_fc.p90)])
r_obs = alt.Chart(dmg_obs).mark_bar(size=22, color="#d95f0e").encode(
    x=x_enc, y=alt.Y("damage_b:Q", title="Total damage ($ billions)"),
    tooltip=["year:O", alt.Tooltip("damage_b:Q", format=".2f", title="Damage ($B)")])
r_fc = alt.Chart(dmg_fc).mark_bar(size=22, color="#993404", opacity=0.55).encode(
    x="year:Q", y="median:Q", tooltip=[alt.Tooltip("median:Q", format=".2f", title="2026 median ($B)")])
r_err = (alt.Chart(dmg_long).mark_rule(color="#222", strokeWidth=3)
         .encode(x="year:Q", y="lo:Q", y2="hi:Q",
                 tooltip=[alt.Tooltip("level:N", title="Interval"),
                          alt.Tooltip("lo:Q", format=".2f"), alt.Tooltip("hi:Q", format=".2f")])
         .transform_filter(alt.datum.level == iv))
right = (r_obs + r_fc + r_err).properties(
    width=W // 2 - 20, height=360,
    title=f"Damage: 2026 median ~${d['median'] / 1e9:.1f}B, but the range is huge")

v6 = (alt.hconcat(left, right, spacing=30)
      .add_params(iv)
      .properties(title=alt.TitleParams(
          "2026 outlook: expect ~"
          f"{t['point']:,} tornadoes (~{fc['ef3_plus_2026_expected']} EF3+); cost depends on a few events",
          anchor="start")))
save(finish(v6), "v6_2026_outlook")

print("\nDone. Open the .html files in ./figures/ in a browser.")
