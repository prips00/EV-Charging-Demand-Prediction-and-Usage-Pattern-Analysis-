"""
EV Charging Dashboard (Streamlit)
Mirrors the notebook: data checks -> EDA -> outliers -> correlation -> feature engineering.
Run:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="EV Charging Dashboard", page_icon="⚡", layout="wide")

CSV_NAME = "EV_Charging_Feature_Engineered_data.csv"
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------- data
def decode_onehot(df, prefix, baseline):
    """Rebuild one categorical column from drop_first one-hot columns."""
    cols = [c for c in df.columns if c.startswith(prefix + "_")]
    if not cols:
        return pd.Series(baseline, index=df.index)
    labels = [c[len(prefix) + 1:] for c in cols]
    idx = df[cols].to_numpy().argmax(axis=1)
    out = np.array(labels, dtype=object)[idx]
    out[df[cols].sum(axis=1).to_numpy() == 0] = baseline
    return pd.Series(out, index=df.index)


@st.cache_data(show_spinner="Loading data...")
def load_data(source):
    df = pd.read_csv(source)
    df["Date"] = pd.to_datetime(df["Date"])
    df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
    df["DayName"] = df["DayOfWeek"].map(dict(enumerate(DAY_NAMES)))
    df["Location"] = decode_onehot(df, "Location", "other (baseline)")
    df["ChargerType"] = "Type " + decode_onehot(df, "ChargerType", "0")
    df["ChargerCompany"] = "Company " + decode_onehot(df, "ChargerCompany", "0")
    df["TimeOfDay"] = decode_onehot(df, "TimeOfDay", "Afternoon")
    df["DayType"] = np.where(df["IsWeekend"] == 1, "Weekend", "Weekday")
    return df


# Sidebar: data source
st.sidebar.title("⚡ EV Charging")
uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type="csv")
local = Path(__file__).parent / CSV_NAME
if uploaded is not None:
    df = load_data(uploaded)
elif local.exists():
    df = load_data(local)
else:
    st.error(f"Put **{CSV_NAME}** in the same folder as app.py, or upload it in the sidebar.")
    st.stop()

# Sidebar: filters
st.sidebar.header("Filters")
dmin, dmax = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
locations = st.sidebar.multiselect("Location", sorted(df["Location"].unique()))
ctypes = st.sidebar.multiselect("Charger type", sorted(df["ChargerType"].unique()))
companies = st.sidebar.multiselect("Charger company", sorted(df["ChargerCompany"].unique()))
daytype = st.sidebar.radio("Day type", ["All", "Weekday", "Weekend"], horizontal=True)
st.sidebar.caption("Leave a filter empty to include everything.")

f = df
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    f = f[(f["Date"].dt.date >= date_range[0]) & (f["Date"].dt.date <= date_range[1])]
if locations:
    f = f[f["Location"].isin(locations)]
if ctypes:
    f = f[f["ChargerType"].isin(ctypes)]
if companies:
    f = f[f["ChargerCompany"].isin(companies)]
if daytype != "All":
    f = f[f["DayType"] == daytype]

st.title("⚡ EV Charging Demand Dashboard")
if f.empty:
    st.warning("No data matches the current filters.")
    st.stop()

# KPIs
k = st.columns(6)
k[0].metric("Sessions", f"{len(f):,}")
k[1].metric("Total demand", f"{f['Demand'].sum():,.0f}")
k[2].metric("Avg demand", f"{f['Demand'].mean():.1f}")
k[3].metric("Avg duration (min)", f"{f['Duration'].mean():.0f}")
k[4].metric("Unique users", f"{f['UserID'].nunique():,}")
k[5].metric("Unique chargers", f"{f['ChargerID'].nunique():,}")

tabs = st.tabs(["📋 Overview", "📊 Distributions", "🕒 Time Patterns",
                "📍 Locations & Chargers", "🔗 Correlation", "🛠️ Features & Data"])

# ---------------------------------------------------------------- Overview
with tabs[0]:
    st.subheader("Dataset understanding")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.write(f"**Rows × columns:** {f.shape[0]:,} × {df.shape[1]}")
        st.write(f"**Date range:** {f['Date'].min().date()} → {f['Date'].max().date()}")
        st.write(f"**Duplicate rows:** {int(f.duplicated().sum())}")
        st.write(f"**Negative durations:** {int((f['Duration'] < 0).sum())}")
        miss = f.isnull().sum()
        miss = miss[miss > 0].rename("Missing values")
        st.write("**Missing values**")
        st.dataframe(miss if len(miss) else pd.DataFrame({"Missing values": ["None"]}))
        st.caption("Missing 'Previous…' values are each user's/charger's first session.")
    with c2:
        st.write("**Summary statistics**")
        st.dataframe(f[["Duration", "Demand", "UserSessionCount", "ChargerUsageCount"]].describe().T.round(2))

    daily = f.groupby("Date").agg(Sessions=("Demand", "size"), Demand=("Demand", "sum")).reset_index()
    st.plotly_chart(px.line(daily, x="Date", y="Demand", title="Total daily charging demand"),
                    width="stretch")

# ---------------------------------------------------------------- Distributions
with tabs[1]:
    st.subheader("Univariate analysis")
    c1, c2 = st.columns(2)
    bins = st.slider("Histogram bins", 10, 100, 30)
    c1.plotly_chart(px.histogram(f, x="Demand", nbins=bins, marginal="box",
                                 title="Distribution of charging demand"), width="stretch")
    c2.plotly_chart(px.histogram(f, x="Duration", nbins=bins, marginal="box",
                                 title="Distribution of charging duration"), width="stretch")

    st.subheader("Outlier detection (IQR method)")
    rows = []
    for col in ["Demand", "Duration"]:
        q1, q3 = f[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((f[col] < lo) | (f[col] > hi)).sum())
        rows.append({"Column": col, "Lower bound": round(lo, 2), "Upper bound": round(hi, 2),
                     "Outliers": n, "% of rows": round(100 * n / len(f), 2)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ---------------------------------------------------------------- Time patterns
with tabs[2]:
    st.subheader("Time-based analysis")
    c1, c2 = st.columns(2)
    hourly = f.groupby("Hour").agg(AvgDemand=("Demand", "mean"), Sessions=("Demand", "size")).reset_index()
    c1.plotly_chart(px.line(hourly, x="Hour", y="AvgDemand", markers=True,
                            title="Average demand by hour"), width="stretch")
    c2.plotly_chart(px.bar(hourly, x="Hour", y="Sessions", title="Sessions by hour"),
                    width="stretch")

    c3, c4 = st.columns(2)
    dow = (f.groupby("DayName")["Demand"].mean().reindex(DAY_NAMES).dropna().reset_index())
    c3.plotly_chart(px.bar(dow, x="DayName", y="Demand", color="DayName",
                           title="Average demand by day of week").update_layout(showlegend=False),
                    width="stretch")
    monthly = f.groupby("YearMonth")["Demand"].mean().reset_index()
    c4.plotly_chart(px.line(monthly, x="YearMonth", y="Demand", markers=True,
                            title="Monthly average demand"), width="stretch")

    c5, c6 = st.columns(2)
    hc = f.groupby(["Hour", "ChargerType"])["Demand"].mean().reset_index()
    c5.plotly_chart(px.line(hc, x="Hour", y="Demand", color="ChargerType",
                            title="Hourly demand by charger type"), width="stretch")
    tod = f.groupby("TimeOfDay")["Demand"].agg(["mean", "size"]).reset_index()
    c6.plotly_chart(px.bar(tod, x="TimeOfDay", y="mean", hover_data=["size"],
                           title="Average demand by time of day (engineered feature)",
                           labels={"mean": "Avg demand"}), width="stretch")

# ---------------------------------------------------------------- Locations & chargers
with tabs[3]:
    st.subheader("Location analysis")
    c1, c2 = st.columns(2)
    loc = f.groupby("Location").agg(Sessions=("Demand", "size"), AvgDemand=("Demand", "mean")).reset_index()
    c1.plotly_chart(px.bar(loc.sort_values("Sessions", ascending=False), x="Location", y="Sessions",
                           title="Sessions by location"), width="stretch")
    c2.plotly_chart(px.bar(loc.sort_values("AvgDemand"), x="AvgDemand", y="Location", orientation="h",
                           title="Average demand by location"), width="stretch")

    st.subheader("Charger analysis")
    c3, c4, c5 = st.columns(3)
    ct = f.groupby("ChargerType").agg(Sessions=("Demand", "size"), AvgDemand=("Demand", "mean")).reset_index()
    c3.plotly_chart(px.pie(ct, names="ChargerType", values="Sessions", title="Charger type share"),
                    width="stretch")
    c4.plotly_chart(px.bar(ct, x="ChargerType", y="AvgDemand", title="Avg demand by charger type"),
                    width="stretch")
    cc = f.groupby("ChargerCompany").size().reset_index(name="Sessions")
    c5.plotly_chart(px.bar(cc, x="ChargerCompany", y="Sessions", title="Sessions by company"),
                    width="stretch")

    st.subheader("Heatmaps")
    c6, c7 = st.columns(2)
    hl = f.pivot_table(index="Hour", columns="Location", values="Demand", aggfunc="mean")
    c6.plotly_chart(px.imshow(hl, aspect="auto", color_continuous_scale="YlGnBu",
                              title="Avg demand: hour × location"), width="stretch")
    hct = f.pivot_table(index="Hour", columns="ChargerType", values="Demand", aggfunc="mean")
    c7.plotly_chart(px.imshow(hct, aspect="auto", color_continuous_scale="YlGnBu", text_auto=".1f",
                              title="Avg demand: hour × charger type"), width="stretch")

# ---------------------------------------------------------------- Correlation
with tabs[4]:
    st.subheader("Correlation analysis")
    base = ["UserID", "ChargerID", "Duration", "Demand"]
    extra = ["Hour", "DayOfWeek", "IsWeekend", "UserSessionCount", "ChargerUsageCount",
             "PreviousUserDemand", "PreviousChargerDemand"]
    chosen = st.multiselect("Columns", base + extra, default=base)
    if len(chosen) >= 2:
        corr = f[chosen].corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="Plasma",
                                  zmin=-1, zmax=1, title="Correlation heatmap"),
                        width="stretch")
        st.caption("Tip: add the engineered features (previous demand, session counts) to see how they relate to Demand.")
    else:
        st.info("Pick at least two columns.")

# ---------------------------------------------------------------- Features & data
with tabs[5]:
    st.subheader("Feature engineering (from the notebook)")
    st.table(pd.DataFrame({
        "Feature": ["Hour / Day / Month / Year", "DayOfWeek, IsWeekend, DayType", "TimeOfDay",
                    "UserSessionCount", "ChargerUsageCount", "PreviousUserDemand",
                    "PreviousChargerDemand", "One-hot columns"],
        "How it is built": [
            "Extracted from StartDatetime",
            "Weekday number (Mon=0); weekend if ≥ 5",
            "Morning 5–12, Afternoon 12–17, Evening 17–21, Night otherwise",
            "Running count of sessions per user",
            "Running count of sessions per charger",
            "Demand of the user's previous session",
            "Demand of the charger's previous session",
            "Location, ChargerType, ChargerCompany, DayType, TimeOfDay (drop_first=True)"],
    }))
    st.subheader("Data preview")
    show = st.checkbox("Show decoded columns (Location, ChargerType, ...)", value=True)
    decoded = ["YearMonth", "DayName", "Location", "ChargerType", "ChargerCompany", "TimeOfDay", "DayType"]
    view = f if show else f.drop(columns=decoded)
    st.dataframe(view.head(500), width="stretch")
    st.download_button("⬇️ Download filtered data (CSV)", f.to_csv(index=False).encode(),
                       "ev_charging_filtered.csv", "text/csv")