"""
00_data_exploration.py
======================
Run this first. Reads the 3 raw CSVs, prints a full profile of each,
and surfaces every issue before any cleaning happens.

Usage:
    cd "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
    python 00_data_exploration.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
RAW = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction/raw"

ACT_CSV  = os.path.join(RAW, "MISO_Actual_Energy_Price.csv")
DA_CSV   = os.path.join(RAW, "MISO_Day_Ahead_Energy_Price.csv")
LOAD_CSV = os.path.join(RAW, "MISO_Forecasted_Cleared_Actual_Load.csv")

SEP = "=" * 70


# ── Helper ─────────────────────────────────────────────────────────────────────
def section(title):
    print(f"\n{SEP}\n  {title}\n{SEP}")


def profile_df(df, name, ts_col, price_col=None, hub_col=None):
    """Print a full profile of a raw dataframe."""
    section(f"PROFILE: {name}")

    print(f"Shape            : {df.shape}")
    print(f"Columns          : {df.columns.tolist()}")
    print(f"Dtypes:\n{df.dtypes}")
    print(f"\nFirst 3 rows:\n{df.head(3)}")
    print(f"\nLast 3 rows:\n{df.tail(3)}")

    # Timestamp
    print(f"\n── Timestamp ({ts_col}) ──")
    print(f"  dtype before parse : {df[ts_col].dtype}")
    ts = pd.to_datetime(df[ts_col], errors="coerce")
    n_bad_ts = ts.isna().sum()
    print(f"  Unparseable rows   : {n_bad_ts}")
    if n_bad_ts > 0:
        print(f"  Sample bad values  : {df.loc[ts.isna(), ts_col].head(5).tolist()}")
    print(f"  Min                : {ts.min()}")
    print(f"  Max                : {ts.max()}")
    total_hours = int((ts.max() - ts.min()).total_seconds() / 3600) + 1
    print(f"  Expected hourly rows (approx): {total_hours:,}")
    print(f"  Actual rows                  : {len(df):,}")

    # Hub
    if hub_col and hub_col in df.columns:
        print(f"\n── Hubs ({hub_col}) ──")
        vc = df[hub_col].value_counts()
        print(vc.to_string())
        # Check: does every hub have every hour?
        n_hubs = df[hub_col].nunique()
        print(f"  Unique hubs : {n_hubs}")
        print(f"  Rows / hub  : {len(df) / n_hubs:.1f} (should be equal if balanced)")

    # Price
    if price_col and price_col in df.columns:
        prices = pd.to_numeric(df[price_col], errors="coerce")
        print(f"\n── Price ({price_col}) ──")
        print(prices.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).round(3))
        neg = (prices < 0).sum()
        extreme = (prices > 500).sum()
        print(f"  Negative values  : {neg} ({neg/len(prices)*100:.2f}%)")
        print(f"  Values > $500    : {extreme} ({extreme/len(prices)*100:.2f}%)")
        print(f"  Values > $2000   : {(prices > 2000).sum()}")
        print(f"  NaN              : {prices.isna().sum()}")

    # General missing
    print(f"\n── Missing values ──")
    mv = df.isna().sum()
    mv_pct = (df.isna().mean() * 100).round(2)
    miss = pd.DataFrame({"count": mv, "%": mv_pct})
    print(miss[miss["count"] > 0].to_string() if miss["count"].sum() > 0 else "  None.")

    # Duplicates
    dup = df.duplicated().sum()
    print(f"\n── Duplicates ──")
    print(f"  Full-row duplicates : {dup}")

    return ts


def check_timestamp_gaps(ts_series, freq="h", name=""):
    """Find gaps in a timestamp series."""
    section(f"TIMESTAMP GAPS: {name}")
    ts_sorted = ts_series.dropna().sort_values().drop_duplicates()
    expected = pd.date_range(ts_sorted.min(), ts_sorted.max(), freq=freq)
    missing_ts = expected.difference(ts_sorted)
    print(f"  Expected timestamps : {len(expected):,}")
    print(f"  Actual timestamps   : {len(ts_sorted):,}")
    print(f"  Missing timestamps  : {len(missing_ts):,}")
    if len(missing_ts) > 0 and len(missing_ts) <= 20:
        print(f"  Missing list        : {missing_ts.tolist()}")
    elif len(missing_ts) > 20:
        print(f"  First 10 missing    : {missing_ts[:10].tolist()}")
        print(f"  Last 10 missing     : {missing_ts[-10:].tolist()}")


def check_hub_timestamp_coverage(df, ts_col, hub_col, name=""):
    """Check if all hubs have all timestamps."""
    section(f"HUB×TIMESTAMP COVERAGE: {name}")
    ts = pd.to_datetime(df[ts_col], errors="coerce")
    df2 = df.copy()
    df2["_ts"] = ts
    df2 = df2.dropna(subset=["_ts"])

    pivot_check = df2.groupby(["_ts", hub_col]).size().unstack(fill_value=0)
    # Rows where any hub is missing
    missing_rows = (pivot_check == 0).any(axis=1).sum()
    print(f"  Timestamps where ≥1 hub is missing : {missing_rows:,}")
    # Hubs with fewest entries
    hub_counts = df2[hub_col].value_counts()
    print(f"  Hub entry counts:\n{hub_counts.to_string()}")
    # Duplicate (ts, hub) pairs
    dups = df2.groupby(["_ts", hub_col]).size()
    dup_pairs = (dups > 1).sum()
    print(f"  Duplicate (timestamp, hub) pairs   : {dup_pairs:,}")
    if dup_pairs > 0:
        print(f"  Sample:\n{dups[dups > 1].head(10)}")


def hub_overlap(act_hubs, da_hubs):
    section("HUB OVERLAP: Actual vs Day-Ahead")
    print(f"  Actual hubs      : {sorted(act_hubs)}")
    print(f"  Day-Ahead hubs   : {sorted(da_hubs)}")
    print(f"  In BOTH          : {sorted(act_hubs & da_hubs)}")
    print(f"  Only in Actual   : {sorted(act_hubs - da_hubs)}  ← will have NaN DA cols after pivot")
    print(f"  Only in DA       : {sorted(da_hubs - act_hubs)}  ← will have NaN act cols after pivot")
    print()
    print("  ⚠️  These hub mismatches create STRUCTURAL (not random) missingness.")
    print("  ⚠️  Interpolating across them is wrong — those cols are always empty.")


def illinois_deep_dive(df_act, df_da, df_load, act_ts_col, da_ts_col, load_ts_col,
                       act_price_col, da_price_col, act_hub_col, da_hub_col):
    """Illinois-specific analysis."""
    section("ILLINOIS HUB DEEP DIVE")

    act_ts  = pd.to_datetime(df_act[act_ts_col], errors="coerce")
    da_ts   = pd.to_datetime(df_da[da_ts_col],  errors="coerce")
    load_ts = pd.to_datetime(df_load[load_ts_col], errors="coerce")

    il_act = df_act[df_act[act_hub_col].str.upper().str.contains("ILLINOIS", na=False)].copy()
    il_da  = df_da[df_da[da_hub_col].str.upper().str.contains("ILLINOIS", na=False)].copy()

    il_act["_ts"] = pd.to_datetime(il_act[act_ts_col], errors="coerce")
    il_da["_ts"]  = pd.to_datetime(il_da[da_ts_col],  errors="coerce")
    df_load["_ts"] = load_ts

    il_act_p = pd.to_numeric(il_act[act_price_col], errors="coerce")
    il_da_p  = pd.to_numeric(il_da[da_price_col],  errors="coerce")

    print(f"\n  Illinois Actual rows : {len(il_act):,}")
    print(f"  Illinois DA rows     : {len(il_da):,}")

    print(f"\n  Illinois Actual LMP stats:")
    print(il_act_p.describe(percentiles=[.01,.05,.25,.5,.75,.90,.95,.99]).round(3))

    print(f"\n  Illinois DA LMP stats:")
    print(il_da_p.describe(percentiles=[.01,.05,.25,.5,.75,.90,.95,.99]).round(3))

    # Correct spike threshold (Illinois only, should be on train only - flagged here)
    thresh_90 = il_act_p.quantile(0.90)
    print(f"\n  Illinois-only 90th pct (spike threshold) : ${thresh_90:.2f}")
    print(f"  Spike hours                              : {(il_act_p >= thresh_90).sum():,}")

    # Merge Illinois act + da on timestamp
    merged_il = il_act[["_ts", act_price_col]].rename(columns={act_price_col: "lmp_act"})
    merged_il = merged_il.merge(
        il_da[["_ts", da_price_col]].rename(columns={da_price_col: "lmp_da"}),
        on="_ts", how="inner"
    )
    if len(merged_il) > 0:
        corr = merged_il[["lmp_act", "lmp_da"]].corr().iloc[0, 1]
        print(f"\n  Illinois Actual vs DA correlation        : {corr:.4f}")

    # Load overlap with Illinois actual
    common_start = max(il_act["_ts"].min(), df_load["_ts"].min())
    common_end   = min(il_act["_ts"].max(), df_load["_ts"].max())
    print(f"\n  Common time window (act ∩ load):")
    print(f"    Start : {common_start}")
    print(f"    End   : {common_end}")
    days = (common_end - common_start).days
    print(f"    Span  : {days} days (~{days/365:.1f} years)")


def plot_illinois(df_act, act_ts_col, act_price_col, act_hub_col):
    """Quick plots for Illinois Hub actual LMP."""
    il = df_act[df_act[act_hub_col].str.upper().str.contains("ILLINOIS", na=False)].copy()
    il["_ts"] = pd.to_datetime(il[act_ts_col], errors="coerce")
    il["lmp"] = pd.to_numeric(il[act_price_col], errors="coerce")
    il = il.dropna(subset=["_ts", "lmp"]).sort_values("_ts").set_index("_ts")

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.suptitle("Illinois Hub — Actual LMP (Full History)", fontsize=14, fontweight="bold")

    # Full series
    axes[0].plot(il.index, il["lmp"], lw=0.4, color="steelblue")
    axes[0].set_title("Full Time Series")
    axes[0].set_ylabel("$/MWh")
    axes[0].axhline(il["lmp"].quantile(0.90), color="red", lw=0.8, ls="--", label="90th pct")
    axes[0].legend(fontsize=8)

    # Distribution (clipped for readability)
    clip = il["lmp"].clip(-200, 500)
    axes[1].hist(clip, bins=100, color="steelblue", edgecolor="none")
    axes[1].set_title("Distribution (clipped −200 to $500)")
    axes[1].set_xlabel("$/MWh")
    axes[1].set_ylabel("Count")

    # Hourly median pattern
    il["hour"] = il.index.hour
    hourly = il.groupby("hour")["lmp"].median()
    axes[2].bar(hourly.index, hourly.values, color="steelblue")
    axes[2].set_title("Median LMP by Hour-of-Day (Illinois Hub)")
    axes[2].set_xlabel("Hour")
    axes[2].set_ylabel("Median $/MWh")

    plt.tight_layout()
    plt.savefig("illinois_lmp_exploration.png", dpi=150)
    plt.show()
    print("\n  Plot saved → illinois_lmp_exploration.png")


# ── MAIN ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── 1. Load raw CSVs ──────────────────────────────────────────────────────
    section("LOADING RAW CSVs")
    print("Reading Actual LMP...")
    act  = pd.read_csv(ACT_CSV,  low_memory=False)
    print(f"  Loaded: {act.shape}")

    print("Reading Day-Ahead LMP...")
    da   = pd.read_csv(DA_CSV,   low_memory=False)
    print(f"  Loaded: {da.shape}")

    print("Reading Load...")
    load = pd.read_csv(LOAD_CSV, low_memory=False)
    print(f"  Loaded: {load.shape}")

    # ── 2. Detect column names ────────────────────────────────────────────────
    # Print all column names so we know exact casing
    section("RAW COLUMN NAMES")
    print(f"  Actual  : {act.columns.tolist()}")
    print(f"  DA      : {da.columns.tolist()}")
    print(f"  Load    : {load.columns.tolist()}")

    # Best-guess column names based on original notebook
    # If your CSVs differ, update these 6 variables:
    ACT_TS    = "Date"    # or "Timestamp"
    ACT_PRICE = "LMP"
    ACT_HUB   = "HUB"

    DA_TS     = "Date"    # or "Timestamp"
    DA_PRICE  = "lmp"
    DA_HUB    = "node"    # or "hub"

    LOAD_TS   = "DATE"    # or "Timestamp"

    # Auto-detect if columns differ
    for col_guess, options, df_name in [
        (ACT_TS,    ["Date","Timestamp","date","timestamp"], "Actual"),
        (ACT_PRICE, ["LMP","lmp","Price","price"],           "Actual"),
        (ACT_HUB,   ["HUB","hub","Hub","node"],              "Actual"),
        (DA_TS,     ["Date","Timestamp","date","timestamp"], "DA"),
        (DA_PRICE,  ["lmp","LMP","Price","price"],           "DA"),
        (DA_HUB,    ["node","hub","HUB","Hub"],              "DA"),
        (LOAD_TS,   ["DATE","Date","Timestamp","date"],      "Load"),
    ]:
        df_ref = act if df_name == "Actual" else (da if df_name == "DA" else load)
        if col_guess not in df_ref.columns:
            found = [o for o in options if o in df_ref.columns]
            print(f"  ⚠️  '{col_guess}' not found in {df_name}. Found: {found}")

    # ── 3. Full profile each dataset ──────────────────────────────────────────
    act_ts  = profile_df(act,  "Actual LMP",    ACT_TS,  ACT_PRICE, ACT_HUB)
    da_ts   = profile_df(da,   "Day-Ahead LMP", DA_TS,   DA_PRICE,  DA_HUB)
    load_ts = profile_df(load, "Load",          LOAD_TS)

    # ── 4. Timestamp gap analysis ─────────────────────────────────────────────
    # For actual: timestamps repeat per hub, so check per-hub gaps
    section("PER-HUB TIMESTAMP GAPS: Actual LMP")
    act["_ts"] = act_ts
    for hub in act[ACT_HUB].dropna().unique():
        hub_ts = act.loc[act[ACT_HUB] == hub, "_ts"].dropna().sort_values()
        expected = pd.date_range(hub_ts.min(), hub_ts.max(), freq="h")
        missing = expected.difference(hub_ts)
        print(f"  {hub:<20} : {len(missing):,} missing hours out of {len(expected):,}")

    section("PER-HUB TIMESTAMP GAPS: Day-Ahead LMP")
    da["_ts"] = da_ts
    for hub in da[DA_HUB].dropna().unique():
        hub_ts = da.loc[da[DA_HUB] == hub, "_ts"].dropna().sort_values()
        expected = pd.date_range(hub_ts.min(), hub_ts.max(), freq="h")
        missing = expected.difference(hub_ts)
        print(f"  {hub:<20} : {len(missing):,} missing hours out of {len(expected):,}")

    section("TIMESTAMP GAPS: Load")
    check_timestamp_gaps(load_ts, freq="h", name="Load")

    # ── 5. Hub×Timestamp coverage ─────────────────────────────────────────────
    check_hub_timestamp_coverage(act, ACT_TS, ACT_HUB, "Actual LMP")
    check_hub_timestamp_coverage(da,  DA_TS,  DA_HUB,  "Day-Ahead LMP")

    # ── 6. Hub overlap ────────────────────────────────────────────────────────
    act_hubs = set(act[ACT_HUB].dropna().unique())
    da_hubs  = set(da[DA_HUB].dropna().unique())
    hub_overlap(act_hubs, da_hubs)

    # ── 7. Illinois deep dive ─────────────────────────────────────────────────
    illinois_deep_dive(
        act, da, load,
        ACT_TS, DA_TS, LOAD_TS,
        ACT_PRICE, DA_PRICE,
        ACT_HUB, DA_HUB
    )

    # ── 8. Plots ──────────────────────────────────────────────────────────────
    try:
        plot_illinois(act, ACT_TS, ACT_PRICE, ACT_HUB)
    except Exception as e:
        print(f"  Plot failed: {e}")

    section("EXPLORATION COMPLETE")
    print("  Review all output above before writing any cleaning code.")
    print("  Key things to confirm:")
    print("  1. Exact column names in each CSV")
    print("  2. Missing hours per hub")
    print("  3. Hub overlap (which hubs are in both actual and DA)")
    print("  4. Illinois actual LMP distribution + spike threshold")
    print("  5. Common time window across all 3 datasets")