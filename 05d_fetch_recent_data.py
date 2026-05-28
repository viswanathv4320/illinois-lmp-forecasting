"""
05d_fetch_recent_data.py
========================
Fetch MISO data from Feb 2025 → today using gridstatus.
Extends our cleaned dataset with ~15 months of new data.

Usage:
    python 05d_fetch_recent_data.py

Note: Fetches day by day — expect ~20-30 min for 15 months of data.
      Progress is saved incrementally so you can resume if interrupted.
"""

import pandas as pd
import numpy as np
import gridstatus
import os
import time
import pickle
from datetime import date, timedelta

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE    = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
OUT     = os.path.join(BASE, "recent_data")
os.makedirs(OUT, exist_ok=True)

# ── Config ─────────────────────────────────────────────────────────────────────
# Start from day after our cleaned dataset ends
FETCH_START = date(2025, 2, 6)
FETCH_END   = date.today() - timedelta(days=1)  # yesterday (today may be incomplete)
CHUNK_DAYS  = 7    # fetch 1 week at a time to avoid timeouts

# Hubs we care about (same as our cleaned dataset)
TARGET_HUBS = [
    "ILLINOIS.HUB", "INDIANA.HUB", "MICHIGAN.HUB", "MINN.HUB",
    "ARKANSAS.HUB", "LOUISIANA.HUB", "TEXAS.HUB", "MS.HUB"
]

SEP = "=" * 70
def log(msg): print(f"\n{SEP}\n  {msg}\n{SEP}")

miso = gridstatus.MISO()


# ══════════════════════════════════════════════════════════════════════════════
# HELPER: fetch one chunk
# ══════════════════════════════════════════════════════════════════════════════
def fetch_chunk(start_date, end_date):
    """Fetch actual LMP, DA LMP, and load for a date range."""
    results = {}

    # ── Actual LMP ──
    try:
        df_act = miso.get_lmp(
            date=start_date.strftime("%Y-%m-%d"),
            end=(end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
            market="REAL_TIME_HOURLY_FINAL",
        )
        # Filter to our hubs only
        df_act = df_act[df_act["Location"].isin(TARGET_HUBS)].copy()
        # Clean timestamp
        df_act["Timestamp"] = pd.to_datetime(df_act["Interval Start"]).dt.tz_localize(None)
        df_act = df_act[["Timestamp", "Location", "LMP"]].rename(
            columns={"Location": "hub", "LMP": "lmp"}
        )
        results["actual"] = df_act
        print(f"    Actual LMP: {len(df_act):,} rows")
    except Exception as e:
        print(f"    Actual LMP: ❌ {e}")
        results["actual"] = None

    # ── Day-Ahead LMP ──
    try:
        df_da = miso.get_lmp(
            date=start_date.strftime("%Y-%m-%d"),
            end=(end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
            market="DAY_AHEAD_HOURLY",
        )
        df_da = df_da[df_da["Location"].isin(TARGET_HUBS)].copy()
        df_da["Timestamp"] = pd.to_datetime(df_da["Interval Start"]).dt.tz_localize(None)
        df_da = df_da[["Timestamp", "Location", "LMP"]].rename(
            columns={"Location": "hub", "LMP": "lmp"}
        )
        results["dayahead"] = df_da
        print(f"    DA LMP    : {len(df_da):,} rows")
    except Exception as e:
        print(f"    DA LMP    : ❌ {e}")
        results["dayahead"] = None

    # ── Load ──
    try:
        # get_zonal_load_hourly only fetches one day at a time
        load_dfs = []
        current = start_date
        while current <= end_date:
            try:
                df_l = miso.get_zonal_load_hourly(
                    date=current.strftime("%Y-%m-%d")
                )
                df_l["Timestamp"] = pd.to_datetime(
                    df_l["Interval Start"]
                ).dt.tz_localize(None)
                # Use MISO total as system load proxy
                df_l = df_l[["Timestamp", "MISO"]].rename(
                    columns={"MISO": "SystemLoad"}
                )
                load_dfs.append(df_l)
            except Exception as e:
                print(f"      Load {current}: ❌ {str(e)[:50]}")
            current += timedelta(days=1)
            time.sleep(0.3)

        if load_dfs:
            df_load = pd.concat(load_dfs, ignore_index=True)
            results["load"] = df_load
            print(f"    Load      : {len(df_load):,} rows")
        else:
            results["load"] = None
    except Exception as e:
        print(f"    Load      : ❌ {e}")
        results["load"] = None

    return results


# ══════════════════════════════════════════════════════════════════════════════
# MAIN FETCH LOOP
# ══════════════════════════════════════════════════════════════════════════════
log(f"FETCHING MISO DATA: {FETCH_START} → {FETCH_END}")
print(f"  Total days: {(FETCH_END - FETCH_START).days + 1}")
print(f"  Chunk size: {CHUNK_DAYS} days")
print(f"  Estimated chunks: {((FETCH_END - FETCH_START).days + 1) // CHUNK_DAYS + 1}")

# Check for existing progress
progress_file = os.path.join(OUT, "fetch_progress.pkl")
if os.path.exists(progress_file):
    with open(progress_file, "rb") as f:
        all_actual, all_dayahead, all_load, last_date = pickle.load(f)
    FETCH_START = last_date + timedelta(days=1)
    print(f"\n  Resuming from {FETCH_START} (found existing progress)")
else:
    all_actual   = []
    all_dayahead = []
    all_load     = []

current = FETCH_START
chunk_num = 0

while current <= FETCH_END:
    chunk_end = min(current + timedelta(days=CHUNK_DAYS-1), FETCH_END)
    chunk_num += 1
    print(f"\n  Chunk {chunk_num}: {current} → {chunk_end}")

    results = fetch_chunk(current, chunk_end)

    if results["actual"]   is not None: all_actual.append(results["actual"])
    if results["dayahead"] is not None: all_dayahead.append(results["dayahead"])
    if results["load"]     is not None: all_load.append(results["load"])

    # Save progress after each chunk
    with open(progress_file, "wb") as f:
        pickle.dump((all_actual, all_dayahead, all_load, chunk_end), f)

    current = chunk_end + timedelta(days=1)
    time.sleep(1)

# ══════════════════════════════════════════════════════════════════════════════
# COMBINE AND SAVE
# ══════════════════════════════════════════════════════════════════════════════
log("COMBINING AND SAVING")

if all_actual:
    df_act_combined = pd.concat(all_actual, ignore_index=True).drop_duplicates()
    df_act_combined.to_csv(os.path.join(OUT, "recent_actual_lmp.csv"), index=False)
    print(f"  Actual LMP  : {df_act_combined.shape}")
    print(f"  Date range  : {df_act_combined['Timestamp'].min()} → {df_act_combined['Timestamp'].max()}")
    print(f"  Hubs        : {sorted(df_act_combined['hub'].unique())}")
    print(f"  Sample      :\n{df_act_combined[df_act_combined['hub']=='ILLINOIS.HUB'].head(3)}")

if all_dayahead:
    df_da_combined = pd.concat(all_dayahead, ignore_index=True).drop_duplicates()
    df_da_combined.to_csv(os.path.join(OUT, "recent_dayahead_lmp.csv"), index=False)
    print(f"\n  DA LMP      : {df_da_combined.shape}")
    print(f"  Date range  : {df_da_combined['Timestamp'].min()} → {df_da_combined['Timestamp'].max()}")

if all_load:
    df_load_combined = pd.concat(all_load, ignore_index=True).drop_duplicates()
    df_load_combined.to_csv(os.path.join(OUT, "recent_load.csv"), index=False)
    print(f"\n  Load        : {df_load_combined.shape}")
    print(f"  Date range  : {df_load_combined['Timestamp'].min()} → {df_load_combined['Timestamp'].max()}")

# Clean up progress file
if os.path.exists(progress_file):
    os.remove(progress_file)

log("FETCH COMPLETE — run 05e_extend_dataset.py next")
print(f"  Files saved to: {OUT}/")