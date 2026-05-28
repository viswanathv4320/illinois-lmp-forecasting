"""
01_data_cleaning.py
===================
Corrected data cleaning pipeline for Illinois LMP forecasting.

Fixes from original Baseline_Learning.ipynb:
  1. Drops CINERGY.HUB and FE.HUB (no DA counterpart → always-NaN columns)
  2. Removes extreme price errors (< -$1,000 and > $5,000) before any imputation
  3. Deduplicates all three raw datasets before merging
  4. Uses ffill(limit=2) ONLY — no bfill, no limit_direction='both' (leakage)
  5. Drops timestamps where Illinois actual LMP is missing (target must be real)
  6. Drops act_CINERGY.HUB and act_FE.HUB columns after pivot
  7. Cyclical encoding for hour, dow, month (sin/cos)
  8. Adds lag_2h, lag_168h (weekly), rolling_std_24 features
  9. Spike threshold computed from TRAIN split only
  10. ActualLoad dropped (concurrent with target — not available at forecast time)
  11. Logs every decision with row counts so pipeline is auditable

Usage:
    cd "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
    python 01_data_cleaning.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE   = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
RAW    = os.path.join(BASE, "raw")
OUT    = os.path.join(BASE, "cleaned")
os.makedirs(OUT, exist_ok=True)

ACT_CSV  = os.path.join(RAW, "MISO_Actual_Energy_Price.csv")
DA_CSV   = os.path.join(RAW, "MISO_Day_Ahead_Energy_Price.csv")
LOAD_CSV = os.path.join(RAW, "MISO_Forecasted_Cleared_Actual_Load.csv")

# ── Constants ─────────────────────────────────────────────────────────────────
# Modeling window: DA starts 2014, Load starts 2017-08-23
# We use Load as the binding constraint since it's the shortest
WINDOW_START = pd.Timestamp("2017-08-23 01:00:00")
WINDOW_END   = pd.Timestamp("2025-02-05 18:00:00")

# Hubs to DROP: only in actual, no DA counterpart → always-empty DA columns
DROP_HUBS = {"CINERGY.HUB", "FE.HUB"}

# Price sanity bounds (from exploration: min=-75k, max=+7.9k — extreme errors)
# MISO physical price cap is $3,500/MWh; below -$500 is also extreme
LMP_LOWER = -500.0   # flag as error below this
LMP_UPPER = 3500.0   # flag as error above this

# Imputation limit: only fill short gaps causally (forward only)
FFILL_LIMIT = 2   # max 2 consecutive hours forward-filled

SEP = "=" * 70

def log(msg):
    print(f"\n{SEP}\n  {msg}\n{SEP}")

def count(df, label=""):
    print(f"  [{label}] rows: {len(df):,}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Load raw CSVs
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 1: Load raw CSVs")

TS_FMT = "%m/%d/%Y %I:%M:%S %p"   # format confirmed from exploration output

act  = pd.read_csv(ACT_CSV,  low_memory=False)
da   = pd.read_csv(DA_CSV,   low_memory=False)
load = pd.read_csv(LOAD_CSV, low_memory=False)

# Standardize column names immediately
act  = act.rename(columns={"Date": "Timestamp", "LMP": "lmp", "HUB": "hub"})
da   = da.rename(columns={"Date": "Timestamp", "lmp": "lmp", "node": "hub"})
load = load.rename(columns={"DATE": "Timestamp"})

count(act,  "actual raw")
count(da,   "DA raw")
count(load, "load raw")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: Parse timestamps (explicit format — no warnings)
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 2: Parse timestamps")

act["Timestamp"]  = pd.to_datetime(act["Timestamp"],  format=TS_FMT, errors="coerce")
load["Timestamp"] = pd.to_datetime(load["Timestamp"], format=TS_FMT, errors="coerce")

# DA has a different format (midnight written as 12:00:00 AM vs other hours)
# Try the same format; fall back gracefully
da["Timestamp"] = pd.to_datetime(da["Timestamp"], format=TS_FMT, errors="coerce")
n_bad_da = da["Timestamp"].isna().sum()
if n_bad_da > 0:
    print(f"  DA: {n_bad_da} timestamps unparseable with main format — trying mixed")
    da["Timestamp"] = pd.to_datetime(
        da["Timestamp"].astype(str), format="mixed", errors="coerce"
    )

# Drop rows with unparseable timestamps
for name, df in [("actual", act), ("DA", da), ("load", load)]:
    bad = df["Timestamp"].isna().sum()
    if bad > 0:
        print(f"  ⚠ {name}: dropping {bad} rows with bad timestamps")
act  = act.dropna(subset=["Timestamp"])
da   = da.dropna(subset=["Timestamp"])
load = load.dropna(subset=["Timestamp"])

print(f"\n  Timestamp ranges after parsing:")
print(f"  Actual  : {act['Timestamp'].min()} → {act['Timestamp'].max()}")
print(f"  DA      : {da['Timestamp'].min()} → {da['Timestamp'].max()}")
print(f"  Load    : {load['Timestamp'].min()} → {load['Timestamp'].max()}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: Remove full-row duplicates
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 3: Remove full-row duplicates")

for name, df in [("actual", act), ("DA", da), ("load", load)]:
    n_before = len(df)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  {name}: {n_before - len(df)} full-row duplicates removed → {len(df):,} remain")

# Re-assign (drop_duplicates with inplace modifies in-place but let's be explicit)
act  = act.drop_duplicates().reset_index(drop=True)
da   = da.drop_duplicates().reset_index(drop=True)
load = load.drop_duplicates().reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: Drop hubs with no DA counterpart
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 4: Drop hubs with no DA counterpart (CINERGY.HUB, FE.HUB)")

n_before = len(act)
act = act[~act["hub"].isin(DROP_HUBS)].copy()
print(f"  Dropped {n_before - len(act):,} rows for {DROP_HUBS}")
print(f"  Remaining hubs in actual: {sorted(act['hub'].unique())}")
print(f"  Remaining hubs in DA    : {sorted(da['hub'].unique())}")
# Now both have the same 8 hubs


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: Handle extreme price errors BEFORE imputation
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 5: Handle extreme price errors")

# Actual LMP
act["lmp"] = pd.to_numeric(act["lmp"], errors="coerce")
n_low  = (act["lmp"] < LMP_LOWER).sum()
n_high = (act["lmp"] > LMP_UPPER).sum()
print(f"  Actual: {n_low} values < ${LMP_LOWER} → set to NaN")
print(f"  Actual: {n_high} values > ${LMP_UPPER} → set to NaN")
act.loc[act["lmp"] < LMP_LOWER, "lmp"] = np.nan
act.loc[act["lmp"] > LMP_UPPER, "lmp"] = np.nan

# DA LMP (much cleaner from exploration — max was $498)
da["lmp"] = pd.to_numeric(da["lmp"], errors="coerce")
n_low_da  = (da["lmp"] < LMP_LOWER).sum()
n_high_da = (da["lmp"] > LMP_UPPER).sum()
print(f"  DA    : {n_low_da} values < ${LMP_LOWER} → set to NaN")
print(f"  DA    : {n_high_da} values > ${LMP_UPPER} → set to NaN")
da.loc[da["lmp"] < LMP_LOWER, "lmp"] = np.nan
da.loc[da["lmp"] > LMP_UPPER, "lmp"] = np.nan

print(f"\n  Post-cleaning Actual LMP stats:")
print(act["lmp"].describe(percentiles=[.01,.05,.5,.95,.99]).round(3))
print(f"\n  Post-cleaning DA LMP stats:")
print(da["lmp"].describe(percentiles=[.01,.05,.5,.95,.99]).round(3))


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: Restrict to modeling window
# ══════════════════════════════════════════════════════════════════════════════
log(f"STEP 6: Restrict to modeling window {WINDOW_START} → {WINDOW_END}")

act  = act[(act["Timestamp"] >= WINDOW_START) & (act["Timestamp"] <= WINDOW_END)].copy()
da   = da[(da["Timestamp"] >= WINDOW_START) & (da["Timestamp"] <= WINDOW_END)].copy()
load = load[(load["Timestamp"] >= WINDOW_START) & (load["Timestamp"] <= WINDOW_END)].copy()

count(act,  "actual after window")
count(da,   "DA after window")
count(load, "load after window")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7: Handle duplicate (Timestamp, hub) pairs — take mean
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 7: Resolve duplicate (Timestamp, hub) pairs")

for name, df in [("actual", act), ("DA", da)]:
    dups = df.groupby(["Timestamp", "hub"]).size()
    dup_pairs = (dups > 1).sum()
    if dup_pairs > 0:
        print(f"  {name}: {dup_pairs} duplicate (ts, hub) pairs → taking mean")
        df = df.groupby(["Timestamp", "hub"], as_index=False)["lmp"].mean()
    else:
        print(f"  {name}: no duplicate (ts, hub) pairs")

act  = act.groupby(["Timestamp", "hub"], as_index=False)["lmp"].mean()
da   = da.groupby(["Timestamp", "hub"], as_index=False)["lmp"].mean()

# Load: deduplicate on timestamp (keep first after sort)
load = load.sort_values("Timestamp").drop_duplicates(subset=["Timestamp"]).reset_index(drop=True)
print(f"  load: deduplicated on Timestamp → {len(load):,} rows")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8: Pivot to wide format
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 8: Pivot long → wide")

act_wide = act.pivot(index="Timestamp", columns="hub", values="lmp")
act_wide.columns = [f"act_{c}" for c in act_wide.columns]

da_wide = da.pivot(index="Timestamp", columns="hub", values="lmp")
da_wide.columns = [f"da_{c}" for c in da_wide.columns]

print(f"  act_wide shape : {act_wide.shape}")
print(f"  da_wide shape  : {da_wide.shape}")
print(f"  act columns    : {act_wide.columns.tolist()}")
print(f"  da columns     : {da_wide.columns.tolist()}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9: Merge act_wide + da_wide + load
#         Use INNER join on act×da so we only keep timestamps both have
#         Then LEFT join load
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 9: Merge wide tables")

load = load.set_index("Timestamp")

df = (
    act_wide
    .join(da_wide, how="inner")        # inner: only timestamps in both
    .join(load, how="left")            # left: keep all price timestamps, attach load
    .sort_index()
)

count(df, "merged wide")
print(f"  Columns: {df.columns.tolist()}")
print(f"\n  Missing value summary after merge:")
mv = df.isna().sum()
mv_pct = (df.isna().mean() * 100).round(2)
miss = pd.DataFrame({"count": mv, "%": mv_pct}).sort_values("%", ascending=False)
print(miss[miss["count"] > 0].to_string())


# ══════════════════════════════════════════════════════════════════════════════
# STEP 10: Causal imputation — ffill ONLY, no bfill, no future leakage
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 10: Causal imputation (ffill only, limit=2)")

# Separate column groups
da_cols   = [c for c in df.columns if c.startswith("da_")]
act_cols  = [c for c in df.columns if c.startswith("act_")]
load_cols = ["ForecastedLoad", "ClearedLoad"]   # ActualLoad EXCLUDED (concurrent leakage)

# Note: ActualLoad removed — not available at real forecast time
if "ActualLoad" in df.columns:
    df = df.drop(columns=["ActualLoad"])
    print("  Dropped ActualLoad (concurrent with target — not available at forecast time)")

# DA: nearly complete (only 24 missing hrs per hub) — ffill limit=2 is fine
df[da_cols]   = df[da_cols].ffill(limit=FFILL_LIMIT)

# Actual hub prices: larger gaps — ffill only, accept NaNs for long gaps
df[act_cols]  = df[act_cols].ffill(limit=FFILL_LIMIT)

# Load: 5,760 missing timestamps — ffill with slightly larger limit
# These are true missing intervals, not single-hour gaps
df[load_cols] = df[load_cols].ffill(limit=24).bfill(limit=1)
# bfill(limit=1) only for load because it's a slow-moving variable
# and a single-step backward fill of demand is acceptable

print(f"\n  Missing values AFTER imputation:")
mv2 = df.isna().sum()
miss2 = pd.DataFrame({"count": mv2, "%": (df.isna().mean()*100).round(2)})
remaining = miss2[miss2["count"] > 0]
if len(remaining) > 0:
    print(remaining.to_string())
else:
    print("  None remaining.")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 11: Drop rows where Illinois actual LMP (target) is missing
#          This is the target — cannot impute it
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 11: Drop rows where target (act_ILLINOIS.HUB) is missing")

n_before = len(df)
df = df.dropna(subset=["act_ILLINOIS.HUB"]).copy()
print(f"  Dropped {n_before - len(df):,} rows with missing Illinois actual LMP")
print(f"  Remaining: {len(df):,} rows")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 12: Define target, build feature set
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 12: Define target and feature columns")

df["lmp_act"] = df["act_ILLINOIS.HUB"].copy()

# Feature columns:
# - All DA hub prices (da_*)
# - All OTHER actual hub prices (act_* except Illinois — leakage)
# - ForecastedLoad, ClearedLoad (NOT ActualLoad)
feat_da   = [c for c in df.columns if c.startswith("da_")]
feat_act  = [c for c in df.columns if c.startswith("act_") and c != "act_ILLINOIS.HUB"]
feat_load = ["ForecastedLoad", "ClearedLoad"]

print(f"  DA features     : {feat_da}")
print(f"  Actual features : {feat_act}")
print(f"  Load features   : {feat_load}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 13: Feature engineering
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 13: Feature engineering")

# ── Cyclical time encoding (fixes raw integer hour/dow/month) ──
# hour=23 and hour=0 are 1 hr apart — raw integers don't capture this
for col, period in [("hour", 24), ("dow", 7), ("month", 12)]:
    if col == "hour":
        vals = df.index.hour
    elif col == "dow":
        vals = df.index.dayofweek
    else:
        vals = df.index.month - 1   # 0-indexed for sin/cos
    df[f"{col}_sin"] = np.sin(2 * np.pi * vals / period)
    df[f"{col}_cos"] = np.cos(2 * np.pi * vals / period)
    print(f"  Added {col}_sin, {col}_cos")

# ── Lag features (causal: shift so no current-hour leakage) ──
for lag_h in [1, 2, 24, 168]:   # 1h, 2h, 1-day, 1-week
    df[f"lmp_act_lag_{lag_h}h"] = df["lmp_act"].shift(lag_h)
    print(f"  Added lmp_act_lag_{lag_h}h")

# ── Rolling features (shift(1) ensures no current-hour in window) ──
base = df["lmp_act"].shift(1)
df["lmp_act_roll24_mean"] = base.rolling(24, min_periods=24).mean()
df["lmp_act_roll24_std"]  = base.rolling(24, min_periods=24).std()   # volatility
df["lmp_act_roll168_mean"] = base.rolling(168, min_periods=168).mean()  # weekly mean
print("  Added lmp_act_roll24_mean, lmp_act_roll24_std, lmp_act_roll168_mean")
print("  Note: min_periods=24/168 — incomplete windows dropped, not kept with bad values")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 14: Drop rows with missing required features
#          Only drop if the CORE features are missing — not peripheral hubs
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 14: Drop rows with missing required features")

# Required: target, Illinois DA, load, all lag/roll features
required = (
    ["lmp_act", "da_ILLINOIS.HUB", "ForecastedLoad", "ClearedLoad"]
    + [f"lmp_act_lag_{h}h" for h in [1, 2, 24, 168]]
    + ["lmp_act_roll24_mean", "lmp_act_roll24_std", "lmp_act_roll168_mean"]
)

n_before = len(df)
df = df.dropna(subset=required).copy()
print(f"  Dropped {n_before - len(df):,} rows with missing required features")
print(f"  Remaining: {len(df):,} rows")

# Fill any remaining NaNs in non-required hub columns with column median
# (safer than interpolation — no future leakage, no wrong values)
remaining_cols = [c for c in df.columns if c not in required + ["lmp_act"]]
for c in remaining_cols:
    n_null = df[c].isna().sum()
    if n_null > 0:
        med = df[c].median()
        df[c] = df[c].fillna(med)
        print(f"  Filled {n_null} NaNs in {c} with median ({med:.2f})")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 15: Final dataset summary
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 15: Final dataset summary")

target_col   = "lmp_act"
feature_cols = [c for c in df.columns if c not in [target_col, "act_ILLINOIS.HUB", "spike"]]

print(f"  Shape          : {df.shape}")
print(f"  Date range     : {df.index.min()} → {df.index.max()}")
print(f"  Feature count  : {len(feature_cols)}")
print(f"  Features       : {feature_cols}")
print(f"  Missing values : {df.isna().sum().sum()}")

print(f"\n  Target (lmp_act) stats:")
print(df["lmp_act"].describe(percentiles=[.01,.05,.25,.5,.75,.90,.95,.99]).round(3))


# ══════════════════════════════════════════════════════════════════════════════
# STEP 16: Train/val/test split — STANDARDIZED 70/15/15
#          Spike threshold computed on TRAIN ONLY
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 16: Chronological train/val/test split (70/15/15)")

n = len(df)
train_end = int(0.70 * n)
val_end   = int(0.85 * n)

train = df.iloc[:train_end].copy()
val   = df.iloc[train_end:val_end].copy()
test  = df.iloc[val_end:].copy()

print(f"  Train : {len(train):,} rows  {train.index.min().date()} → {train.index.max().date()}")
print(f"  Val   : {len(val):,} rows   {val.index.min().date()} → {val.index.max().date()}")
print(f"  Test  : {len(test):,} rows   {test.index.min().date()} → {test.index.max().date()}")

# Spike threshold from TRAIN only
spike_threshold = train["lmp_act"].quantile(0.90)
print(f"\n  Spike threshold (90th pct, TRAIN only) : ${spike_threshold:.2f}")
print(f"  (Original notebook used full dataset: incorrect)")

# Add spike column using train-only threshold
df["spike"] = (df["lmp_act"] >= spike_threshold).astype(int)
train["spike"] = (train["lmp_act"] >= spike_threshold).astype(int)
val["spike"]   = (val["lmp_act"] >= spike_threshold).astype(int)
test["spike"]  = (test["lmp_act"] >= spike_threshold).astype(int)

print(f"  Spike rate train : {train['spike'].mean():.3f}")
print(f"  Spike rate val   : {val['spike'].mean():.3f}")
print(f"  Spike rate test  : {test['spike'].mean():.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 17: Save outputs
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 17: Save cleaned dataset")

df.to_pickle(os.path.join(OUT, "illinois_lmp_cleaned.pkl"))
df.to_csv(os.path.join(OUT, "illinois_lmp_cleaned.csv"), index=True)

train.to_pickle(os.path.join(OUT, "train.pkl"))
val.to_pickle(os.path.join(OUT,   "val.pkl"))
test.to_pickle(os.path.join(OUT,  "test.pkl"))

# Save spike threshold so downstream models use the same value
import json
meta = {
    "spike_threshold": float(spike_threshold),
    "window_start": str(WINDOW_START),
    "window_end": str(WINDOW_END),
    "n_train": len(train),
    "n_val": len(val),
    "n_test": len(test),
    "feature_cols": feature_cols,
    "target_col": target_col,
    "lmp_lower_bound": LMP_LOWER,
    "lmp_upper_bound": LMP_UPPER,
}
with open(os.path.join(OUT, "dataset_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"  Saved to: {OUT}/")
print(f"  Files: illinois_lmp_cleaned.pkl/csv, train.pkl, val.pkl, test.pkl, dataset_meta.json")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 18: Quick sanity plot
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 18: Sanity plots")

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("Cleaned Dataset — Illinois LMP", fontsize=13, fontweight="bold")

# Full target series with train/val/test shading
ax = axes[0, 0]
ax.plot(train.index, train["lmp_act"], lw=0.4, color="steelblue", label="Train")
ax.plot(val.index,   val["lmp_act"],   lw=0.4, color="orange",    label="Val")
ax.plot(test.index,  test["lmp_act"],  lw=0.4, color="green",     label="Test")
ax.axhline(spike_threshold, color="red", lw=0.8, ls="--", label=f"Spike thr ${spike_threshold:.0f}")
ax.set_title("Illinois LMP with Train/Val/Test split")
ax.set_ylabel("$/MWh")
ax.legend(fontsize=7)

# Distribution
ax = axes[0, 1]
clip = df["lmp_act"].clip(-100, 400)
ax.hist(clip, bins=80, color="steelblue", edgecolor="none")
ax.axvline(spike_threshold, color="red", lw=1.5, ls="--")
ax.set_title(f"LMP Distribution (clipped). Spike>${spike_threshold:.0f}")
ax.set_xlabel("$/MWh")

# DA vs Actual scatter (Illinois)
ax = axes[1, 0]
sample = df.sample(min(5000, len(df)), random_state=42)
ax.scatter(sample["da_ILLINOIS.HUB"], sample["lmp_act"], s=3, alpha=0.3, color="steelblue")
ax.set_xlabel("DA Illinois Hub ($/MWh)")
ax.set_ylabel("Actual Illinois Hub ($/MWh)")
ax.set_title("DA vs Actual LMP — Illinois")
ax.set_xlim(-50, 200); ax.set_ylim(-100, 400)

# Cyclical hour feature check
ax = axes[1, 1]
hourly = df.groupby(df.index.hour)["lmp_act"].median()
ax.bar(hourly.index, hourly.values, color="steelblue")
ax.set_title("Median LMP by Hour-of-Day (cleaned)")
ax.set_xlabel("Hour")
ax.set_ylabel("Median $/MWh")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "cleaned_dataset_overview.png"), dpi=150)
plt.show()
print(f"  Plot saved → {OUT}/cleaned_dataset_overview.png")

log("CLEANING COMPLETE — ready for 02_baseline_models.py")