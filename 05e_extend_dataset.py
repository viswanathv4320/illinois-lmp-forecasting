"""
05e_extend_dataset.py
=====================
Merges recent gridstatus data with original cleaned dataset.
Rebuilds features and creates extended train/val/test splits.

Usage:
    python 05e_extend_dataset.py
"""

import pandas as pd
import numpy as np
import json, os, warnings
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE        = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
CLEANED     = os.path.join(BASE, "cleaned")
RECENT      = os.path.join(BASE, "recent_data")
OUT         = os.path.join(BASE, "cleaned_extended")
os.makedirs(OUT, exist_ok=True)

SEP = "=" * 70
def log(msg): print(f"\n{SEP}\n  {msg}\n{SEP}")

FFILL_LIMIT = 2
LMP_LOWER   = -500.0
LMP_UPPER   = 3500.0

# Hubs in our cleaned dataset
TARGET_HUBS = [
    "ILLINOIS.HUB", "INDIANA.HUB", "MICHIGAN.HUB", "MINN.HUB",
    "ARKANSAS.HUB", "LOUISIANA.HUB", "TEXAS.HUB", "MS.HUB"
]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Load original cleaned dataset
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 1: Load original cleaned dataset")

df_orig = pd.read_csv(
    os.path.join(CLEANED, "illinois_lmp_cleaned.csv"),
    index_col=0, parse_dates=True
)
print(f"  Original shape : {df_orig.shape}")
print(f"  Date range     : {df_orig.index.min().date()} → {df_orig.index.max().date()}")

# Drop lag/roll/cyclical features — we'll rebuild from scratch
drop_feats = (
    [c for c in df_orig.columns if "lag" in c or "roll" in c]
    + ["hour_sin","hour_cos","dow_sin","dow_cos","month_sin","month_cos","spike"]
)
drop_feats = [c for c in drop_feats if c in df_orig.columns]
df_base = df_orig.drop(columns=drop_feats)
print(f"  Base columns   : {df_base.columns.tolist()}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: Load and process recent data
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 2: Load and process recent data")

# ── Recent actual LMP ──
df_act_new = pd.read_csv(os.path.join(RECENT, "recent_actual_lmp.csv"),
                          parse_dates=["Timestamp"])
df_act_new["lmp"] = pd.to_numeric(df_act_new["lmp"], errors="coerce")
df_act_new.loc[df_act_new["lmp"] < LMP_LOWER, "lmp"] = np.nan
df_act_new.loc[df_act_new["lmp"] > LMP_UPPER, "lmp"] = np.nan
df_act_new = df_act_new.dropna(subset=["lmp"])
df_act_new = df_act_new.groupby(["Timestamp","hub"], as_index=False)["lmp"].mean()
print(f"  Recent actual  : {df_act_new.shape}")
print(f"  Hubs           : {sorted(df_act_new['hub'].unique())}")

# Pivot to wide
act_wide_new = df_act_new.pivot(
    index="Timestamp", columns="hub", values="lmp"
)
act_wide_new.columns = [f"act_{c}" for c in act_wide_new.columns]

# ── Recent DA LMP ──
df_da_new = pd.read_csv(os.path.join(RECENT, "recent_dayahead_lmp.csv"),
                         parse_dates=["Timestamp"])
df_da_new["lmp"] = pd.to_numeric(df_da_new["lmp"], errors="coerce")
df_da_new = df_da_new.dropna(subset=["lmp"])
df_da_new = df_da_new.groupby(["Timestamp","hub"], as_index=False)["lmp"].mean()
print(f"  Recent DA      : {df_da_new.shape}")

da_wide_new = df_da_new.pivot(
    index="Timestamp", columns="hub", values="lmp"
)
da_wide_new.columns = [f"da_{c}" for c in da_wide_new.columns]

# ── Recent load ──
df_load_new = pd.read_csv(os.path.join(RECENT, "recent_load.csv"),
                           parse_dates=["Timestamp"])
df_load_new = df_load_new.sort_values("Timestamp").drop_duplicates("Timestamp")
df_load_new = df_load_new.set_index("Timestamp")
# Rename to match original column names
df_load_new = df_load_new.rename(columns={"SystemLoad": "ForecastedLoad"})
df_load_new["ClearedLoad"] = df_load_new["ForecastedLoad"]  # proxy
print(f"  Recent load    : {df_load_new.shape}")

# ── Merge recent into wide format ──
df_recent_wide = (
    act_wide_new
    .join(da_wide_new, how="inner")
    .join(df_load_new[["ForecastedLoad","ClearedLoad"]], how="left")
    .sort_index()
)
df_recent_wide["lmp_act"] = df_recent_wide.get("act_ILLINOIS.HUB")

# Drop act_ILLINOIS.HUB from features
if "act_ILLINOIS.HUB" in df_recent_wide.columns:
    df_recent_wide = df_recent_wide.drop(columns=["act_ILLINOIS.HUB"])

# Align columns with original
common_cols = [c for c in df_base.columns if c in df_recent_wide.columns]
df_recent_wide = df_recent_wide[common_cols].copy()

print(f"\n  Recent wide    : {df_recent_wide.shape}")
print(f"  Date range     : {df_recent_wide.index.min().date()} → {df_recent_wide.index.max().date()}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: Concatenate original + recent
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 3: Concatenate original + recent")

# Align columns
common_cols = [c for c in df_base.columns if c in df_recent_wide.columns]
df_combined = pd.concat([
    df_base[common_cols],
    df_recent_wide[common_cols]
]).sort_index()

# Remove any overlapping timestamps (keep recent)
df_combined = df_combined[~df_combined.index.duplicated(keep="last")]

print(f"  Combined shape : {df_combined.shape}")
print(f"  Date range     : {df_combined.index.min().date()} → {df_combined.index.max().date()}")
total_days = (df_combined.index.max() - df_combined.index.min()).days
print(f"  Total span     : {total_days} days (~{total_days/365:.1f} years)")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: Imputation
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 4: Causal imputation (ffill only)")

da_cols   = [c for c in df_combined.columns if c.startswith("da_")]
act_cols  = [c for c in df_combined.columns if c.startswith("act_")]
load_cols = [c for c in df_combined.columns if c in ["ForecastedLoad","ClearedLoad"]]

df_combined[da_cols]   = df_combined[da_cols].ffill(limit=FFILL_LIMIT)
df_combined[act_cols]  = df_combined[act_cols].ffill(limit=FFILL_LIMIT)
df_combined[load_cols] = df_combined[load_cols].ffill(limit=24).bfill(limit=1)

# Drop rows where target is missing
n_before = len(df_combined)
df_combined = df_combined.dropna(subset=["lmp_act"]).copy()
print(f"  Dropped {n_before - len(df_combined):,} rows with missing target")
print(f"  Remaining: {len(df_combined):,}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: Rebuild features
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 5: Rebuild features")

# Cyclical encoding
for col, period in [("hour",24),("dow",7),("month",12)]:
    vals = (df_combined.index.hour if col=="hour"
            else df_combined.index.dayofweek if col=="dow"
            else df_combined.index.month - 1)
    df_combined[f"{col}_sin"] = np.sin(2*np.pi*vals/period)
    df_combined[f"{col}_cos"] = np.cos(2*np.pi*vals/period)

# Lags
for lag_h in [1,2,24,168]:
    df_combined[f"lmp_act_lag_{lag_h}h"] = df_combined["lmp_act"].shift(lag_h)

# Rolling
base = df_combined["lmp_act"].shift(1)
df_combined["lmp_act_roll24_mean"]  = base.rolling(24,  min_periods=24).mean()
df_combined["lmp_act_roll24_std"]   = base.rolling(24,  min_periods=24).std()
df_combined["lmp_act_roll168_mean"] = base.rolling(168, min_periods=168).mean()

# Drop rows with missing required features
required = (
    ["lmp_act","da_ILLINOIS.HUB","ForecastedLoad","ClearedLoad"]
    + [f"lmp_act_lag_{h}h" for h in [1,2,24,168]]
    + ["lmp_act_roll24_mean","lmp_act_roll24_std","lmp_act_roll168_mean"]
)
n_before = len(df_combined)
df_combined = df_combined.dropna(subset=required).copy()
print(f"  Dropped {n_before-len(df_combined):,} rows for missing features")
print(f"  Final shape: {df_combined.shape}")

# Fill remaining NaNs in non-required hub columns with median
non_req = [c for c in df_combined.columns
           if c not in required + ["lmp_act","spike"]
           and df_combined[c].isna().sum() > 0]
for c in non_req:
    med = df_combined[c].median()
    df_combined[c] = df_combined[c].fillna(med)
    print(f"  Filled {c} NaNs with median {med:.2f}")

print(f"\n  Missing values: {df_combined.isna().sum().sum()}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: Train/val/test split (70/15/15)
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 6: Train/Val/Test split (70/15/15)")

n = len(df_combined)
train_end = int(0.70*n)
val_end   = int(0.85*n)

train    = df_combined.iloc[:train_end].copy()
val      = df_combined.iloc[train_end:val_end].copy()
test     = df_combined.iloc[val_end:].copy()
trainval = pd.concat([train,val])

spike_thresh = train["lmp_act"].quantile(0.90)
df_combined["spike"] = (df_combined["lmp_act"] >= spike_thresh).astype(int)
train["spike"] = (train["lmp_act"] >= spike_thresh).astype(int)
val["spike"]   = (val["lmp_act"]   >= spike_thresh).astype(int)
test["spike"]  = (test["lmp_act"]  >= spike_thresh).astype(int)

print(f"  Train : {len(train):,}  {train.index.min().date()} → {train.index.max().date()}")
print(f"  Val   : {len(val):,}   {val.index.min().date()} → {val.index.max().date()}")
print(f"  Test  : {len(test):,}   {test.index.min().date()} → {test.index.max().date()}")
print(f"  Spike threshold (train 90th pct): ${spike_thresh:.2f}")
print(f"  Spike rate — train: {train['spike'].mean():.3f}  val: {val['spike'].mean():.3f}  test: {test['spike'].mean():.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7: Save
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 7: Save extended dataset")

target_col   = "lmp_act"
feature_cols = [c for c in df_combined.columns
                if c not in [target_col,"spike","act_ILLINOIS.HUB"]]

df_combined.to_csv(os.path.join(OUT, "illinois_lmp_extended.csv"), index=True)
train.to_csv(os.path.join(OUT, "train.csv"), index=True)
val.to_csv(os.path.join(OUT,   "val.csv"),   index=True)
test.to_csv(os.path.join(OUT,  "test.csv"),  index=True)

meta = {
    "spike_threshold": float(spike_thresh),
    "window_start": str(df_combined.index.min()),
    "window_end":   str(df_combined.index.max()),
    "n_train": len(train), "n_val": len(val), "n_test": len(test),
    "feature_cols": feature_cols,
    "target_col": target_col,
    "note": "Extended dataset including gridstatus data Feb 2025 onwards"
}
import json
with open(os.path.join(OUT, "dataset_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"  Saved to: {OUT}/")
print(f"  Shape: {df_combined.shape}")
print(f"  Features: {len(feature_cols)}")

log("EXTENSION COMPLETE — re-run 02_baseline_models.py pointing to cleaned_extended/")
print("\n  Update CLEANED path in 02_baseline_models.py to:")
print(f"  CLEANED = '{OUT}'")