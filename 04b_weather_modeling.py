"""
04b_weather_modeling.py
=======================
Weather ablation study using correctly cleaned dataset.

Requires: 04a_fetch_weather.py to have been run first.

Usage:
    python 04b_weather_modeling.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json, os, warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE        = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
CLEANED     = os.path.join(BASE, "cleaned")
WEATHER_RAW = os.path.join(BASE, "weather_raw", "illinois_weather_raw.csv")
OUT         = os.path.join(BASE, "weather_results_v2")
os.makedirs(OUT, exist_ok=True)

SEP = "=" * 70
def log(msg): print(f"\n{SEP}\n  {msg}\n{SEP}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Load cleaned dataset + weather
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 1: Load cleaned dataset and weather data")

df_clean = pd.read_pickle(os.path.join(CLEANED, "illinois_lmp_cleaned.pkl"))
df_weather = pd.read_csv(WEATHER_RAW, parse_dates=["Timestamp"])
df_weather = df_weather.set_index("Timestamp").sort_index()

print(f"  Cleaned dataset : {df_clean.shape}  {df_clean.index.min().date()} → {df_clean.index.max().date()}")
print(f"  Weather data    : {df_weather.shape}  {df_weather.index.min().date()} → {df_weather.index.max().date()}")

WEATHER_COLS = df_weather.columns.tolist()
print(f"  Weather columns : {WEATHER_COLS}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: Merge on timestamp (left join — keep all cleaned rows)
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 2: Merge cleaned dataset with weather")

df = df_clean.join(df_weather, how="left")

print(f"  Merged shape: {df.shape}")
print(f"\n  Weather missing after merge:")
miss = df[WEATHER_COLS].isna().sum()
print(miss[miss > 0].to_string() if miss.sum() > 0 else "  None.")

# Fill small gaps causally (ffill only)
df[WEATHER_COLS] = df[WEATHER_COLS].ffill(limit=3)

# Check remaining
miss_after = df[WEATHER_COLS].isna().sum().sum()
print(f"  Missing after ffill: {miss_after}")

# Drop rows where weather is still missing
n_before = len(df)
df = df.dropna(subset=WEATHER_COLS).copy()
print(f"  Dropped {n_before - len(df):,} rows with missing weather")
print(f"  Final shape: {df.shape}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: Define feature sets
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 3: Define feature sets")

TARGET = "lmp_act"

# Base features — exactly same as 02_baseline_models.py
with open(os.path.join(CLEANED, "dataset_meta.json")) as f:
    meta = json.load(f)

BASE_FEATURES = [c for c in meta["feature_cols"]
                 if c not in ["spike", "act_ILLINOIS.HUB"]
                 and c in df.columns]

ALL_FEATURES = BASE_FEATURES + WEATHER_COLS

print(f"  Base features    : {len(BASE_FEATURES)}")
print(f"  Weather features : {len(WEATHER_COLS)}")
print(f"  All features     : {len(ALL_FEATURES)}")
print(f"  Base features    : {BASE_FEATURES}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: Same 70/15/15 split
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 4: Train/Val/Test split (70/15/15)")

n = len(df)
train_end = int(0.70 * n)
val_end   = int(0.85 * n)

train    = df.iloc[:train_end].copy()
val      = df.iloc[train_end:val_end].copy()
test     = df.iloc[val_end:].copy()
trainval = pd.concat([train, val])

spike_thresh = train[TARGET].quantile(0.90)

print(f"  Train : {len(train):,}  {train.index.min().date()} → {train.index.max().date()}")
print(f"  Val   : {len(val):,}   {val.index.min().date()} → {val.index.max().date()}")
print(f"  Test  : {len(test):,}   {test.index.min().date()} → {test.index.max().date()}")
print(f"  Spike threshold: ${spike_thresh:.2f}")

y_test = test[TARGET].values


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: Model helpers
# ══════════════════════════════════════════════════════════════════════════════
def evaluate(y_true, y_pred):
    return {
        "mae":  mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2":   r2_score(y_true, y_pred)
    }

def error_by_range(y_true, y_pred, label):
    ranges = [(None,30,"<$30"),(30,60,"$30-60"),(60,150,"$60-150"),(150,None,">$150")]
    print(f"\n  Price-range — {label}:")
    print(f"  {'Range':<12} {'N':>6} {'MAE':>8} {'R²':>8}")
    print(f"  {'-'*38}")
    for lo, hi, name in ranges:
        mask = (y_true >= (lo or -np.inf)) & (y_true < (hi or np.inf))
        n = mask.sum()
        if n < 10: continue
        mae = mean_absolute_error(y_true[mask], y_pred[mask])
        r2  = r2_score(y_true[mask], y_pred[mask])
        print(f"  {name:<12} {n:>6,} {mae:>8.2f} {r2:>8.3f}")

tscv = TimeSeriesSplit(n_splits=5)

results     = {}   # (model, feature_set) → metrics
predictions = {}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: Run models
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 6: Train and evaluate models")

for feat_name, feat_cols in [("NoWeather", BASE_FEATURES), ("WithWeather", ALL_FEATURES)]:
    X_tr  = train[feat_cols];    y_tr  = train[TARGET]
    X_v   = val[feat_cols];      y_v   = val[TARGET]
    X_te  = test[feat_cols]
    X_tv  = trainval[feat_cols]; y_tv  = trainval[TARGET]

    print(f"\n  ── {feat_name} ({len(feat_cols)} features) ──")

    # ── RidgeCV ──
    pipe = Pipeline([("sc", RobustScaler()),
                     ("m",  RidgeCV(alphas=[0.01,0.1,1,10,100], cv=tscv))])
    pipe.fit(X_tr, y_tr)
    pipe.fit(X_tv, y_tv)
    preds = pipe.predict(X_te)
    m = evaluate(y_test, preds)
    results[("RidgeCV", feat_name)] = m
    predictions[("RidgeCV", feat_name)] = preds
    print(f"  RidgeCV      MAE=${m['mae']:.2f}  RMSE=${m['rmse']:.2f}  R²={m['r2']:.4f}")
    if feat_name == "WithWeather":
        error_by_range(y_test, preds, f"RidgeCV {feat_name}")

    # ── Random Forest ──
    best_mae, best_params = float("inf"), {}
    for n_est in [100, 300]:
        for max_d in [10, None]:
            rf = RandomForestRegressor(n_estimators=n_est, max_depth=max_d,
                                       min_samples_leaf=5, n_jobs=-1, random_state=42)
            rf.fit(X_tr, y_tr)
            vmae = mean_absolute_error(y_v, rf.predict(X_v))
            if vmae < best_mae:
                best_mae = vmae
                best_params = {"n_estimators": n_est, "max_depth": max_d}
    rf_final = RandomForestRegressor(**best_params, min_samples_leaf=5,
                                     n_jobs=-1, random_state=42)
    rf_final.fit(X_tv, y_tv)
    preds = rf_final.predict(X_te)
    m = evaluate(y_test, preds)
    results[("RandomForest", feat_name)] = m
    predictions[("RandomForest", feat_name)] = preds
    print(f"  RandomForest MAE=${m['mae']:.2f}  RMSE=${m['rmse']:.2f}  R²={m['r2']:.4f}")
    if feat_name == "WithWeather":
        error_by_range(y_test, preds, f"RandomForest {feat_name}")

    # ── XGBoost ──
    if HAS_XGB:
        scaler = RobustScaler()
        Xtr_s = scaler.fit_transform(X_tr);  Xv_s  = scaler.transform(X_v)
        Xtv_s = scaler.fit_transform(X_tv);  Xte_s = scaler.transform(X_te)

        best_mae, best_params = float("inf"), {}
        for lr in [0.05, 0.1]:
            for md in [4, 6]:
                xm = xgb.XGBRegressor(n_estimators=300, max_depth=md,
                                      learning_rate=lr, subsample=0.8,
                                      random_state=42, verbosity=0, n_jobs=-1)
                xm.fit(Xtr_s, y_tr, eval_set=[(Xv_s, y_v)], verbose=False)
                vmae = mean_absolute_error(y_v, xm.predict(Xv_s))
                if vmae < best_mae:
                    best_mae = vmae
                    best_params = {"max_depth": md, "learning_rate": lr}

        xm_final = xgb.XGBRegressor(n_estimators=300, subsample=0.8,
                                     random_state=42, verbosity=0, n_jobs=-1,
                                     **best_params)
        xm_final.fit(Xtv_s, y_tv)
        preds = xm_final.predict(Xte_s)
        m = evaluate(y_test, preds)
        results[("XGBoost", feat_name)] = m
        predictions[("XGBoost", feat_name)] = preds
        print(f"  XGBoost      MAE=${m['mae']:.2f}  RMSE=${m['rmse']:.2f}  R²={m['r2']:.4f}")
        if feat_name == "WithWeather":
            error_by_range(y_test, preds, f"XGBoost {feat_name}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7: Summary table
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 7: Weather Impact Summary")

model_names = ["RidgeCV", "RandomForest"] + (["XGBoost"] if HAS_XGB else [])

print(f"\n  {'Model':<15} {'No Weather':>12} {'With Weather':>14} {'ΔMAE':>8} {'ΔR²':>8} {'Verdict':>12}")
print(f"  {'-'*72}")

rows = []
for model_name in model_names:
    r_no = results[(model_name, "NoWeather")]
    r_w  = results[(model_name, "WithWeather")]
    d_mae = r_no["mae"] - r_w["mae"]
    d_r2  = r_w["r2"]  - r_no["r2"]
    verdict = "✅ helps" if d_mae > 0.05 else ("❌ hurts" if d_mae < -0.05 else "➡ neutral")
    print(f"  {model_name:<15} {r_no['mae']:>12.2f} {r_w['mae']:>14.2f} {d_mae:>+8.2f} {d_r2:>+8.4f} {verdict:>12}")
    rows.append({
        "model": model_name,
        "mae_no_weather":   r_no["mae"],  "r2_no_weather":   r_no["r2"],
        "mae_with_weather": r_w["mae"],   "r2_with_weather": r_w["r2"],
        "delta_mae": d_mae, "delta_r2": d_r2
    })

summary_df = pd.DataFrame(rows)
summary_df.to_csv(os.path.join(OUT, "weather_impact_v2.csv"), index=False)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8: Weather feature importance (Ridge)
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 8: Weather feature importance via permutation (Ridge)")

from sklearn.inspection import permutation_importance

pipe_full = Pipeline([("sc", RobustScaler()),
                      ("m",  RidgeCV(alphas=[0.01,0.1,1,10,100], cv=tscv))])
pipe_full.fit(trainval[ALL_FEATURES], trainval[TARGET])

# Permutation importance on test set — more honest than coefficients
perm = permutation_importance(
    pipe_full, test[ALL_FEATURES], test[TARGET],
    n_repeats=5, random_state=42, scoring="r2"
)

perm_df = pd.DataFrame({
    "feature":    ALL_FEATURES,
    "importance": perm.importances_mean,
    "std":        perm.importances_std
}).sort_values("importance", ascending=False)

print(f"\n  Top 15 features by permutation importance (drop in R²):")
print(perm_df.head(15).to_string(index=False))

print(f"\n  Weather features permutation importance:")
weather_perm = perm_df[perm_df["feature"].isin(WEATHER_COLS)]
print(weather_perm.to_string(index=False))

total_pos  = perm_df[perm_df["importance"] > 0]["importance"].sum()
weather_pos = weather_perm[weather_perm["importance"] > 0]["importance"].sum()
pct = weather_pos / total_pos * 100 if total_pos > 0 else 0
print(f"\n  Weather % of total positive permutation importance: {pct:.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9: Plots
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 9: Plots")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Weather Feature Impact (Correctly Cleaned Dataset)",
             fontsize=13, fontweight="bold")

x     = np.arange(len(model_names))
width = 0.35

# MAE
ax = axes[0]
b1 = ax.bar(x-width/2, [results[(m,"NoWeather")]["mae"]   for m in model_names],
            width, label="No Weather", color="steelblue", alpha=0.85)
b2 = ax.bar(x+width/2, [results[(m,"WithWeather")]["mae"] for m in model_names],
            width, label="With Weather", color="darkorange", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(model_names, rotation=15)
ax.set_ylabel("MAE ($/MWh)"); ax.set_title("MAE — Lower is Better")
ax.legend()
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
            f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

# R²
ax = axes[1]
b1 = ax.bar(x-width/2, [results[(m,"NoWeather")]["r2"]   for m in model_names],
            width, label="No Weather", color="steelblue", alpha=0.85)
b2 = ax.bar(x+width/2, [results[(m,"WithWeather")]["r2"] for m in model_names],
            width, label="With Weather", color="darkorange", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(model_names, rotation=15)
ax.set_ylabel("R²"); ax.set_title("R² — Higher is Better")
ax.legend()
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

# Permutation importance — weather only
ax = axes[2]
wp = weather_perm.sort_values("importance")
colors = ["green" if v > 0 else "red" for v in wp["importance"]]
ax.barh(wp["feature"].str.replace("_IL_avg",""),
        wp["importance"], color=colors, alpha=0.85)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Drop in R² (permutation)")
ax.set_title("Weather Feature Importance\n(permutation, test set)")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "weather_impact_v2.png"), dpi=150)
plt.show()
print(f"  Plot saved → {OUT}/weather_impact_v2.png")

log("COMPLETE")
print("\nFINAL CONCLUSION:")
for row in rows:
    d = row["delta_mae"]
    verdict = "improves" if d > 0.05 else ("hurts" if d < -0.05 else "has negligible effect on")
    print(f"  {row['model']}: weather {verdict} MAE by ${abs(d):.2f}")
print(f"\n  Weather permutation importance: {pct:.1f}% of total positive importance")
print(f"  → Weather {'IS' if pct > 5 else 'is NOT'} a meaningful predictor of Illinois LMP")