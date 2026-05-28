"""
07_naive_baselines.py
=====================
Compare our models against naive baselines to understand if they add value.

Baselines:
  1. Lag-1h      : predict last hour's actual price
  2. DA price    : predict using day-ahead Illinois Hub price
  3. Roll-24h    : predict 24h rolling mean of actual prices
  4. Lag-24h     : predict same hour yesterday

Metrics:
  - MAE, RMSE
  - Directional accuracy (does model get up/down right?)
  - Forecast skill score vs DA baseline (industry standard)
  - MAPE (% error — normalized by actual price)

This runs on the WALK-FORWARD predictions already saved,
so no retraining needed.

Usage:
    python 07_naive_baselines.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json, os, warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE    = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
CLEANED = os.path.join(BASE, "cleaned_extended")
WF_OUT  = os.path.join(BASE, "walk_forward_results")
OUT     = os.path.join(BASE, "baseline_analysis")
os.makedirs(OUT, exist_ok=True)

SEP = "=" * 70
def log(msg): print(f"\n{SEP}\n  {msg}\n{SEP}")


# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
log("LOAD DATA")

# Full extended dataset
df = pd.read_csv(
    os.path.join(CLEANED, "illinois_lmp_extended.csv"),
    index_col=0, parse_dates=True
)

# Walk-forward predictions
preds_df = pd.read_csv(
    os.path.join(WF_OUT, "walk_forward_predictions.csv"),
    index_col=0, parse_dates=True
)

print(f"  Full dataset   : {df.shape}")
print(f"  WF predictions : {preds_df.shape}")
print(f"  WF date range  : {preds_df.index.min().date()} → {preds_df.index.max().date()}")
print(f"  WF columns     : {preds_df.columns.tolist()}")

# Align dataset with walk-forward prediction period
df_wf = df.loc[preds_df.index].copy()
print(f"\n  Aligned dataset: {df_wf.shape}")


# ══════════════════════════════════════════════════════════════════════════════
# BUILD NAIVE BASELINES
# ══════════════════════════════════════════════════════════════════════════════
log("BUILD NAIVE BASELINES")

# All baselines use only information available at prediction time
# (no current-hour leakage)

# 1. Lag-1h: predict last hour's actual price
preds_df["Lag1h"] = df_wf["lmp_act_lag_1h"]

# 2. DA price: use day-ahead Illinois Hub as prediction
preds_df["DA_price"] = df_wf["da_ILLINOIS.HUB"]

# 3. 24h rolling mean (already computed in features)
preds_df["Roll24h"] = df_wf["lmp_act_roll24_mean"]

# 4. Lag-24h: same hour yesterday
preds_df["Lag24h"] = df_wf["lmp_act_lag_24h"]

# Drop rows where any baseline is NaN
preds_df = preds_df.dropna()
y_true   = preds_df["actual"].values

print(f"  After dropping NaN rows: {len(preds_df):,}")
print(f"\n  All columns: {preds_df.columns.tolist()}")
print(f"\n  Actual LMP stats:")
print(pd.Series(y_true).describe(percentiles=[.05,.25,.5,.75,.95]).round(2))


# ══════════════════════════════════════════════════════════════════════════════
# METRICS HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def mape(y_true, y_pred, min_price=5.0):
    """MAPE — exclude near-zero prices to avoid division issues."""
    mask = np.abs(y_true) >= min_price
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def directional_accuracy(y_true, y_pred, y_prev):
    """
    What % of the time does the model correctly predict
    whether price goes up or down vs previous hour?
    """
    actual_dir = np.sign(y_true - y_prev)
    pred_dir   = np.sign(y_pred - y_prev)
    # Exclude flat movements
    mask = actual_dir != 0
    return (actual_dir[mask] == pred_dir[mask]).mean() * 100

def skill_score(mae_model, mae_reference):
    """
    Forecast skill score vs reference baseline.
    > 0: model beats reference
    = 0: same as reference
    < 0: model worse than reference
    """
    return (1 - mae_model / mae_reference) * 100

def full_metrics(y_true, y_pred, y_prev, model_name, reference_mae=None):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
    r2    = r2_score(y_true, y_pred)
    mp    = mape(y_true, y_pred)
    da    = directional_accuracy(y_true, y_pred, y_prev)
    skill = skill_score(mae, reference_mae) if reference_mae else None

    return {
        "model": model_name,
        "mae": mae, "rmse": rmse, "r2": r2,
        "mape": mp, "dir_acc": da,
        "skill_vs_DA": skill
    }

def error_by_range(y_true, y_pred, model_name):
    ranges = [
        (None,  30,  "Normal (<$30)"),
        (30,    60,  "Elevated ($30-60)"),
        (60,   150,  "High ($60-150)"),
        (150,  None, "Spike (>$150)"),
    ]
    print(f"\n  {model_name} — by price range:")
    print(f"  {'Range':<20} {'N':>7} {'MAE':>8} {'MAPE%':>8} {'DirAcc%':>9}")
    print(f"  {'-'*57}")
    for lo, hi, name in ranges:
        mask = (y_true >= (lo or -np.inf)) & (y_true < (hi or np.inf))
        n = mask.sum()
        if n < 5: continue
        m   = mean_absolute_error(y_true[mask], y_pred[mask])
        mp  = mape(y_true[mask], y_pred[mask])
        # Directional accuracy needs prev hour
        y_prev_range = preds_df["Lag1h"].values[mask]
        da = directional_accuracy(y_true[mask], y_pred[mask], y_prev_range)
        print(f"  {name:<20} {n:>7,} {m:>8.2f} {mp:>8.1f} {da:>9.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE ALL METRICS
# ══════════════════════════════════════════════════════════════════════════════
log("COMPUTE METRICS — ALL MODELS AND BASELINES")

y_prev = preds_df["Lag1h"].values  # previous hour actual price

# DA price is our reference baseline (what a market participant uses by default)
da_mae = mean_absolute_error(y_true, preds_df["DA_price"].values)
print(f"  Reference baseline (DA price) MAE: ${da_mae:.2f}")

all_metrics = []

# Baselines
for col, name in [
    ("Lag1h",    "Lag-1h baseline"),
    ("DA_price", "DA price baseline"),
    ("Roll24h",  "Roll-24h baseline"),
    ("Lag24h",   "Lag-24h baseline"),
]:
    m = full_metrics(y_true, preds_df[col].values, y_prev, name, da_mae)
    all_metrics.append(m)

# Our models
for col in ["RidgeCV", "RandomForest", "XGBoost"]:
    if col in preds_df.columns:
        m = full_metrics(y_true, preds_df[col].values, y_prev, col, da_mae)
        all_metrics.append(m)

# Print summary table
metrics_df = pd.DataFrame(all_metrics).set_index("model")
metrics_df = metrics_df.sort_values("mae")

print(f"\n  {'Model':<25} {'MAE':>7} {'RMSE':>8} {'R²':>7} {'MAPE%':>7} {'DirAcc%':>9} {'Skill%':>8}")
print(f"  {'-'*75}")
for model, row in metrics_df.iterrows():
    skill_str = f"{row['skill_vs_DA']:>+7.1f}%" if not pd.isna(row['skill_vs_DA']) else "    ref"
    print(f"  {model:<25} {row['mae']:>7.2f} {row['rmse']:>8.2f} "
          f"{row['r2']:>7.3f} {row['mape']:>7.1f} {row['dir_acc']:>9.1f}% {skill_str}")


# ══════════════════════════════════════════════════════════════════════════════
# PRICE RANGE BREAKDOWN FOR KEY MODELS
# ══════════════════════════════════════════════════════════════════════════════
log("PRICE RANGE BREAKDOWN")

for col in ["DA_price", "Lag1h", "RidgeCV", "RandomForest"]:
    if col in preds_df.columns:
        error_by_range(y_true, preds_df[col].values, col)


# ══════════════════════════════════════════════════════════════════════════════
# YEAR-BY-YEAR SKILL SCORE
# ══════════════════════════════════════════════════════════════════════════════
log("YEAR-BY-YEAR SKILL SCORE vs DA BASELINE")

pred_years = sorted(preds_df.index.year.unique())
print(f"\n  {'Year':<6} {'DA MAE':>8} {'Ridge MAE':>10} {'RF MAE':>8} "
      f"{'Ridge Skill%':>13} {'RF Skill%':>10}")
print(f"  {'-'*60}")

yearly_skill = []
for yr in pred_years:
    mask = preds_df.index.year == yr
    yt   = y_true[mask]
    if len(yt) < 10: continue

    da_m     = mean_absolute_error(yt, preds_df.loc[mask, "DA_price"].values)
    ridge_m  = mean_absolute_error(yt, preds_df.loc[mask, "RidgeCV"].values)
    rf_m     = mean_absolute_error(yt, preds_df.loc[mask, "RandomForest"].values) if "RandomForest" in preds_df else None

    ridge_sk = skill_score(ridge_m, da_m)
    rf_sk    = skill_score(rf_m, da_m) if rf_m else None

    rf_str   = f"{rf_m:>8.2f}" if rf_m else "      -"
    rf_sk_str = f"{rf_sk:>+9.1f}%" if rf_sk else "         -"

    print(f"  {yr:<6} {da_m:>8.2f} {ridge_m:>10.2f} {rf_str} "
          f"{ridge_sk:>+12.1f}% {rf_sk_str}")
    yearly_skill.append({
        "year": yr, "da_mae": da_m,
        "ridge_mae": ridge_m, "ridge_skill": ridge_sk,
        "rf_mae": rf_m, "rf_skill": rf_sk
    })

skill_df = pd.DataFrame(yearly_skill)
avg_ridge_skill = skill_df["ridge_skill"].mean()
avg_rf_skill    = skill_df["rf_skill"].mean()
print(f"\n  Average Ridge skill vs DA : {avg_ridge_skill:+.1f}%")
print(f"  Average RF    skill vs DA : {avg_rf_skill:+.1f}%")
print(f"\n  Positive skill = model beats DA price as baseline")
print(f"  Negative skill = DA price is actually better")


# ══════════════════════════════════════════════════════════════════════════════
# DIRECTIONAL ACCURACY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
log("DIRECTIONAL ACCURACY ANALYSIS")

print(f"\n  Directional accuracy = % of hours model correctly predicts")
print(f"  whether price goes UP or DOWN vs previous hour.")
print(f"  Random guessing = 50%. Useful threshold ≈ 55%+\n")

for col, name in [
    ("DA_price",     "DA price baseline"),
    ("Lag1h",        "Lag-1h baseline"),
    ("RidgeCV",      "RidgeCV"),
    ("RandomForest", "RandomForest"),
]:
    if col not in preds_df.columns: continue
    da = directional_accuracy(y_true, preds_df[col].values, y_prev)
    useful = "✅ useful" if da >= 55 else ("⚠ marginal" if da >= 52 else "❌ poor")
    print(f"  {name:<25}: {da:.1f}%  {useful}")


# ══════════════════════════════════════════════════════════════════════════════
# CONCLUSION
# ══════════════════════════════════════════════════════════════════════════════
log("CONCLUSION")

print(f"\n  DA price baseline MAE    : ${da_mae:.2f}")
print(f"  Ridge average MAE        : ${metrics_df.loc['RidgeCV','mae']:.2f}")
print(f"  RF average MAE           : ${metrics_df.loc['RandomForest','mae']:.2f}")
print(f"\n  Ridge skill vs DA        : {avg_ridge_skill:+.1f}%")
print(f"  RF skill vs DA           : {avg_rf_skill:+.1f}%")

if avg_ridge_skill > 0:
    print(f"\n  ✅ Ridge BEATS DA baseline on average")
else:
    print(f"\n  ❌ Ridge DOES NOT beat DA baseline on average")

if avg_rf_skill > 0:
    print(f"  ✅ RandomForest BEATS DA baseline on average")
else:
    print(f"  ❌ RandomForest DOES NOT beat DA baseline on average")

print(f"\n  Key missing features that could improve performance:")
print(f"  1. Natural gas (Henry Hub) spot prices")
print(f"  2. Wind generation forecast (MISO publishes this)")
print(f"  3. Renewable penetration % (solar + wind / total load)")


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════
log("PLOTS")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Naive Baseline Comparison — Illinois LMP Forecasting",
             fontsize=13, fontweight="bold")

# ── Plot 1: MAE comparison ──
ax = axes[0, 0]
models_plot = metrics_df.index.tolist()
maes        = metrics_df["mae"].values
colors      = ["gray" if "baseline" in m else "steelblue" for m in models_plot]
bars = ax.barh(models_plot, maes, color=colors, edgecolor="black", alpha=0.8)
ax.axvline(da_mae, color="red", lw=1.5, ls="--", label=f"DA baseline ${da_mae:.2f}")
ax.set_xlabel("MAE ($/MWh)")
ax.set_title("MAE — All Models vs Baselines")
ax.legend(fontsize=8)
for bar, v in zip(bars, maes):
    ax.text(v+0.1, bar.get_y()+bar.get_height()/2,
            f"${v:.2f}", va="center", fontsize=8)

# ── Plot 2: Skill score by year ──
ax = axes[0, 1]
x = np.arange(len(skill_df))
ax.bar(x-0.2, skill_df["ridge_skill"], 0.4,
       label="Ridge", color="steelblue", alpha=0.8)
ax.bar(x+0.2, skill_df["rf_skill"], 0.4,
       label="RandomForest", color="darkorange", alpha=0.8)
ax.axhline(0, color="red", lw=1.5, ls="--", label="DA baseline (0%)")
ax.set_xticks(x); ax.set_xticklabels(skill_df["year"].astype(int), rotation=30)
ax.set_ylabel("Skill Score (%)")
ax.set_title("Forecast Skill vs DA Baseline by Year\n(+ve = beats DA, -ve = worse than DA)")
ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

# ── Plot 3: MAPE comparison ──
ax = axes[1, 0]
mapes = metrics_df["mape"].values
bars  = ax.barh(models_plot, mapes,
                color=["gray" if "baseline" in m else "steelblue" for m in models_plot],
                edgecolor="black", alpha=0.8)
ax.set_xlabel("MAPE (%)")
ax.set_title("MAPE — Mean Absolute Percentage Error")
for bar, v in zip(bars, mapes):
    ax.text(v+0.1, bar.get_y()+bar.get_height()/2,
            f"{v:.1f}%", va="center", fontsize=8)

# ── Plot 4: Directional accuracy ──
ax = axes[1, 1]
da_accs = metrics_df["dir_acc"].values
bars    = ax.barh(models_plot, da_accs,
                  color=["gray" if "baseline" in m else "steelblue" for m in models_plot],
                  edgecolor="black", alpha=0.8)
ax.axvline(50, color="red", lw=1.5, ls="--", label="Random (50%)")
ax.axvline(55, color="orange", lw=1, ls="--", label="Useful threshold (55%)")
ax.set_xlabel("Directional Accuracy (%)")
ax.set_title("Directional Accuracy\n(% correct up/down prediction)")
ax.legend(fontsize=8)
for bar, v in zip(bars, da_accs):
    ax.text(v+0.1, bar.get_y()+bar.get_height()/2,
            f"{v:.1f}%", va="center", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "baseline_comparison.png"), dpi=150)
plt.show()
print(f"  Plot saved → {OUT}/baseline_comparison.png")

# Save metrics
metrics_df.to_csv(os.path.join(OUT, "all_metrics.csv"))
skill_df.to_csv(os.path.join(OUT,   "skill_scores.csv"), index=False)
print(f"  Metrics saved → {OUT}/")

log("BASELINE ANALYSIS COMPLETE")