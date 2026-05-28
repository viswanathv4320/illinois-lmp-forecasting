"""
06_walk_forward_validation.py
==============================
Proper walk-forward validation for Illinois LMP forecasting.

Strategy: Expanding window, retrain annually.
  - Train on all data up to year Y
  - Predict year Y+1
  - Retrain on all data up to year Y+1
  - Predict year Y+2
  - ... and so on

This correctly handles non-stationarity in energy prices caused by:
  - Fuel price shifts
  - Renewable energy penetration
  - Government policy changes (IRA 2022, etc.)
  - Post-COVID demand recovery

Models: RidgeCV, RandomForest (best performers from baseline)

Usage:
    python 06_walk_forward_validation.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import json, os, warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import RidgeCV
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
BASE    = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
CLEANED = os.path.join(BASE, "cleaned_extended")
OUT     = os.path.join(BASE, "walk_forward_results")
os.makedirs(OUT, exist_ok=True)

SEP = "=" * 70
def log(msg): print(f"\n{SEP}\n  {msg}\n{SEP}")


# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
log("LOAD EXTENDED DATASET")

df = pd.read_csv(
    os.path.join(CLEANED, "illinois_lmp_extended.csv"),
    index_col=0, parse_dates=True
)

with open(os.path.join(CLEANED, "dataset_meta.json")) as f:
    meta = json.load(f)

TARGET = meta["target_col"]
FEATS  = [c for c in meta["feature_cols"]
          if c not in ["spike", "act_ILLINOIS.HUB"]]

print(f"  Shape      : {df.shape}")
print(f"  Date range : {df.index.min().date()} → {df.index.max().date()}")
print(f"  Features   : {len(FEATS)}")
print(f"  Years      : {sorted(df.index.year.unique())}")


# ══════════════════════════════════════════════════════════════════════════════
# WALK-FORWARD SETUP
# ══════════════════════════════════════════════════════════════════════════════
log("WALK-FORWARD SETUP")

# Prediction years — need at least 2 full years of training before first prediction
# First full year in dataset: 2018
# So first prediction year: 2020 (train on 2017-2019)
all_years  = sorted(df.index.year.unique())
pred_years = [y for y in all_years if y >= 2020]

print(f"  All years       : {all_years}")
print(f"  Prediction years: {pred_years}")
print(f"  Strategy        : Expanding window — train on all years before pred year")
print(f"  Example         : Predict 2020 → train on 2017-2019")
print(f"                    Predict 2021 → train on 2017-2020")
print(f"                    ...")


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    return {"mae": mae, "rmse": rmse, "r2": r2}

def error_by_range(y_true, y_pred):
    ranges = [
        (None,  30,  "Normal (<$30)"),
        (30,    60,  "Elevated ($30-60)"),
        (60,   150,  "High ($60-150)"),
        (150,  None, "Spike (>$150)"),
    ]
    results = {}
    for lo, hi, name in ranges:
        mask = (y_true >= (lo or -np.inf)) & (y_true < (hi or np.inf))
        n = mask.sum()
        if n < 5:
            results[name] = {"n": n, "mae": np.nan, "r2": np.nan}
            continue
        mae = mean_absolute_error(y_true[mask], y_pred[mask])
        r2  = r2_score(y_true[mask], y_pred[mask]) if n > 1 else np.nan
        results[name] = {"n": n, "mae": mae, "r2": r2}
    return results

def train_ridge(X_train, y_train):
    tscv = TimeSeriesSplit(n_splits=5)
    pipe = Pipeline([
        ("sc", RobustScaler()),
        ("m",  RidgeCV(alphas=[0.01, 0.1, 1, 10, 100], cv=tscv))
    ])
    pipe.fit(X_train, y_train)
    return pipe

def train_rf(X_train, y_train, X_val, y_val):
    best_mae, best_params = float("inf"), {}
    for n_est in [100, 300]:
        for max_d in [10, 20]:
            rf = RandomForestRegressor(
                n_estimators=n_est, max_depth=max_d,
                min_samples_leaf=5, n_jobs=-1, random_state=42
            )
            rf.fit(X_train, y_train)
            vmae = mean_absolute_error(y_val, rf.predict(X_val))
            if vmae < best_mae:
                best_mae = vmae
                best_params = {"n_estimators": n_est, "max_depth": max_d}
    rf_final = RandomForestRegressor(
        **best_params, min_samples_leaf=5, n_jobs=-1, random_state=42
    )
    rf_final.fit(X_train, y_train)
    return rf_final

def train_xgb(X_train, y_train, X_val, y_val):
    scaler = RobustScaler()
    Xtr_s  = scaler.fit_transform(X_train)
    Xv_s   = scaler.transform(X_val)

    best_mae, best_params = float("inf"), {}
    for lr in [0.05, 0.1]:
        for md in [4, 6]:
            m = xgb.XGBRegressor(
                n_estimators=300, max_depth=md, learning_rate=lr,
                subsample=0.8, random_state=42, verbosity=0, n_jobs=-1
            )
            m.fit(Xtr_s, y_train, eval_set=[(Xv_s, y_val)], verbose=False)
            vmae = mean_absolute_error(y_val, m.predict(Xv_s))
            if vmae < best_mae:
                best_mae = vmae
                best_params = {"max_depth": md, "learning_rate": lr}

    m_final = xgb.XGBRegressor(
        n_estimators=300, subsample=0.8,
        random_state=42, verbosity=0, n_jobs=-1, **best_params
    )
    m_final.fit(Xtr_s, y_train)
    return m_final, scaler


# ══════════════════════════════════════════════════════════════════════════════
# WALK-FORWARD LOOP
# ══════════════════════════════════════════════════════════════════════════════
log("WALK-FORWARD VALIDATION")

# Store results per year per model
results_by_year = {
    "RidgeCV":      [],
    "RandomForest": [],
}
if HAS_XGB:
    results_by_year["XGBoost"] = []

# Store all predictions for plotting
all_actual = []
all_preds  = {m: [] for m in results_by_year}

for pred_year in pred_years:
    print(f"\n  ── Predicting {pred_year} ──")

    # Train on all data BEFORE pred_year
    train_mask = df.index.year < pred_year
    test_mask  = df.index.year == pred_year

    df_train = df[train_mask]
    df_test  = df[test_mask]

    if len(df_test) == 0:
        print(f"    No test data for {pred_year}, skipping")
        continue

    # Use last 6 months of training as val for hyperparameter tuning
    val_cutoff = df_train.index.max() - pd.DateOffset(months=6)
    df_val     = df_train[df_train.index >= val_cutoff]
    df_tr      = df_train[df_train.index <  val_cutoff]

    X_tr   = df_tr[FEATS];    y_tr  = df_tr[TARGET]
    X_val  = df_val[FEATS];   y_val = df_val[TARGET]
    X_te   = df_test[FEATS];  y_te  = df_test[TARGET]

    print(f"    Train: {len(df_train):,} rows ({df_train.index.min().year}–{df_train.index.max().year})")
    print(f"    Val  : {len(df_val):,} rows (last 6 months of train)")
    print(f"    Test : {len(df_test):,} rows ({pred_year})")

    y_te_vals = y_te.values
    all_actual.extend(list(zip(df_test.index, y_te_vals)))

    # ── RidgeCV ──
    ridge = train_ridge(df_train[FEATS], df_train[TARGET])
    preds_ridge = ridge.predict(X_te)
    m_ridge = compute_metrics(y_te_vals, preds_ridge)
    ranges_ridge = error_by_range(y_te_vals, preds_ridge)
    results_by_year["RidgeCV"].append({
        "year": pred_year, **m_ridge, "ranges": ranges_ridge,
        "n_train": len(df_train)
    })
    all_preds["RidgeCV"].extend(list(zip(df_test.index, preds_ridge)))
    print(f"    Ridge  : MAE=${m_ridge['mae']:.2f}  RMSE=${m_ridge['rmse']:.2f}  R²={m_ridge['r2']:.3f}")

    # ── RandomForest ──
    rf = train_rf(X_tr, y_tr, X_val, y_val)
    preds_rf = rf.predict(X_te)
    m_rf = compute_metrics(y_te_vals, preds_rf)
    ranges_rf = error_by_range(y_te_vals, preds_rf)
    results_by_year["RandomForest"].append({
        "year": pred_year, **m_rf, "ranges": ranges_rf,
        "n_train": len(df_train)
    })
    all_preds["RandomForest"].extend(list(zip(df_test.index, preds_rf)))
    print(f"    RF     : MAE=${m_rf['mae']:.2f}  RMSE=${m_rf['rmse']:.2f}  R²={m_rf['r2']:.3f}")

    # ── XGBoost ──
    if HAS_XGB:
        xgb_model, xgb_scaler = train_xgb(X_tr, y_tr, X_val, y_val)
        Xte_s = xgb_scaler.transform(X_te)
        preds_xgb = xgb_model.predict(Xte_s)
        m_xgb = compute_metrics(y_te_vals, preds_xgb)
        ranges_xgb = error_by_range(y_te_vals, preds_xgb)
        results_by_year["XGBoost"].append({
            "year": pred_year, **m_xgb, "ranges": ranges_xgb,
            "n_train": len(df_train)
        })
        all_preds["XGBoost"].extend(list(zip(df_test.index, preds_xgb)))
        print(f"    XGBoost: MAE=${m_xgb['mae']:.2f}  RMSE=${m_xgb['rmse']:.2f}  R²={m_xgb['r2']:.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# AGGREGATE RESULTS
# ══════════════════════════════════════════════════════════════════════════════
log("AGGREGATE RESULTS")

print(f"\n  {'Year':<6} {'Ridge MAE':>10} {'RF MAE':>10} {'XGB MAE':>10}  {'Ridge R²':>10} {'RF R²':>10}")
print(f"  {'-'*60}")

for i, pred_year in enumerate(pred_years):
    r_ridge = results_by_year["RidgeCV"][i]
    r_rf    = results_by_year["RandomForest"][i]
    xgb_str = f"{results_by_year['XGBoost'][i]['mae']:>10.2f}" if HAS_XGB else ""
    print(f"  {pred_year:<6} {r_ridge['mae']:>10.2f} {r_rf['mae']:>10.2f} {xgb_str}  "
          f"{r_ridge['r2']:>10.3f} {r_rf['r2']:>10.3f}")

# Overall averages
print(f"\n  {'AVERAGE':<6}", end="")
for model_name in results_by_year:
    maes = [r["mae"] for r in results_by_year[model_name]]
    r2s  = [r["r2"]  for r in results_by_year[model_name]]
    print(f"  {np.mean(maes):.2f} (±{np.std(maes):.2f})", end="")
print()

# Price range breakdown averaged across years
log("PRICE-RANGE BREAKDOWN (averaged across prediction years)")

range_names = ["Normal (<$30)", "Elevated ($30-60)", "High ($60-150)", "Spike (>$150)"]
for model_name in results_by_year:
    print(f"\n  {model_name}:")
    print(f"  {'Range':<20} {'Avg MAE':>10} {'Avg R²':>10} {'N (total)':>12}")
    print(f"  {'-'*55}")
    for rname in range_names:
        maes = [r["ranges"][rname]["mae"] for r in results_by_year[model_name]
                if not np.isnan(r["ranges"][rname]["mae"])]
        r2s  = [r["ranges"][rname]["r2"]  for r in results_by_year[model_name]
                if not np.isnan(r["ranges"][rname]["r2"])]
        ns   = [r["ranges"][rname]["n"]   for r in results_by_year[model_name]]
        print(f"  {rname:<20} {np.mean(maes):>10.2f} {np.mean(r2s):>10.3f} {sum(ns):>12,}")


# ══════════════════════════════════════════════════════════════════════════════
# YEAR-OVER-YEAR DRIFT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
log("YEAR-OVER-YEAR DRIFT ANALYSIS")

print(f"\n  This shows how model performance changes year by year.")
print(f"  Increasing MAE = model struggling with new market regime.")
print(f"  Decreasing MAE = model benefiting from more training data.\n")

for model_name in ["RidgeCV", "RandomForest"]:
    print(f"  {model_name}:")
    prev_mae = None
    for r in results_by_year[model_name]:
        drift = ""
        if prev_mae is not None:
            delta = r['mae'] - prev_mae
            drift = f"  Δ={delta:+.2f}"
        print(f"    {r['year']}: MAE=${r['mae']:.2f}  R²={r['r2']:.3f}  "
              f"train_n={r['n_train']:,}{drift}")
        prev_mae = r['mae']
    print()


# ══════════════════════════════════════════════════════════════════════════════
# SAVE RESULTS
# ══════════════════════════════════════════════════════════════════════════════
log("SAVE RESULTS")

# Save year-by-year results
rows = []
for model_name in results_by_year:
    for r in results_by_year[model_name]:
        row = {"model": model_name, "year": r["year"],
               "mae": r["mae"], "rmse": r["rmse"], "r2": r["r2"],
               "n_train": r["n_train"]}
        for rname in range_names:
            row[f"mae_{rname}"] = r["ranges"][rname]["mae"]
            row[f"r2_{rname}"]  = r["ranges"][rname]["r2"]
        rows.append(row)

results_df = pd.DataFrame(rows)
results_df.to_csv(os.path.join(OUT, "walk_forward_results.csv"), index=False)

# Save all predictions as time series
ts_actual = pd.Series(
    dict(all_actual), name="actual"
).sort_index()

ts_preds = {}
for model_name in results_by_year:
    ts_preds[model_name] = pd.Series(
        dict(all_preds[model_name]), name=model_name
    ).sort_index()

pred_df = pd.DataFrame({"actual": ts_actual, **ts_preds})
pred_df.to_csv(os.path.join(OUT, "walk_forward_predictions.csv"))
print(f"  Saved results to {OUT}/")


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════
log("PLOTS")

fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(3, 2, figure=fig)
fig.suptitle("Walk-Forward Validation — Illinois LMP Forecasting\n"
             "(Expanding Window, Annual Retraining)",
             fontsize=13, fontweight="bold")

colors = {"RidgeCV": "steelblue", "RandomForest": "darkorange",
          "XGBoost": "green"}

# ── Plot 1: MAE by year ──
ax = fig.add_subplot(gs[0, 0])
for model_name in results_by_year:
    years = [r["year"] for r in results_by_year[model_name]]
    maes  = [r["mae"]  for r in results_by_year[model_name]]
    ax.plot(years, maes, marker="o", label=model_name,
            color=colors.get(model_name, "gray"), lw=2)
ax.set_title("MAE by Prediction Year")
ax.set_xlabel("Year"); ax.set_ylabel("MAE ($/MWh)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# ── Plot 2: R² by year ──
ax = fig.add_subplot(gs[0, 1])
for model_name in results_by_year:
    years = [r["year"] for r in results_by_year[model_name]]
    r2s   = [r["r2"]   for r in results_by_year[model_name]]
    ax.plot(years, r2s, marker="o", label=model_name,
            color=colors.get(model_name, "gray"), lw=2)
ax.axhline(0, color="red", lw=0.8, ls="--", label="R²=0 (predicting mean)")
ax.set_title("R² by Prediction Year")
ax.set_xlabel("Year"); ax.set_ylabel("R²")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# ── Plot 3: MAE by price range (Ridge) ──
ax = fig.add_subplot(gs[1, 0])
x = np.arange(len(pred_years))
width = 0.2
for i, rname in enumerate(range_names):
    maes = [r["ranges"][rname]["mae"] for r in results_by_year["RidgeCV"]]
    ax.bar(x + i*width, maes, width, label=rname, alpha=0.8)
ax.set_xticks(x + width*1.5)
ax.set_xticklabels(pred_years, rotation=30)
ax.set_title("Ridge — MAE by Price Range per Year")
ax.set_ylabel("MAE ($/MWh)"); ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="y")

# ── Plot 4: MAE by price range (RF) ──
ax = fig.add_subplot(gs[1, 1])
for i, rname in enumerate(range_names):
    maes = [r["ranges"][rname]["mae"] for r in results_by_year["RandomForest"]]
    ax.bar(x + i*width, maes, width, label=rname, alpha=0.8)
ax.set_xticks(x + width*1.5)
ax.set_xticklabels(pred_years, rotation=30)
ax.set_title("RandomForest — MAE by Price Range per Year")
ax.set_ylabel("MAE ($/MWh)"); ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="y")

# ── Plot 5: Actual vs Predicted time series (Ridge) ──
ax = fig.add_subplot(gs[2, :])
ax.plot(pred_df.index, pred_df["actual"],
        lw=0.5, color="black", label="Actual", alpha=0.8)
ax.plot(pred_df.index, pred_df["RidgeCV"],
        lw=0.5, color="steelblue", label="Ridge", alpha=0.7)
if "RandomForest" in pred_df.columns:
    ax.plot(pred_df.index, pred_df["RandomForest"],
            lw=0.5, color="darkorange", label="RandomForest", alpha=0.7)
ax.set_title("Actual vs Predicted — Full Walk-Forward Period")
ax.set_ylabel("$/MWh"); ax.legend(fontsize=8)
ax.set_ylim(-50, 500)   # clip for readability

# Add vertical lines for each prediction year
for yr in pred_years:
    ax.axvline(pd.Timestamp(f"{yr}-01-01"), color="gray",
               lw=0.5, ls="--", alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "walk_forward_validation.png"), dpi=150)
plt.show()
print(f"  Plot saved → {OUT}/walk_forward_validation.png")

log("WALK-FORWARD VALIDATION COMPLETE")

# Final summary
print("\nFINAL SUMMARY — Average across all prediction years:")
print(f"{'Model':<15} {'Avg MAE':>10} {'Std MAE':>10} {'Avg R²':>10}")
print("-" * 50)
for model_name in results_by_year:
    maes = [r["mae"] for r in results_by_year[model_name]]
    r2s  = [r["r2"]  for r in results_by_year[model_name]]
    print(f"{model_name:<15} {np.mean(maes):>10.2f} {np.std(maes):>10.2f} {np.mean(r2s):>10.3f}")

print("\nKey insight:")
print("  Year-by-year MAE trend shows how model handles market regime changes.")
print("  This is the correct evaluation for non-stationary energy price data.")