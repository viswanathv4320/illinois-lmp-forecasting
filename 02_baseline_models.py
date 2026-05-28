"""
02_baseline_models.py
=====================
Baseline ML models for Illinois LMP forecasting.

Models:
  1. RidgeCV         — tuned alpha via TimeSeriesSplit (fixes hardcoded alpha=1.0)
  2. ElasticNet      — L1+L2, handles collinear hub features
  3. Random Forest   — nonlinear, built-in feature importance
  4. XGBoost         — gradient boosting, industry standard for tabular
  5. LightGBM        — faster gradient boosting, handles large datasets well

All models:
  - Use the SAME 70/15/15 split from 01_data_cleaning.py
  - Tuned on val set, final metrics reported on test set
  - Error analysis by price range (normal / elevated / spike)
  - Feature importance comparison across models

Spike classifier:
  - Logistic Regression  (fixed: threshold tuned on val, reported on test)
  - XGBoost Classifier

Usage:
    python 02_baseline_models.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import json, os, time, warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import RidgeCV, ElasticNetCV, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    roc_auc_score, average_precision_score,
    precision_recall_curve, classification_report, confusion_matrix
)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠ XGBoost not installed. Run: pip install xgboost")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("⚠ LightGBM not installed. Run: pip install lightgbm")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE    = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
CLEANED = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction/cleaned_extended"
OUT     = os.path.join(BASE, "model_results")
os.makedirs(OUT, exist_ok=True)

SEP = "=" * 70
def log(msg): print(f"\n{SEP}\n  {msg}\n{SEP}")


# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
log("LOAD CLEANED DATA")

train = pd.read_csv(os.path.join(CLEANED, "train.csv"), index_col=0, parse_dates=True)
val   = pd.read_csv(os.path.join(CLEANED, "val.csv"),   index_col=0, parse_dates=True)
test  = pd.read_csv(os.path.join(CLEANED, "test.csv"),  index_col=0, parse_dates=True)

with open(os.path.join(CLEANED, "dataset_meta.json")) as f:
    meta = json.load(f)

TARGET        = meta["target_col"]
FEATURE_COLS  = meta["feature_cols"]
SPIKE_THRESH  = meta["spike_threshold"]

# Remove spike column from features if present
FEATURE_COLS = [c for c in FEATURE_COLS if c != "spike"]

print(f"  Train : {len(train):,} rows  {train.index.min().date()} → {train.index.max().date()}")
print(f"  Val   : {len(val):,} rows   {val.index.min().date()} → {val.index.max().date()}")
print(f"  Test  : {len(test):,} rows   {test.index.min().date()} → {test.index.max().date()}")
print(f"  Features : {len(FEATURE_COLS)}")
print(f"  Spike threshold (train 90th pct) : ${SPIKE_THRESH:.2f}")

X_train = train[FEATURE_COLS]
y_train = train[TARGET]
X_val   = val[FEATURE_COLS]
y_val   = val[TARGET]
X_test  = test[FEATURE_COLS]
y_test  = test[TARGET]

# Combined train+val for final fit before test evaluation
X_trainval = pd.concat([X_train, X_val])
y_trainval = pd.concat([y_train, y_val])


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    if label:
        print(f"  {label:<25} MAE=${mae:.2f}  RMSE=${rmse:.2f}  R²={r2:.4f}")
    return {"mae": mae, "rmse": rmse, "r2": r2}


def error_by_price_range(y_true, y_pred, model_name):
    """Break down MAE and R² by price range."""
    ranges = [
        (None,  30,  "Normal    (<$30)"),
        (30,    60,  "Elevated  ($30-60)"),
        (60,    150, "High      ($60-150)"),
        (150,  None, "Spike     (>$150)"),
    ]
    print(f"\n  Price-range breakdown — {model_name}:")
    print(f"  {'Range':<22} {'N':>7} {'MAE':>8} {'R²':>8}")
    print(f"  {'-'*50}")
    results = []
    for lo, hi, label in ranges:
        if lo is None:
            mask = y_true < hi
        elif hi is None:
            mask = y_true >= lo
        else:
            mask = (y_true >= lo) & (y_true < hi)
        n = mask.sum()
        if n < 10:
            continue
        mae = mean_absolute_error(y_true[mask], y_pred[mask])
        r2  = r2_score(y_true[mask], y_pred[mask]) if n > 1 else float("nan")
        print(f"  {label:<22} {n:>7,} {mae:>8.2f} {r2:>8.3f}")
        results.append({"range": label, "n": n, "mae": mae, "r2": r2})
    return results


def save_feature_importance(names, importances, model_name, top_n=15):
    fi = pd.Series(importances, index=names).abs().sort_values(ascending=False)
    fi_top = fi.head(top_n)
    fig, ax = plt.subplots(figsize=(8, 5))
    fi_top.iloc[::-1].plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Feature Importance — {model_name} (Top {top_n})")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    fname = os.path.join(OUT, f"fi_{model_name.replace(' ', '_')}.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    return fi


# Store all results
all_results = {}
all_preds   = {}


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1: RidgeCV with TimeSeriesSplit
# ══════════════════════════════════════════════════════════════════════════════
log("MODEL 1: RidgeCV (TimeSeriesSplit alpha tuning)")

alphas = [0.01, 0.1, 1, 10, 50, 100, 500, 1000]
tscv   = TimeSeriesSplit(n_splits=5)

ridge_pipe = Pipeline([
    ("scaler", RobustScaler()),
    ("ridge",  RidgeCV(alphas=alphas, cv=tscv))
])

t0 = time.time()
ridge_pipe.fit(X_train, y_train)
print(f"  Best alpha : {ridge_pipe['ridge'].alpha_}")
print(f"  Fit time   : {time.time()-t0:.1f}s")

# Val metrics (for comparison)
val_pred_ridge = ridge_pipe.predict(X_val)
metrics(y_val, val_pred_ridge, "Ridge (val)")

# Refit on train+val, evaluate on test
ridge_pipe.fit(X_trainval, y_trainval)
test_pred_ridge = ridge_pipe.predict(X_test)
m = metrics(y_test, test_pred_ridge, "Ridge (test)")
all_results["RidgeCV"] = m
all_preds["RidgeCV"]   = test_pred_ridge

error_by_price_range(y_test, test_pred_ridge, "RidgeCV")

# Feature importance
coefs = ridge_pipe["ridge"].coef_
fi_ridge = save_feature_importance(FEATURE_COLS, coefs, "RidgeCV")
print(f"\n  Top 10 features (Ridge coefficients):")
print(fi_ridge.head(10).round(3).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2: ElasticNetCV
# ══════════════════════════════════════════════════════════════════════════════
log("MODEL 2: ElasticNetCV (L1+L2)")

enet_pipe = Pipeline([
    ("scaler", RobustScaler()),
    ("enet",   ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
        alphas=[0.001, 0.01, 0.1, 1.0],
        cv=tscv,
        max_iter=5000,
        random_state=42
    ))
])

t0 = time.time()
enet_pipe.fit(X_train, y_train)
print(f"  Best alpha   : {enet_pipe['enet'].alpha_:.4f}")
print(f"  Best l1_ratio: {enet_pipe['enet'].l1_ratio_:.2f}")
print(f"  Fit time     : {time.time()-t0:.1f}s")

val_pred_enet = enet_pipe.predict(X_val)
metrics(y_val, val_pred_enet, "ElasticNet (val)")

enet_pipe.fit(X_trainval, y_trainval)
test_pred_enet = enet_pipe.predict(X_test)
m = metrics(y_test, test_pred_enet, "ElasticNet (test)")
all_results["ElasticNet"] = m
all_preds["ElasticNet"]   = test_pred_enet

error_by_price_range(y_test, test_pred_enet, "ElasticNet")

coefs_enet = enet_pipe["enet"].coef_
fi_enet = save_feature_importance(FEATURE_COLS, coefs_enet, "ElasticNet")
n_zero = (coefs_enet == 0).sum()
print(f"\n  Features zeroed out by L1 : {n_zero}/{len(FEATURE_COLS)}")
print(f"  Top 10 features:")
print(fi_enet.head(10).round(3).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3: Random Forest
# ══════════════════════════════════════════════════════════════════════════════
log("MODEL 3: Random Forest")

# Tune n_estimators and max_depth on val set
best_val_mae = float("inf")
best_rf_params = {}

print("  Grid search on val set:")
for n_est in [100, 300]:
    for max_d in [10, 20, None]:
        rf = RandomForestRegressor(
            n_estimators=n_est,
            max_depth=max_d,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=42
        )
        rf.fit(X_train, y_train)
        vp = rf.predict(X_val)
        vmae = mean_absolute_error(y_val, vp)
        vr2  = r2_score(y_val, vp)
        print(f"    n_est={n_est}, max_depth={max_d}: val MAE=${vmae:.2f}, R²={vr2:.4f}")
        if vmae < best_val_mae:
            best_val_mae = vmae
            best_rf_params = {"n_estimators": n_est, "max_depth": max_d}

print(f"\n  Best params: {best_rf_params}")

t0 = time.time()
rf_final = RandomForestRegressor(
    **best_rf_params,
    min_samples_leaf=5,
    n_jobs=-1,
    random_state=42
)
rf_final.fit(X_trainval, y_trainval)
print(f"  Fit time: {time.time()-t0:.1f}s")

test_pred_rf = rf_final.predict(X_test)
m = metrics(y_test, test_pred_rf, "RandomForest (test)")
all_results["RandomForest"] = m
all_preds["RandomForest"]   = test_pred_rf

error_by_price_range(y_test, test_pred_rf, "RandomForest")
fi_rf = save_feature_importance(FEATURE_COLS, rf_final.feature_importances_, "RandomForest")
print(f"\n  Top 10 features:")
print(fi_rf.head(10).round(4).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 4: XGBoost
# ══════════════════════════════════════════════════════════════════════════════
if HAS_XGB:
    log("MODEL 4: XGBoost")

    # Scale for XGBoost (optional but consistent)
    scaler_xgb = RobustScaler()
    Xtr_s  = scaler_xgb.fit_transform(X_train)
    Xval_s = scaler_xgb.transform(X_val)
    Xtv_s  = scaler_xgb.fit_transform(X_trainval)
    Xte_s  = scaler_xgb.transform(X_test)

    # Tune on val
    best_val_mae_xgb = float("inf")
    best_xgb_params  = {}

    print("  Grid search on val set:")
    for lr in [0.05, 0.1]:
        for max_d in [4, 6]:
            for n_est in [300, 500]:
                xgb_model = xgb.XGBRegressor(
                    n_estimators=n_est,
                    max_depth=max_d,
                    learning_rate=lr,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=42,
                    n_jobs=-1,
                    verbosity=0
                )
                xgb_model.fit(Xtr_s, y_train,
                              eval_set=[(Xval_s, y_val)],
                              verbose=False)
                vp   = xgb_model.predict(Xval_s)
                vmae = mean_absolute_error(y_val, vp)
                vr2  = r2_score(y_val, vp)
                print(f"    lr={lr}, depth={max_d}, n={n_est}: val MAE=${vmae:.2f}, R²={vr2:.4f}")
                if vmae < best_val_mae_xgb:
                    best_val_mae_xgb = vmae
                    best_xgb_params  = {"n_estimators": n_est, "max_depth": max_d,
                                        "learning_rate": lr}

    print(f"\n  Best params: {best_xgb_params}")

    t0 = time.time()
    xgb_final = xgb.XGBRegressor(
        **best_xgb_params,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    xgb_final.fit(Xtv_s, y_trainval)
    print(f"  Fit time: {time.time()-t0:.1f}s")

    test_pred_xgb = xgb_final.predict(Xte_s)
    m = metrics(y_test, test_pred_xgb, "XGBoost (test)")
    all_results["XGBoost"] = m
    all_preds["XGBoost"]   = test_pred_xgb

    error_by_price_range(y_test, test_pred_xgb, "XGBoost")
    fi_xgb = save_feature_importance(
        FEATURE_COLS, xgb_final.feature_importances_, "XGBoost"
    )
    print(f"\n  Top 10 features:")
    print(fi_xgb.head(10).round(4).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 5: LightGBM
# ══════════════════════════════════════════════════════════════════════════════
if HAS_LGB:
    log("MODEL 5: LightGBM")

    scaler_lgb = RobustScaler()
    Xtr_ls  = scaler_lgb.fit_transform(X_train)
    Xval_ls = scaler_lgb.transform(X_val)
    Xtv_ls  = scaler_lgb.fit_transform(X_trainval)
    Xte_ls  = scaler_lgb.transform(X_test)

    best_val_mae_lgb = float("inf")
    best_lgb_params  = {}

    print("  Grid search on val set:")
    for lr in [0.05, 0.1]:
        for num_leaves in [31, 63]:
            for n_est in [300, 500]:
                lgb_model = lgb.LGBMRegressor(
                    n_estimators=n_est,
                    num_leaves=num_leaves,
                    learning_rate=lr,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1
                )
                lgb_model.fit(Xtr_ls, y_train,
                              eval_set=[(Xval_ls, y_val)],
                              callbacks=[lgb.early_stopping(50, verbose=False),
                                         lgb.log_evaluation(-1)])
                vp   = lgb_model.predict(Xval_ls)
                vmae = mean_absolute_error(y_val, vp)
                vr2  = r2_score(y_val, vp)
                print(f"    lr={lr}, leaves={num_leaves}, n={n_est}: val MAE=${vmae:.2f}, R²={vr2:.4f}")
                if vmae < best_val_mae_lgb:
                    best_val_mae_lgb = vmae
                    best_lgb_params  = {"n_estimators": n_est,
                                        "num_leaves": num_leaves,
                                        "learning_rate": lr}

    print(f"\n  Best params: {best_lgb_params}")

    t0 = time.time()
    lgb_final = lgb.LGBMRegressor(
        **best_lgb_params,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    lgb_final.fit(Xtv_ls, y_trainval)
    print(f"  Fit time: {time.time()-t0:.1f}s")

    test_pred_lgb = lgb_final.predict(Xte_ls)
    m = metrics(y_test, test_pred_lgb, "LightGBM (test)")
    all_results["LightGBM"] = m
    all_preds["LightGBM"]   = test_pred_lgb

    error_by_price_range(y_test, test_pred_lgb, "LightGBM")
    fi_lgb = save_feature_importance(
        FEATURE_COLS, lgb_final.feature_importances_, "LightGBM"
    )
    print(f"\n  Top 10 features:")
    print(fi_lgb.head(10).round(4).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# REGRESSION: Summary table
# ══════════════════════════════════════════════════════════════════════════════
log("REGRESSION SUMMARY")

results_df = pd.DataFrame(all_results).T
results_df = results_df.sort_values("r2", ascending=False)
results_df.columns = ["MAE ($)", "RMSE ($)", "R²"]
results_df = results_df.round(4)
print(results_df.to_string())
results_df.to_csv(os.path.join(OUT, "regression_results.csv"))


# ══════════════════════════════════════════════════════════════════════════════
# SPIKE CLASSIFICATION
# Fixed: threshold tuned on VAL, reported on TEST
# ══════════════════════════════════════════════════════════════════════════════
log("SPIKE CLASSIFICATION (threshold tuned on VAL, reported on TEST)")

# Spike labels — threshold from train only (already in meta)
y_train_spike = (y_train >= SPIKE_THRESH).astype(int)
y_val_spike   = (y_val   >= SPIKE_THRESH).astype(int)
y_test_spike  = (y_test  >= SPIKE_THRESH).astype(int)

print(f"  Spike rate — train: {y_train_spike.mean():.3f}  "
      f"val: {y_val_spike.mean():.3f}  test: {y_test_spike.mean():.3f}")
print(f"  ⚠ Note: spike rate drops in val/test (post-2023 market stabilization)")

# ── Logistic Regression Classifier ──
scaler_cls = RobustScaler()
Xtr_c  = scaler_cls.fit_transform(X_train)
Xval_c = scaler_cls.transform(X_val)
Xte_c  = scaler_cls.transform(X_test)
Xtv_c  = scaler_cls.fit_transform(X_trainval)

logit = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)
logit.fit(Xtr_c, y_train_spike)

# Tune threshold on VAL (not test)
val_proba = logit.predict_proba(Xval_c)[:, 1]
prec_v, rec_v, thr_v = precision_recall_curve(y_val_spike, val_proba)
f1_v = np.where(
    (prec_v + rec_v) > 0,
    2 * prec_v * rec_v / (prec_v + rec_v),
    0
)
best_idx = np.argmax(f1_v[:-1])   # last element of thr has no corresponding f1
best_thr = thr_v[best_idx]
print(f"\n  Logistic — best threshold from VAL: {best_thr:.3f}  "
      f"(val F1={f1_v[best_idx]:.3f})")

# Refit on train+val, predict on test
y_trainval_spike = (y_trainval >= SPIKE_THRESH).astype(int)
logit.fit(Xtv_c, y_trainval_spike)
test_proba_logit = logit.predict_proba(Xte_c)[:, 1]
test_pred_logit  = (test_proba_logit >= best_thr).astype(int)

roc  = roc_auc_score(y_test_spike, test_proba_logit)
prauc = average_precision_score(y_test_spike, test_proba_logit)
print(f"\n  Logistic Regression (test):")
print(f"  ROC-AUC : {roc:.4f}")
print(f"  PR-AUC  : {prauc:.4f}")
print(f"  Threshold used: {best_thr:.3f} (from val — NOT test)")
print(classification_report(y_test_spike, test_pred_logit, digits=3))

# ── XGBoost Classifier ──
if HAS_XGB:
    print("\n  XGBoost Classifier:")
    xgb_cls = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        scale_pos_weight=(y_train_spike == 0).sum() / (y_train_spike == 1).sum(),
        random_state=42,
        verbosity=0,
        n_jobs=-1
    )
    xgb_cls.fit(Xtr_s, y_train_spike,
                eval_set=[(Xval_s, y_val_spike)],
                verbose=False)

    # Tune threshold on val
    val_proba_xgb = xgb_cls.predict_proba(Xval_s)[:, 1]
    prec_xv, rec_xv, thr_xv = precision_recall_curve(y_val_spike, val_proba_xgb)
    f1_xv = np.where(
        (prec_xv + rec_xv) > 0,
        2 * prec_xv * rec_xv / (prec_xv + rec_xv),
        0
    )
    best_idx_x = np.argmax(f1_xv[:-1])
    best_thr_x = thr_xv[best_idx_x]
    print(f"  Best threshold from VAL: {best_thr_x:.3f}  "
          f"(val F1={f1_xv[best_idx_x]:.3f})")

    # Refit on train+val
    xgb_cls.fit(Xtv_s, y_trainval_spike)
    test_proba_xgb_cls = xgb_cls.predict_proba(Xte_s)[:, 1]
    test_pred_xgb_cls  = (test_proba_xgb_cls >= best_thr_x).astype(int)

    roc_x  = roc_auc_score(y_test_spike, test_proba_xgb_cls)
    prauc_x = average_precision_score(y_test_spike, test_proba_xgb_cls)
    print(f"  ROC-AUC : {roc_x:.4f}")
    print(f"  PR-AUC  : {prauc_x:.4f}")
    print(classification_report(y_test_spike, test_pred_xgb_cls, digits=3))


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════
log("GENERATING PLOTS")

# ── Plot 1: Model comparison bar chart ──
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Regression Model Comparison — Test Set", fontsize=13, fontweight="bold")

models  = list(all_results.keys())
maes    = [all_results[m]["mae"]  for m in models]
rmses   = [all_results[m]["rmse"] for m in models]
r2s     = [all_results[m]["r2"]   for m in models]
colors  = ["steelblue"] * len(models)

for ax, vals, title, ylabel in zip(
    axes,
    [maes, rmses, r2s],
    ["MAE ($/MWh)", "RMSE ($/MWh)", "R²"],
    ["$/MWh", "$/MWh", "R²"]
):
    bars = ax.bar(models, vals, color=colors, edgecolor="black", alpha=0.8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "model_comparison.png"), dpi=150)
plt.close()

# ── Plot 2: Actual vs Predicted — last 2 weeks ──
fig, axes = plt.subplots(len(all_preds), 1,
                         figsize=(14, 3.5 * len(all_preds)),
                         sharex=True)
if len(all_preds) == 1:
    axes = [axes]

last_n = 14 * 24  # 2 weeks
for ax, (mname, preds) in zip(axes, all_preds.items()):
    m = all_results[mname]
    ax.plot(y_test.index[-last_n:], y_test.values[-last_n:],
            label="Actual", lw=1.2, color="black")
    ax.plot(y_test.index[-last_n:], preds[-last_n:],
            label=f"{mname} (MAE=${m['mae']:.2f}, R²={m['r2']:.3f})",
            lw=1.2, alpha=0.8)
    ax.axhline(SPIKE_THRESH, color="red", lw=0.7, ls="--", alpha=0.5)
    ax.set_ylabel("$/MWh")
    ax.set_title(mname)
    ax.legend(fontsize=8)

fig.suptitle("Actual vs Predicted — Last 2 Weeks of Test Set", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "actual_vs_predicted.png"), dpi=150)
plt.close()

# ── Plot 3: PR curves for classifiers ──
fig, ax = plt.subplots(figsize=(7, 5))
ax.set_title("Precision-Recall Curve — Spike Detection (Test Set)")

prec_t, rec_t, _ = precision_recall_curve(y_test_spike, test_proba_logit)
ax.plot(rec_t, prec_t, label=f"Logistic (PR-AUC={prauc:.3f})", lw=2)

if HAS_XGB:
    prec_x, rec_x, _ = precision_recall_curve(y_test_spike, test_proba_xgb_cls)
    ax.plot(rec_x, prec_x, label=f"XGBoost  (PR-AUC={prauc_x:.3f})", lw=2)

baseline = y_test_spike.mean()
ax.axhline(baseline, color="gray", ls="--", lw=1, label=f"Baseline={baseline:.3f}")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "pr_curve_classifiers.png"), dpi=150)
plt.close()

print(f"  Plots saved to: {OUT}/")


# ══════════════════════════════════════════════════════════════════════════════
# SAVE ALL RESULTS
# ══════════════════════════════════════════════════════════════════════════════
log("SAVE RESULTS")

results_df.to_csv(os.path.join(OUT, "regression_results.csv"))
print(f"  Saved regression_results.csv")
print(f"  Saved feature importance plots")

log("BASELINE MODELS COMPLETE — ready for 03_deep_learning.py")
print("\nFINAL LEADERBOARD:")
print(results_df.to_string())