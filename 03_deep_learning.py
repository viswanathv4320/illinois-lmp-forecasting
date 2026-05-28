"""
03_deep_learning.py
====================
Deep Learning models for Illinois LMP forecasting.

Architectures:
  1. Dense NN       — feedforward, no sequences (fixed: val-based early stopping)
  2. LSTM           — sequence model, tested at 24h and 168h windows
  3. GRU            — sequence model, tested at 24h and 168h windows
  4. Transformer    — attention-based, tested at 24h and 168h windows

All models:
  - Same 70/15/15 split as baseline models
  - Early stopping on VALIDATION loss (fixed from original)
  - Final metrics on TEST set only
  - Compared against corrected Ridge baseline (MAE=$4.69, R²=0.9124)
  - Error analysis by price range

Usage:
    python 03_deep_learning.py

Note: On Intel Mac CPU, expect ~10-15 min per sequence model.
      For faster runs, upload to Google Colab and set COLAB=True below.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json, os, time, warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Config ────────────────────────────────────────────────────────────────────
COLAB   = False   # set True if running on Google Colab
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else
                        "mps"  if torch.backends.mps.is_available() else "cpu")

# Sequence lengths to test for LSTM/GRU/Transformer
SEQ_LENGTHS = [24, 168]

# Training config
BATCH_SIZE = 256
MAX_EPOCHS = 150
PATIENCE   = 15    # early stopping patience on val loss

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"Device: {DEVICE}")

# ── Paths ─────────────────────────────────────────────────────────────────────
if COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE    = "/content/drive/MyDrive/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
else:
    BASE    = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"

CLEANED = os.path.join(BASE, "cleaned")
OUT     = os.path.join(BASE, "dl_results")
os.makedirs(OUT, exist_ok=True)

SEP = "=" * 70
def log(msg): print(f"\n{SEP}\n  {msg}\n{SEP}")


# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
log("LOAD CLEANED DATA")

train = pd.read_pickle(os.path.join(CLEANED, "train.pkl"))
val   = pd.read_pickle(os.path.join(CLEANED, "val.pkl"))
test  = pd.read_pickle(os.path.join(CLEANED, "test.pkl"))

with open(os.path.join(CLEANED, "dataset_meta.json")) as f:
    meta = json.load(f)

TARGET       = meta["target_col"]
FEATURE_COLS = [c for c in meta["feature_cols"]
                if c not in ["spike", "act_ILLINOIS.HUB"]]
SPIKE_THRESH = meta["spike_threshold"]

# Baseline to beat
RIDGE_MAE = 4.69
RIDGE_R2  = 0.9124

print(f"  Train : {len(train):,}  Val : {len(val):,}  Test : {len(test):,}")
print(f"  Features : {len(FEATURE_COLS)}")
print(f"  Baseline to beat — Ridge MAE=${RIDGE_MAE}, R²={RIDGE_R2}")

X_train_df = train[FEATURE_COLS]
y_train_s  = train[TARGET]
X_val_df   = val[FEATURE_COLS]
y_val_s    = val[TARGET]
X_test_df  = test[FEATURE_COLS]
y_test_s   = test[TARGET]
y_test     = y_test_s.values


# ══════════════════════════════════════════════════════════════════════════════
# SCALING
# ══════════════════════════════════════════════════════════════════════════════
log("SCALING")

feat_scaler   = RobustScaler()
target_scaler = RobustScaler()

X_train_sc = feat_scaler.fit_transform(X_train_df)
X_val_sc   = feat_scaler.transform(X_val_df)
X_test_sc  = feat_scaler.transform(X_test_df)

y_train_sc = target_scaler.fit_transform(y_train_s.values.reshape(-1,1)).flatten()
y_val_sc   = target_scaler.transform(y_val_s.values.reshape(-1,1)).flatten()
y_test_sc  = target_scaler.transform(y_test_s.values.reshape(-1,1)).flatten()

N_FEATURES = X_train_sc.shape[1]
print(f"  Feature scaler fitted on train. n_features={N_FEATURES}")


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    beat = "✅ beats Ridge" if mae < RIDGE_MAE else "❌ below Ridge"
    print(f"  {label:<35} MAE=${mae:.2f}  RMSE=${rmse:.2f}  R²={r2:.4f}  {beat}")
    return {"mae": mae, "rmse": rmse, "r2": r2}


def error_by_range(y_true, y_pred, model_name):
    ranges = [
        (None,  30,  "Normal    (<$30)"),
        (30,    60,  "Elevated  ($30-60)"),
        (60,   150,  "High      ($60-150)"),
        (150,  None, "Spike     (>$150)"),
    ]
    print(f"\n  Price-range breakdown — {model_name}:")
    print(f"  {'Range':<22} {'N':>7} {'MAE':>8} {'R²':>8}")
    print(f"  {'-'*50}")
    for lo, hi, label in ranges:
        mask = (y_true >= (lo or -np.inf)) & (y_true < (hi or np.inf))
        n = mask.sum()
        if n < 10: continue
        mae = mean_absolute_error(y_true[mask], y_pred[mask])
        r2  = r2_score(y_true[mask], y_pred[mask]) if n > 1 else float("nan")
        print(f"  {label:<22} {n:>7,} {mae:>8.2f} {r2:>8.3f}")


def make_sequences(X, y, seq_len):
    """Convert flat arrays to overlapping sequences."""
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i-seq_len:i])
        ys.append(y[i])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def train_model(model, train_loader, val_loader, epochs=MAX_EPOCHS,
                patience=PATIENCE, lr=1e-3, wd=1e-4):
    """
    Train with early stopping on VALIDATION loss.
    Fixed from original: original monitored TRAIN loss.
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=False
    )

    best_val_loss = float("inf")
    best_state    = None
    wait          = 0
    train_losses, val_losses = [], []

    for epoch in range(1, epochs+1):
        # ── Train ──
        model.train()
        tl = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out  = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tl += loss.item() * len(xb)
        tl /= len(train_loader.dataset)
        train_losses.append(tl)

        # ── Validate ──
        model.eval()
        vl = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                vl += criterion(model(xb), yb).item() * len(xb)
        vl /= len(val_loader.dataset)
        val_losses.append(vl)
        scheduler.step(vl)

        # ── Early stopping on VAL loss ──
        if vl < best_val_loss:
            best_val_loss = vl
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"    Early stop at epoch {epoch}  best_val={best_val_loss:.5f}")
                break

        if epoch % 20 == 0:
            print(f"    Epoch {epoch:3d}  train={tl:.5f}  val={vl:.5f}")

    model.load_state_dict(best_state)
    return model, train_losses, val_losses


def predict(model, X_sc, batch=512):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_sc), batch):
            xb = torch.tensor(X_sc[i:i+batch]).to(DEVICE)
            preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds)


def inverse(y_sc):
    return target_scaler.inverse_transform(
        y_sc.reshape(-1,1)
    ).flatten()


def plot_losses(train_losses, val_losses, name):
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(train_losses, label="Train")
    ax.plot(val_losses,   label="Val")
    ax.set_title(f"Loss Curves — {name}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"loss_{name.replace(' ','_')}.png"), dpi=130)
    plt.close()


# Store all results
all_results = {}
all_preds   = {}


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1: Dense NN
# Fixed: proper val set for early stopping (original used train loss)
# ══════════════════════════════════════════════════════════════════════════════
log("MODEL 1: Dense Neural Network (no sequences)")

class DenseNN(nn.Module):
    def __init__(self, input_dim, hidden=[256, 128, 64], dropout=0.2):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# Build loaders (flat, no sequences)
Xtr_t = torch.tensor(X_train_sc, dtype=torch.float32)
ytr_t = torch.tensor(y_train_sc, dtype=torch.float32)
Xvl_t = torch.tensor(X_val_sc,   dtype=torch.float32)
yvl_t = torch.tensor(y_val_sc,   dtype=torch.float32)
Xte_t = torch.tensor(X_test_sc,  dtype=torch.float32)

train_ld = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=BATCH_SIZE, shuffle=False)
val_ld   = DataLoader(TensorDataset(Xvl_t, yvl_t), batch_size=BATCH_SIZE, shuffle=False)

# Tune architecture on val
best_val_mae_dense = float("inf")
best_dense_cfg     = {}

for hidden in [[128, 64], [256, 128, 64], [256, 128, 64, 32]]:
    for dropout in [0.2, 0.3]:
        model = DenseNN(N_FEATURES, hidden=hidden, dropout=dropout).to(DEVICE)
        model, tl, vl = train_model(model, train_ld, val_ld,
                                    epochs=100, patience=10, lr=1e-3)
        vp   = inverse(predict(model, X_val_sc))
        vmae = mean_absolute_error(y_val_s, vp)
        print(f"  hidden={hidden}, dropout={dropout}: val MAE=${vmae:.2f}")
        if vmae < best_val_mae_dense:
            best_val_mae_dense = vmae
            best_dense_cfg = {"hidden": hidden, "dropout": dropout}
            best_dense_losses = (tl, vl)
            best_dense_model  = model

print(f"\n  Best config: {best_dense_cfg}")
plot_losses(*best_dense_losses, "DenseNN")

test_pred_dense = inverse(predict(best_dense_model, X_test_sc))
m = metrics(y_test, test_pred_dense, "Dense NN (test)")
all_results["DenseNN"] = m
all_preds["DenseNN"]   = test_pred_dense
error_by_range(y_test, test_pred_dense, "DenseNN")


# ══════════════════════════════════════════════════════════════════════════════
# SEQUENCE MODEL HELPER
# ══════════════════════════════════════════════════════════════════════════════
def run_seq_model(model_class, model_kwargs, seq_len, model_name,
                  lr=1e-3, wd=1e-4):
    """Build, train, evaluate a sequence model at a given seq_len."""
    print(f"\n  [{model_name} | seq={seq_len}h]")

    # Build sequences from SCALED arrays
    Xtr_seq, ytr_seq = make_sequences(X_train_sc, y_train_sc, seq_len)
    Xvl_seq, yvl_seq = make_sequences(X_val_sc,   y_val_sc,   seq_len)
    Xte_seq, yte_seq = make_sequences(X_test_sc,  y_test_sc,  seq_len)

    print(f"    Train seq: {Xtr_seq.shape}  Val: {Xvl_seq.shape}  Test: {Xte_seq.shape}")

    tr_ld = DataLoader(
        TensorDataset(torch.tensor(Xtr_seq), torch.tensor(ytr_seq)),
        batch_size=BATCH_SIZE, shuffle=False
    )
    vl_ld = DataLoader(
        TensorDataset(torch.tensor(Xvl_seq), torch.tensor(yvl_seq)),
        batch_size=BATCH_SIZE, shuffle=False
    )

    model = model_class(**model_kwargs, input_dim=N_FEATURES).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    Parameters: {n_params:,}")

    t0 = time.time()
    model, tl, vl = train_model(model, tr_ld, vl_ld, lr=lr, wd=wd)
    elapsed = time.time() - t0
    print(f"    Training time: {elapsed/60:.1f} min")

    plot_losses(tl, vl, f"{model_name}_seq{seq_len}")

    # Predict on test sequences
    model.eval()
    preds_sc = []
    with torch.no_grad():
        for i in range(0, len(Xte_seq), 512):
            xb = torch.tensor(Xte_seq[i:i+512]).to(DEVICE)
            preds_sc.append(model(xb).cpu().numpy())
    preds_sc = np.concatenate(preds_sc)

    # Inverse transform
    preds = inverse(preds_sc)

    # Test targets (trimmed by seq_len)
    y_test_trimmed = y_test[seq_len:]

    m = metrics(y_test_trimmed, preds,
                f"{model_name} seq={seq_len}h (test)")
    error_by_range(y_test_trimmed, preds, f"{model_name} seq={seq_len}h")

    key = f"{model_name}_seq{seq_len}"
    all_results[key] = m
    all_preds[key]   = (y_test_trimmed, preds)

    return model, m


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2: LSTM
# ══════════════════════════════════════════════════════════════════════════════
log("MODEL 2: LSTM (seq=24h and seq=168h)")

class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


lstm_kwargs = {"hidden": 128, "num_layers": 2, "dropout": 0.2}

for seq_len in SEQ_LENGTHS:
    run_seq_model(LSTMModel, lstm_kwargs, seq_len, "LSTM")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3: GRU
# ══════════════════════════════════════════════════════════════════════════════
log("MODEL 3: GRU (seq=24h and seq=168h)")

class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers,
                          batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


gru_kwargs = {"hidden": 128, "num_layers": 2, "dropout": 0.2}

for seq_len in SEQ_LENGTHS:
    run_seq_model(GRUModel, gru_kwargs, seq_len, "GRU")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 4: Transformer
# ══════════════════════════════════════════════════════════════════════════════
log("MODEL 4: Transformer (seq=24h and seq=168h)")

class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4,
                 num_layers=2, dropout=0.2, **kwargs):
        super().__init__()
        # Project input features to d_model
        self.input_proj = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, 32), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        x = self.input_proj(x)          # (batch, seq_len, d_model)
        x = self.encoder(x)             # (batch, seq_len, d_model)
        x = x[:, -1, :]                 # take last timestep
        return self.fc(x).squeeze(-1)


transformer_kwargs = {"d_model": 64, "nhead": 4, "num_layers": 2, "dropout": 0.2}

for seq_len in SEQ_LENGTHS:
    run_seq_model(TransformerModel, transformer_kwargs, seq_len,
                  "Transformer", lr=5e-4)


# ══════════════════════════════════════════════════════════════════════════════
# FULL RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════════════
log("FULL RESULTS — ALL MODELS")

# Add baseline for reference
all_results["Ridge (baseline)"] = {"mae": RIDGE_MAE, "rmse": 9.31, "r2": RIDGE_R2}

results_df = pd.DataFrame(all_results).T[["mae","rmse","r2"]]
results_df.columns = ["MAE ($)", "RMSE ($)", "R²"]
results_df = results_df.sort_values("MAE ($)")
print(results_df.round(4).to_string())
results_df.to_csv(os.path.join(OUT, "dl_results.csv"))


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════
log("GENERATING PLOTS")

# ── Plot 1: Model comparison ──
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Deep Learning vs Baseline — Test Set", fontsize=13, fontweight="bold")

names = results_df.index.tolist()
maes  = results_df["MAE ($)"].values
r2s   = results_df["R²"].values

colors = ["red" if n == "Ridge (baseline)" else "steelblue" for n in names]

for ax, vals, title in zip(axes, [maes, r2s], ["MAE ($/MWh)", "R²"]):
    bars = ax.bar(names, vals, color=colors, edgecolor="black", alpha=0.8)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    ax.axhline(RIDGE_MAE if title == "MAE ($/MWh)" else RIDGE_R2,
               color="red", ls="--", lw=1.2, label="Ridge baseline")
    ax.legend(fontsize=8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f"{v:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "dl_comparison.png"), dpi=150)
plt.close()

# ── Plot 2: Actual vs Predicted — last 2 weeks ──
# For sequence models, use stored (y_test_trimmed, preds) tuples
plot_models = {"DenseNN": (y_test, all_preds["DenseNN"])}
for k, v in all_preds.items():
    if k != "DenseNN":
        plot_models[k] = v   # already (y_trimmed, preds) tuples

last_n = 14 * 24
n_plots = len(plot_models)
fig, axes = plt.subplots(n_plots, 1, figsize=(14, 3.5 * n_plots), sharex=False)
if n_plots == 1: axes = [axes]

for ax, (mname, data) in zip(axes, plot_models.items()):
    if mname == "DenseNN":
        yt, yp = data[0], data[1]   # y_test array, preds array
    else:
        yt, yp = data               # (y_trimmed, preds)
    m = all_results[mname]
    n = min(last_n, len(yt))
    ax.plot(range(n), yt[-n:],  label="Actual", lw=1.2, color="black")
    ax.plot(range(n), yp[-n:],
            label=f"{mname} (MAE=${m['mae']:.2f}, R²={m['r2']:.3f})",
            lw=1.2, alpha=0.8)
    ax.axhline(SPIKE_THRESH, color="red", lw=0.7, ls="--", alpha=0.5)
    ax.set_ylabel("$/MWh"); ax.set_title(mname); ax.legend(fontsize=8)

fig.suptitle("Actual vs Predicted — Last 2 Weeks", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "dl_actual_vs_pred.png"), dpi=150)
plt.close()

print(f"\n  All plots saved to: {OUT}/")

log("DEEP LEARNING COMPLETE")
print("\nFINAL LEADERBOARD (sorted by MAE):")
print(results_df.round(4).to_string())
print(f"\nRidge baseline: MAE=${RIDGE_MAE}, R²={RIDGE_R2}")