# ⚡ Illinois LMP Forecasting

Forecasting hourly Locational Marginal Prices (LMP) for the Illinois Hub using machine learning and deep learning models on MISO market data.

---

## Project Overview

Electricity prices in the MISO market change every hour and can spike from $30 to over $2,000/MWh with little warning. This project builds and evaluates forecasting models that predict Illinois Hub LMP — the real-time price at which electricity is bought and sold in the Illinois region.

The core challenge: Illinois LMP is **non-stationary**. Prices shift year-over-year due to fuel cost changes, renewable energy growth, and policy changes (e.g. IRA 2022). A naive train/test split is invalid — this project uses **walk-forward validation with annual retraining** to correctly handle this.

---

## Key Results

| Model | Avg MAE ($/MWh) | Skill vs DA Baseline | Directional Accuracy |
|---|---|---|---|
| RandomForest | **$5.34** | **+57.3%** | 79.8% |
| RidgeCV | $5.89 | +49.0% | 74.7% |
| XGBoost | $5.95 | +51.2% | 79.0% |
| LSTM / GRU / Transformer | $8.42–$9.11 | — | — |
| **DA Price (industry baseline)** | $12.18 | 0% | 65.1% |

- Models achieve **49–57% improvement** over the day-ahead price — the standard industry reference
- **Ridge is most robust** during extreme market conditions (2022 energy crisis: +47% skill vs RF's +29%)
- **Sequence models (LSTM, GRU, Transformer) consistently underperform** — Illinois LMP is driven by concurrent cross-hub prices, not long temporal dependencies
- Weather features (12 variables) contribute only **2.3% of total permutation importance** — load and hub prices already capture weather-driven demand patterns

---

## Methodology

### Walk-Forward Validation
```
Train on 2017-2019 → Predict 2020
Train on 2017-2020 → Predict 2021
Train on 2017-2021 → Predict 2022
...
Train on 2017-2025 → Predict 2026
```
Annual retraining ensures the model adapts to shifting market regimes. Results reported as averages across all 7 prediction years (2020–2026).

### Data Sources
- **MISO Actual LMP** — hourly real-time prices for 8 hubs (2006–2025, via raw CSV)
- **MISO Day-Ahead LMP** — hourly day-ahead prices for 8 hubs (2014–2025, via raw CSV)
- **MISO Load** — hourly forecasted and cleared system load (2017–2025, via raw CSV)
- **Recent data** (Feb 2025–present) — fetched live via [gridstatus](https://github.com/kmax12/gridstatus) API

### Features (30 total)
- Cross-hub actual prices: `act_MICHIGAN.HUB`, `act_INDIANA.HUB`, `act_MINN.HUB`, ...
- Day-ahead prices: `da_ILLINOIS.HUB`, `da_INDIANA.HUB`, `da_ARKANSAS.HUB`, ...
- Load: `ForecastedLoad`, `ClearedLoad`
- Cyclical time encoding: `hour_sin/cos`, `dow_sin/cos`, `month_sin/cos`
- Lag features: `lmp_act_lag_1h`, `lmp_act_lag_2h`, `lmp_act_lag_24h`, `lmp_act_lag_168h`
- Rolling features: `lmp_act_roll24_mean`, `lmp_act_roll24_std`, `lmp_act_roll168_mean`

---

## Project Structure

```
├── 00_data_exploration.py       # Raw data profiling and EDA
├── 01_data_cleaning.py          # Data cleaning pipeline
├── 02_baseline_models.py        # Ridge, ElasticNet, RF, XGBoost, LightGBM
├── 03_deep_learning.ipynb       # Dense NN, LSTM, GRU, Transformer (run on Colab)
├── 04a_fetch_weather.py         # Fetch NASA POWER weather data
├── 04b_weather_modeling.py      # Weather feature ablation study
├── 05a_test_gridstatus.py       # Test gridstatus API connection
├── 05d_fetch_recent_data.py     # Fetch recent MISO data via gridstatus
├── 05e_extend_dataset.py        # Extend cleaned dataset with recent data
├── 06_walk_forward_validation.py # Walk-forward evaluation (main results)
├── 07_naive_baselines.py        # Naive baseline comparison + skill scores
├── dashboard.py                 # Streamlit dashboard with live forecasting
├── .streamlit/
│   └── config.toml              # Streamlit theme config
└── requirements.txt
```

---

## Setup & Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt

# XGBoost on Mac requires OpenMP
brew install libomp
```

### 2. Add raw data
Place the following files in your data directory:
```
MISO_Actual_Energy_Price.csv
MISO_Day_Ahead_Energy_Price.csv
MISO_Forecasted_Cleared_Actual_Load.csv
```
Update the `BASE` path at the top of each script to match your local directory.

### 3. Run the pipeline in order
```bash
python 00_data_exploration.py    # Understand the raw data
python 01_data_cleaning.py       # Clean and build features
python 02_baseline_models.py     # Train and evaluate ML models
python 05d_fetch_recent_data.py  # Fetch recent MISO data (optional)
python 05e_extend_dataset.py     # Extend dataset (optional)
python 06_walk_forward_validation.py  # Walk-forward evaluation
python 07_naive_baselines.py     # Baseline comparison + skill scores
```

### 4. Run the dashboard
```bash
pip install streamlit plotly
streamlit run dashboard.py
```

### 5. Deep Learning (optional — GPU recommended)
Upload `03_deep_learning.ipynb` to Google Colab and run with T4 GPU runtime.

---

## Key Findings

**1. Walk-forward validation reveals model robustness**
Ridge shows lower MAE variance (±$1.82) vs RandomForest (±$3.27) across years, making it more reliable for production use despite slightly higher average MAE.

**2. 2022 energy crisis as stress test**
The European energy crisis caused all models to degrade. Ridge was most robust (skill +47%) vs RandomForest (+29%), demonstrating that simpler models generalize better under extreme market conditions.

**3. Sequence models are the wrong tool**
LSTM, GRU, and Transformer all score MAE $8.42–$9.11 — nearly 2x worse than Ridge. Feature importance confirms that `act_MICHIGAN.HUB` and `da_ILLINOIS.HUB` (concurrent signals) drive >67% of predictive power. Long temporal history adds noise, not signal.

**4. Weather is redundant**
12 NASA POWER weather variables (temperature, humidity, wind, precipitation, solar radiation) contribute only 2.3% of permutation importance. Load and cyclical time features already capture weather-driven demand patterns.

**5. R² is misleading for LMP**
2.3% of hours (price > $150) contribute 90.5% of total price variance. Overall R² is dominated by spike performance and masks poor performance on normal hours. MAE by price range and forecast skill score are the correct metrics for this problem.

---

## Dashboard

The Streamlit dashboard provides:
- **Live Forecast** — pulls today's MISO data via gridstatus, predicts next 24 hours, flags spike risk
- **Walk-Forward Results** — MAE by year vs DA baseline, skill score chart
- **Model Comparison** — full leaderboard including Deep Learning vs ML vs baselines
- **Feature Analysis** — feature importance and weather contribution

---

## Dependencies

See `requirements.txt`. Main libraries:
- `pandas`, `numpy`, `scikit-learn` — data and modeling
- `xgboost`, `lightgbm` — gradient boosting
- `torch` — deep learning (Python 3.12 required)
- `gridstatus` — live MISO data
- `streamlit`, `plotly` — dashboard
- `requests` — NASA POWER weather API

---

## Notes

- Raw MISO data files are not included due to size and terms of use. Download from [MISO market reports](https://www.misoenergy.org/markets-and-operations/market-reports/).
- Deep learning notebook requires Python 3.12 (PyTorch not yet compatible with Python 3.14).
- Live forecast requires internet connection for gridstatus API calls.
