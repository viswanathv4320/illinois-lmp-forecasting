"""
dashboard.py
============
Illinois LMP Forecasting Dashboard — Clean and simple.

Usage:
    pip install streamlit plotly
    streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json, os, warnings
from datetime import date, timedelta
warnings.filterwarnings("ignore")

from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Illinois LMP Forecasting",
    page_icon="⚡",
    layout="wide"
)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE    = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
CLEANED = os.path.join(BASE, "cleaned_extended")
WF_OUT  = os.path.join(BASE, "walk_forward_results")
BL_OUT  = os.path.join(BASE, "baseline_analysis")

SPIKE_THRESH = 63.86


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=3600)
def load_walk_forward():
    preds   = pd.read_csv(os.path.join(WF_OUT, "walk_forward_predictions.csv"),
                          index_col=0, parse_dates=True)
    results = pd.read_csv(os.path.join(WF_OUT, "walk_forward_results.csv"))
    return preds, results

@st.cache_data(ttl=3600)
def load_skill():
    try:
        return pd.read_csv(os.path.join(BL_OUT, "skill_scores.csv"))
    except:
        return None

@st.cache_data(ttl=3600)
def load_full_dataset():
    df = pd.read_csv(os.path.join(CLEANED, "illinois_lmp_extended.csv"),
                     index_col=0, parse_dates=True)
    with open(os.path.join(CLEANED, "dataset_meta.json")) as f:
        meta = json.load(f)
    return df, meta

@st.cache_resource
def load_trained_models():
    df, meta = load_full_dataset()
    TARGET = meta["target_col"]
    FEATS  = [c for c in meta["feature_cols"]
              if c not in ["spike", "act_ILLINOIS.HUB"]]

    # Train on last 2 years — most recent market regime
    cutoff   = df.index.max() - pd.DateOffset(years=2)
    df_train = df[df.index >= cutoff].dropna(subset=FEATS + [TARGET])

    X, y = df_train[FEATS], df_train[TARGET]
    tscv = TimeSeriesSplit(n_splits=3)

    ridge = Pipeline([("sc", RobustScaler()),
                      ("m",  RidgeCV(alphas=[0.01,0.1,1,10,100], cv=tscv))])
    ridge.fit(X, y)

    rf = RandomForestRegressor(n_estimators=200, max_depth=20,
                               min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf.fit(X, y)

    return ridge, rf, FEATS, df_train[FEATS].median()


# ══════════════════════════════════════════════════════════════════════════════
# LIVE FORECAST HELPER
# ══════════════════════════════════════════════════════════════════════════════
def get_live_data():
    try:
        import gridstatus
        miso = gridstatus.MISO()

        end_date   = date.today()
        start_date = end_date - timedelta(days=10)

        HUBS = ["ILLINOIS.HUB","INDIANA.HUB","MICHIGAN.HUB","MINN.HUB",
                "ARKANSAS.HUB","LOUISIANA.HUB","TEXAS.HUB","MS.HUB"]

        # Actual LMP
        df_act = miso.get_lmp(
            date=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            market="REAL_TIME_HOURLY_FINAL"
        )
        df_act = df_act[df_act["Location"].isin(HUBS)].copy()
        df_act["Timestamp"] = pd.to_datetime(df_act["Interval Start"]).dt.tz_localize(None)
        act_wide = df_act.pivot_table(index="Timestamp", columns="Location", values="LMP")
        act_wide.columns = [f"act_{c}" for c in act_wide.columns]

        # DA LMP
        df_da = miso.get_lmp(
            date=start_date.strftime("%Y-%m-%d"),
            end=(end_date + timedelta(days=2)).strftime("%Y-%m-%d"),
            market="DAY_AHEAD_HOURLY"
        )
        df_da = df_da[df_da["Location"].isin(HUBS)].copy()
        df_da["Timestamp"] = pd.to_datetime(df_da["Interval Start"]).dt.tz_localize(None)
        da_wide = df_da.pivot_table(index="Timestamp", columns="Location", values="LMP")
        da_wide.columns = [f"da_{c}" for c in da_wide.columns]

        df_live = act_wide.join(da_wide, how="outer").sort_index()

        # Load proxy
        df_live["ForecastedLoad"] = 75000
        df_live["ClearedLoad"]    = 75000

        # Target
        if "act_ILLINOIS.HUB" in df_live.columns:
            df_live["lmp_act"] = df_live["act_ILLINOIS.HUB"]
            df_live = df_live.drop(columns=["act_ILLINOIS.HUB"])

        # Cyclical time features
        for col, period in [("hour",24),("dow",7),("month",12)]:
            vals = (df_live.index.hour if col=="hour"
                    else df_live.index.dayofweek if col=="dow"
                    else df_live.index.month - 1)
            df_live[f"{col}_sin"] = np.sin(2*np.pi*vals/period)
            df_live[f"{col}_cos"] = np.cos(2*np.pi*vals/period)

        # Lag/rolling features
        if "lmp_act" in df_live.columns:
            for lag in [1, 2, 24, 168]:
                df_live[f"lmp_act_lag_{lag}h"] = df_live["lmp_act"].shift(lag)
            base = df_live["lmp_act"].shift(1)
            df_live["lmp_act_roll24_mean"]  = base.rolling(24,  min_periods=1).mean()
            df_live["lmp_act_roll24_std"]   = base.rolling(24,  min_periods=1).std().fillna(0)
            df_live["lmp_act_roll168_mean"] = base.rolling(168, min_periods=1).mean()

        return df_live, None
    except Exception as e:
        return None, str(e)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.title("⚡ IL LMP Forecast")
st.sidebar.markdown("---")
st.sidebar.markdown("""
**Dataset**
- 2017–2026 · 57,927 hours
- 8 MISO hubs · 30 features

**Methodology**
- Walk-forward validation
- Annual retraining · 7 years

**Best Model**
- RandomForest
- MAE $5.34 · Skill +57%
- Directional Acc 79.8%

**vs Industry**
- DA price MAE $12.18
- Our model 57% better
""")

st.sidebar.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "⚡ Live Forecast",
    "📈 Walk-Forward Results",
    "🏆 Model Comparison",
    "🔍 Feature Analysis"
])


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: LIVE FORECAST
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.title("⚡ Live Illinois LMP Forecast")
    st.caption("Real-time prediction using MISO data via gridstatus API")

    # Top metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ridge MAE", "$5.89", "walk-forward avg")
    col2.metric("RandomForest MAE", "$5.34", "best model")
    col3.metric("Skill vs DA", "+57%", "beats industry baseline")
    col4.metric("Directional Accuracy", "79.8%", "vs 50% random")

    st.markdown("---")

    if st.button("🔄 Fetch Live MISO Data & Generate Forecast", type="primary"):
        with st.spinner("Fetching MISO data..."):
            df_live, error = get_live_data()

        if error:
            st.error(f"Could not fetch live data: {error}")
        else:
            try:
                ridge, rf, FEATS, feat_medians = load_trained_models()

                # Find common features
                avail_feats = [f for f in FEATS if f in df_live.columns]
                missing     = [f for f in FEATS if f not in df_live.columns]

                if missing:
                    st.warning(f"Missing {len(missing)} features — filling with training medians.")

                # Build feature matrix
                X_live = pd.DataFrame(index=df_live.index)
                for f in FEATS:
                    if f in df_live.columns:
                        X_live[f] = df_live[f]
                    else:
                        X_live[f] = feat_medians.get(f, 0)

                X_live = X_live.dropna(how="all")

                # Forward fill remaining NaNs
                X_live = X_live.ffill().bfill()

                # Drop rows still missing
                X_live = X_live.dropna()

                if len(X_live) == 0:
                    st.error("No valid rows to predict on after cleaning.")
                else:
                    ridge_preds = pd.Series(ridge.predict(X_live), index=X_live.index)
                    rf_preds    = pd.Series(rf.predict(X_live),    index=X_live.index)

                    # Get forecast window — next available DA hours
                    last_actual = df_live["lmp_act"].dropna().index.max() if "lmp_act" in df_live.columns else X_live.index[-48]
                    forecast_mask = X_live.index > last_actual

                    # Historical window — last 48h of actual
                    hist = df_live["lmp_act"].dropna().tail(48) if "lmp_act" in df_live.columns else None

                    # Plot
                    fig = go.Figure()

                    if hist is not None and len(hist) > 0:
                        fig.add_trace(go.Scatter(
                            x=hist.index, y=hist.values,
                            name="Actual LMP",
                            line=dict(color="black", width=2)
                        ))

                    if "da_ILLINOIS.HUB" in df_live.columns:
                        da_fc = df_live.loc[X_live.index[forecast_mask], "da_ILLINOIS.HUB"]
                        if len(da_fc) > 0:
                            fig.add_trace(go.Scatter(
                                x=da_fc.index, y=da_fc.values,
                                name="DA Price (industry)",
                                line=dict(color="gray", width=1.5, dash="dot")
                            ))

                    if forecast_mask.sum() > 0:
                        fig.add_trace(go.Scatter(
                            x=X_live.index[forecast_mask],
                            y=ridge_preds[forecast_mask].values,
                            name="Ridge Forecast",
                            line=dict(color="#1f77b4", width=2, dash="dash")
                        ))
                        fig.add_trace(go.Scatter(
                            x=X_live.index[forecast_mask],
                            y=rf_preds[forecast_mask].values,
                            name="RandomForest Forecast",
                            line=dict(color="#ff7f0e", width=2)
                        ))
                    else:
                        # Show recent predictions instead
                        st.info("No future DA hours available — showing most recent predictions.")
                        recent_idx = X_live.index[-24:]
                        fig.add_trace(go.Scatter(
                            x=recent_idx,
                            y=ridge_preds[recent_idx].values,
                            name="Ridge (recent)",
                            line=dict(color="#1f77b4", width=2, dash="dash")
                        ))
                        fig.add_trace(go.Scatter(
                            x=recent_idx,
                            y=rf_preds[recent_idx].values,
                            name="RandomForest (recent)",
                            line=dict(color="#ff7f0e", width=2)
                        ))

                    fig.add_hline(
                        y=SPIKE_THRESH,
                        line=dict(color="red", width=1, dash="dot"),
                        annotation_text=f"Spike threshold ${SPIKE_THRESH:.0f}/MWh",
                        annotation_font_color="red"
                    )

                    fig.update_layout(
                        title="Illinois Hub LMP — Recent Actual + Forecast",
                        xaxis_title="Time",
                        yaxis_title="$/MWh",
                        height=420,
                        legend=dict(orientation="h", yanchor="bottom",
                                    y=1.02, xanchor="right", x=1),
                        hovermode="x unified"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Spike check on forecast
                    fc_preds = rf_preds[forecast_mask] if forecast_mask.sum() > 0 else rf_preds[-24:]
                    spike_hours = fc_preds[fc_preds > SPIKE_THRESH]

                    if len(spike_hours) > 0:
                        st.error(f"⚠️ Spike Alert — RandomForest predicts prices above ${SPIKE_THRESH:.0f} "
                                 f"for {len(spike_hours)} hour(s).")
                    else:
                        st.success("✅ No spikes predicted — all forecast hours below spike threshold.")

                    # Forecast table
                    if forecast_mask.sum() > 0:
                        st.subheader("Hour-by-Hour Forecast")
                        fc_idx = X_live.index[forecast_mask]
                        tbl = pd.DataFrame({
                            "Time": fc_idx.strftime("%Y-%m-%d %H:00"),
                            "Ridge Forecast ($)":       ridge_preds[forecast_mask].round(2).values,
                            "RandomForest Forecast ($)": rf_preds[forecast_mask].round(2).values,
                            "Spike Risk": ["🔴 HIGH" if p > SPIKE_THRESH else "🟢 Normal"
                                          for p in rf_preds[forecast_mask].values]
                        })
                        st.dataframe(tbl, hide_index=True, use_container_width=True)

            except Exception as e:
                st.error(f"Prediction error: {e}")
                import traceback
                st.code(traceback.format_exc())

    else:
        st.info("Click the button above to fetch live MISO data and generate today's forecast.")

        # Show last 7 days of walk-forward as preview
        st.subheader("Recent Historical Performance (Walk-Forward)")
        preds_df, _ = load_walk_forward()
        recent = preds_df.tail(168)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=recent.index, y=recent["actual"],
                                  name="Actual", line=dict(color="black", width=1.5)))
        fig.add_trace(go.Scatter(x=recent.index, y=recent["RidgeCV"],
                                  name="Ridge", line=dict(color="#1f77b4", width=1.5, dash="dash")))
        fig.add_trace(go.Scatter(x=recent.index, y=recent["RandomForest"],
                                  name="RandomForest", line=dict(color="#ff7f0e", width=1.5)))
        fig.add_hline(y=SPIKE_THRESH, line=dict(color="red", width=1, dash="dot"))
        fig.update_layout(title="Last 7 Days — Walk-Forward Predictions vs Actual",
                          yaxis_title="$/MWh", height=380, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: WALK-FORWARD RESULTS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.title("📈 Walk-Forward Validation Results")
    st.caption("Expanding window · Annual retraining · 2020–2026")

    st.info("""
    **Why walk-forward?** Illinois LMP is non-stationary — prices shift due to
    fuel costs, renewable penetration, and policy changes. A single train/test
    split is invalid. Walk-forward retrains annually on all available history,
    correctly handling market regime changes.
    """)

    preds_df, results_df = load_walk_forward()
    skill_df = load_skill()
    pred_years = sorted(results_df["year"].unique())

    # Summary metrics
    ridge_avg = results_df[results_df["model"]=="RidgeCV"]["mae"].mean()
    rf_avg    = results_df[results_df["model"]=="RandomForest"]["mae"].mean()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ridge Avg MAE", f"${ridge_avg:.2f}", "7-year average")
    col2.metric("RF Avg MAE",    f"${rf_avg:.2f}",    "best model")
    col3.metric("Ridge Skill vs DA", "+49%", "beats industry baseline")
    col4.metric("RF Skill vs DA",    "+57%", "best skill score")

    st.markdown("---")

    # MAE by year
    col1, col2 = st.columns(2)

    with col1:
        st.caption("Lower MAE is better. Gray dashed line = DA price baseline (what industry uses today).")
        fig = go.Figure()
        if skill_df is not None:
            fig.add_trace(go.Scatter(
                x=skill_df["year"], y=skill_df["da_mae"],
                name="DA Price (industry baseline)",
                mode="lines+markers",
                line=dict(color="gray", width=2, dash="dot"),
                marker=dict(size=7, symbol="diamond")
            ))
        for model, color in [("RidgeCV","#1f77b4"),("RandomForest","#ff7f0e")]:
            sub = results_df[results_df["model"]==model].sort_values("year")
            fig.add_trace(go.Scatter(
                x=sub["year"], y=sub["mae"],
                name=model, mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=8)
            ))
        fig.add_annotation(
            x=2022,
            y=results_df[results_df["model"]=="RidgeCV"].set_index("year").loc[2022,"mae"],
            text="2022 Energy Crisis",
            showarrow=True, arrowhead=2,
            ax=50, ay=-50, font=dict(color="red", size=10)
        )
        fig.update_layout(
            title="MAE by Year vs DA Baseline",
            xaxis_title="Prediction Year", yaxis_title="MAE ($/MWh)",
            height=380, hovermode="x unified",
            xaxis=dict(tickmode="linear", dtick=1),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if skill_df is not None:
            st.caption("Skill score = % improvement over DA price. Higher = better. 0% means same as industry baseline.")
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=skill_df["year"], y=skill_df["ridge_skill"],
                name="Ridge", marker_color="#1f77b4", opacity=0.85,
                text=skill_df["ridge_skill"].apply(lambda x: f"+{x:.0f}%"),
                textposition="outside"
            ))
            fig.add_trace(go.Bar(
                x=skill_df["year"], y=skill_df["rf_skill"],
                name="RandomForest", marker_color="#ff7f0e", opacity=0.85,
                text=skill_df["rf_skill"].apply(lambda x: f"+{x:.0f}%"),
                textposition="outside"
            ))
            fig.add_hline(
                y=0,
                line=dict(color="red", width=2, dash="dash"),
                annotation_text="0% = no improvement over DA price",
                annotation_font_color="red",
                annotation_position="bottom right"
            )
            fig.update_layout(
                title="Skill Score vs DA Price Baseline",
                yaxis_title="Improvement over DA Price (%)",
                barmode="group", height=380,
                xaxis=dict(tickmode="linear", dtick=1),
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)


    # Time series
    st.subheader("Actual vs Predicted — Full Walk-Forward Period")
    year_range = st.slider("Year range", int(min(pred_years)),
                           int(max(pred_years)),
                           (int(min(pred_years)), int(max(pred_years))))

    mask = ((preds_df.index.year >= year_range[0]) &
            (preds_df.index.year <= year_range[1]))
    sub  = preds_df[mask]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sub.index, y=sub["actual"],
                              name="Actual", line=dict(color="black", width=1)))
    fig.add_trace(go.Scatter(x=sub.index, y=sub["RidgeCV"],
                              name="Ridge", line=dict(color="#1f77b4", width=1, dash="dash")))
    fig.add_trace(go.Scatter(x=sub.index, y=sub["RandomForest"],
                              name="RandomForest", line=dict(color="#ff7f0e", width=1)))
    fig.add_hline(y=SPIKE_THRESH, line=dict(color="red", width=1, dash="dot"),
                  annotation_text="Spike threshold")
    fig.update_layout(title="Actual vs Predicted", yaxis_title="$/MWh",
                      yaxis_range=[-50, 500], height=380, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # Results table
    st.subheader("Year-by-Year Results")
    rows = []
    for yr in pred_years:
        r = results_df[results_df["year"]==yr]
        rr = r[r["model"]=="RidgeCV"].iloc[0]
        rf = r[r["model"]=="RandomForest"].iloc[0]
        row = {"Year": int(yr),
               "Ridge MAE ($)": round(rr["mae"], 2),
               "RF MAE ($)":    round(rf["mae"], 2),
               "Ridge R²":      round(rr["r2"], 3),
               "RF R²":         round(rf["r2"], 3)}
        if skill_df is not None:
            sk = skill_df[skill_df["year"]==yr]
            if len(sk):
                row["Ridge Skill%"] = f"{sk['ridge_skill'].values[0]:+.1f}%"
                row["RF Skill%"]    = f"{sk['rf_skill'].values[0]:+.1f}%"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.title("🏆 Full Model Comparison")
    st.caption("ML vs Deep Learning vs Industry Baseline")

    leaderboard = pd.DataFrame([
        {"Model": "Dense NN",              "Type": "Deep Learning", "MAE ($)": 3.62,  "Dir Acc %": "—",    "Skill vs DA %": "—",    "Notes": "Best DL — no sequences"},
        {"Model": "RandomForest",          "Type": "ML",            "MAE ($)": 5.34,  "Dir Acc %": "79.8", "Skill vs DA %": "+57.3","Notes": "✅ Best overall"},
        {"Model": "RidgeCV",               "Type": "ML",            "MAE ($)": 5.89,  "Dir Acc %": "74.7", "Skill vs DA %": "+49.0","Notes": "✅ Most robust in crisis"},
        {"Model": "XGBoost",               "Type": "ML",            "MAE ($)": 5.95,  "Dir Acc %": "79.0", "Skill vs DA %": "+51.2","Notes": "Good directional accuracy"},
        {"Model": "GRU (seq=24h)",         "Type": "Deep Learning", "MAE ($)": 8.42,  "Dir Acc %": "—",    "Skill vs DA %": "—",    "Notes": "❌ Worse than Ridge"},
        {"Model": "LSTM (seq=24h)",        "Type": "Deep Learning", "MAE ($)": 8.62,  "Dir Acc %": "—",    "Skill vs DA %": "—",    "Notes": "❌ Long history doesn't help"},
        {"Model": "LSTM (seq=168h)",       "Type": "Deep Learning", "MAE ($)": 8.65,  "Dir Acc %": "—",    "Skill vs DA %": "—",    "Notes": "❌ Weekly lag no benefit"},
        {"Model": "GRU (seq=168h)",        "Type": "Deep Learning", "MAE ($)": 8.65,  "Dir Acc %": "—",    "Skill vs DA %": "—",    "Notes": "❌ Same as 24h"},
        {"Model": "Transformer (seq=24h)", "Type": "Deep Learning", "MAE ($)": 9.11,  "Dir Acc %": "—",    "Skill vs DA %": "—",    "Notes": "❌ Needs more data"},
        {"Model": "Lag-1h",                "Type": "Baseline",      "MAE ($)": 11.10, "Dir Acc %": "0.0",  "Skill vs DA %": "+8.9", "Notes": "Naive persistence"},
        {"Model": "DA Price",              "Type": "Baseline",      "MAE ($)": 12.18, "Dir Acc %": "65.1", "Skill vs DA %": "0.0",  "Notes": "Industry reference"},
    ])

    st.dataframe(leaderboard, hide_index=True, use_container_width=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("MAE Comparison")
        lb_sorted = leaderboard.sort_values("MAE ($)", ascending=True)
        colors = ["#ff7f0e" if m=="RandomForest" else
                  "#1f77b4" if m=="RidgeCV" else
                  "#d62728" if t=="Deep Learning" else
                  "#999999"
                  for m, t in zip(lb_sorted["Model"], lb_sorted["Type"])]
        fig = go.Figure(go.Bar(
            x=lb_sorted["MAE ($)"], y=lb_sorted["Model"],
            orientation="h", marker_color=colors,
            text=lb_sorted["MAE ($)"].apply(lambda x: f"${x:.2f}"),
            textposition="outside"
        ))
        fig.add_vline(x=12.18, line=dict(color="gray", dash="dot"),
                      annotation_text="DA baseline $12.18")
        fig.update_layout(height=400, xaxis_title="MAE ($/MWh)",
                          margin=dict(l=150))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Key Findings")
        st.success(
            "**Finding 1 — ML beats industry baseline by 49–57%**\n\n"
            "Both Ridge and RandomForest significantly outperform the "
            "day-ahead price (the standard industry reference)."
        )
        st.warning(
            "**Finding 2 — Ridge most robust during 2022 Energy Crisis**\n\n"
            "During the European energy crisis, Ridge degraded least "
            "(skill +47%) vs RandomForest (+29%). "
            "Simpler models are more robust under extreme conditions."
        )
        st.error(
            "**Finding 3 — Deep Learning consistently underperforms**\n\n"
            "LSTM, GRU, and Transformer all score MAE ~8-9 dollars, "
            "nearly 2x worse than Ridge (5.89 dollars). "
            "Illinois LMP is driven by concurrent hub prices, "
            "not long temporal sequences."
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: FEATURE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.title("🔍 Feature Analysis")
    st.caption("What drives Illinois LMP?")

    features = {
        "da_ILLINOIS.HUB":     14.66,
        "da_INDIANA.HUB":      10.00,
        "act_MICHIGAN.HUB":     6.40,
        "act_INDIANA.HUB":      5.86,
        "da_ARKANSAS.HUB":      4.03,
        "act_MINN.HUB":         2.99,
        "da_MINN.HUB":          2.35,
        "ForecastedLoad":       2.00,
        "lmp_act_lag_1h":       1.42,
        "month_cos":            1.26,
        "da_MICHIGAN.HUB":      1.18,
        "lmp_act_roll24_std":   1.05,
        "lmp_act_lag_24h":      0.89,
        "lmp_act_roll24_mean":  0.74,
        "hour_cos":             0.68,
    }

    fi_df = pd.DataFrame(list(features.items()),
                         columns=["Feature","Importance"]
                         ).sort_values("Importance", ascending=True)

    def feat_color(f):
        if f.startswith("da_"):        return "#1f77b4"
        if f.startswith("act_"):       return "#ff7f0e"
        if "lag" in f or "roll" in f:  return "#2ca02c"
        if "Load" in f:                return "#d62728"
        return "#9467bd"

    colors = [feat_color(f) for f in fi_df["Feature"]]

    fig = go.Figure(go.Bar(
        x=fi_df["Importance"], y=fi_df["Feature"],
        orientation="h", marker_color=colors,
        text=fi_df["Importance"].apply(lambda x: f"{x:.2f}"),
        textposition="outside"
    ))
    fig.update_layout(
        title="Ridge Feature Importance (|Coefficient|)",
        xaxis_title="|Coefficient|",
        height=480, margin=dict(l=180)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Legend
    col1, col2, col3, col4 = st.columns(4)
    col1.markdown("🔵 **Day-Ahead Hub Prices** — dominant signal")
    col2.markdown("🟠 **Actual Hub Prices** — regional market coupling")
    col3.markdown("🟢 **Lag/Rolling Features** — short-term history")
    col4.markdown("🔴 **Load** — demand-driven adjustment")

    st.markdown("---")
    st.subheader("Weather Feature Contribution")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Weather % of total importance", "2.3%",
                  "via permutation importance on test set")
        st.markdown("""
        12 weather variables were tested:
        temperature, humidity, wind, precipitation, solar radiation.

        **Result:** Weather explains only **2.3%** of predictive power.

        **Why?** Weather impacts are already captured indirectly by:
        - `ForecastedLoad` (demand reflects weather)
        - `hour_sin/cos` (diurnal temperature cycles)
        - `month_sin/cos` (seasonal patterns)
        """)

    with col2:
        # Weather permutation importance
        weather_feats = {
            "T2MDEW (Dew Point)": 0.0108,
            "T2M (Temperature)":  0.0090,
            "RH2M (Humidity)":    0.0031,
            "WS10M (Wind Speed)": 0.0021,
            "QV2M (Spec. Humidity)": 0.0008,
            "Solar Radiation":    0.0006,
            "Pressure":           0.0002,
            "Wind Direction":     0.0001,
            "Precipitation":     -0.0001,
            "U10M Wind":         -0.0001,
            "V10M Wind":         -0.0002,
        }
        wf_df = pd.DataFrame(list(weather_feats.items()),
                             columns=["Feature","Drop in R²"]
                             ).sort_values("Drop in R²", ascending=True)
        fig = go.Figure(go.Bar(
            x=wf_df["Drop in R²"], y=wf_df["Feature"],
            orientation="h",
            marker_color=["#2ca02c" if v > 0 else "#d62728"
                          for v in wf_df["Drop in R²"]]
        ))
        fig.add_vline(x=0, line=dict(color="black", width=1))
        fig.update_layout(title="Weather Permutation Importance",
                          xaxis_title="Drop in R² when shuffled",
                          height=360, margin=dict(l=160))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Why Hub Prices Dominate")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Cross-Hub Market Coupling**

        MISO is an interconnected electricity market.
        Illinois Hub LMP is co-determined with Indiana, Michigan,
        and Minnesota hubs in the same settlement interval.

        Cross-hub price signals capture congestion, generation mix,
        and demand simultaneously — all in a single feature.
        """)
    with col2:
        st.markdown("""
        **Why LSTM/GRU Failed**

        LSTM exploits long temporal dependencies.
        But Illinois LMP is driven by *current-hour* market conditions.

        The 1-hour lag feature captures all useful autocorrelation.
        Longer sequences (24h, 168h) add noise, not signal — confirmed
        by near-identical results for seq=24h vs seq=168h.
        """)