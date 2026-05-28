"""
04a_fetch_weather.py
====================
Fetch fresh weather data from NASA POWER API for Illinois cities.
Aligned exactly with our cleaned dataset date range.

Usage:
    python 04a_fetch_weather.py

Note: NASA POWER API is free, no API key needed.
      Takes ~5-10 min due to API rate limits.
"""

import pandas as pd
import numpy as np
import requests
import io
import os
import time

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE     = "/Users/viswanathv/IE434 - Energy Prices in Illinois (Deep Dive 2)/Data Extraction"
CLEANED  = os.path.join(BASE, "cleaned")
OUT      = os.path.join(BASE, "weather_raw")
os.makedirs(OUT, exist_ok=True)

SEP = "=" * 70
def log(msg): print(f"\n{SEP}\n  {msg}\n{SEP}")

# ── Illinois cities (same as original) ────────────────────────────────────────
CITIES = {
    "Chicago":     {"lat": 41.88, "lon": -87.63},
    "Rockford":    {"lat": 42.27, "lon": -89.09},
    "RockIsland":  {"lat": 41.49, "lon": -90.57},
    "Peoria":      {"lat": 40.69, "lon": -89.59},
    "Bloomington": {"lat": 40.48, "lon": -88.99},
    "Springfield": {"lat": 39.80, "lon": -89.65},
    "Champaign":   {"lat": 40.12, "lon": -88.24},
    "Quincy":      {"lat": 39.94, "lon": -91.41},
    "Belleville":  {"lat": 38.52, "lon": -89.99},
    "Carbondale":  {"lat": 37.73, "lon": -89.22},
}

# ── Weather parameters ────────────────────────────────────────────────────────
PARAMS = [
    "T2M",            # Temperature at 2m (°C)
    "T2MDEW",         # Dew point at 2m (°C)
    "T2MWET",         # Wet bulb temperature (°C)
    "RH2M",           # Relative humidity (%)
    "PS",             # Surface pressure (kPa)
    "QV2M",           # Specific humidity (kg/kg)
    "WS10M",          # Wind speed at 10m (m/s)
    "WD10M",          # Wind direction at 10m (deg)
    "U10M",           # Eastward wind at 10m (m/s)
    "V10M",           # Northward wind at 10m (m/s)
    "PRECTOTCORR",    # Precipitation (mm/hr)
    "ALLSKY_SFC_SW_DWN",  # Solar radiation (W/m²)
]

POWER_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Get exact date range from cleaned dataset
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 1: Get date range from cleaned dataset")

df_clean = pd.read_pickle(os.path.join(CLEANED, "illinois_lmp_cleaned.pkl"))
start_date = df_clean.index.min().date()
end_date   = df_clean.index.max().date()

print(f"  Cleaned dataset range: {start_date} → {end_date}")
print(f"  Rows: {len(df_clean):,}")
del df_clean  # free memory


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: Fetch weather per city
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 2: Fetch weather from NASA POWER API")

def fetch_city(city_name, lat, lon, start, end, params, retries=3):
    """Fetch hourly NASA POWER data for one city."""
    start_str = start.strftime("%Y%m%d")
    end_str   = end.strftime("%Y%m%d")

    query = {
        "parameters": ",".join(params),
        "community":  "RE",
        "longitude":  lon,
        "latitude":   lat,
        "start":      start_str,
        "end":        end_str,
        "format":     "CSV",
        "time-standard": "UTC",
    }

    for attempt in range(1, retries+1):
        try:
            print(f"    {city_name} (attempt {attempt})...", end=" ", flush=True)
            resp = requests.get(POWER_URL, params=query, timeout=180)
            resp.raise_for_status()

            # Skip everything up to and including -END HEADER-
            # Data starts on the next line with YEAR,MO,DY,HR,...
            lines = resp.text.splitlines()
            end_header_idx = next(
                (i for i, line in enumerate(lines)
                 if "-END HEADER-" in line),
                None
            )
            if end_header_idx is None:
                raise ValueError("Could not find -END HEADER- in NASA POWER response")
            csv_text = "\n".join(lines[end_header_idx + 1:])
            df = pd.read_csv(io.StringIO(csv_text))

            # Build timestamp from YEAR/MO/DY/HR columns
            dt_str = (
                df["YEAR"].astype(str) + "-" +
                df["MO"].astype(str).str.zfill(2) + "-" +
                df["DY"].astype(str).str.zfill(2) + " " +
                df["HR"].astype(str).str.zfill(2) + ":00:00"
            )
            # Parse UTC → Eastern time (no DST ambiguity issues)
            dt_utc = pd.to_datetime(dt_str, utc=True)
            dt_est = dt_utc.dt.tz_convert("America/Chicago").dt.tz_localize(None)
            df["Timestamp"] = dt_est

            # Keep only Timestamp + weather params
            keep = ["Timestamp"] + params
            df = df[[c for c in keep if c in df.columns]].copy()

            # Rename to include city
            df = df.rename(columns={p: f"{p}_{city_name}" for p in params})
            print(f"✅ {len(df):,} rows")
            return df

        except Exception as e:
            print(f"❌ {e}")
            if attempt < retries:
                print(f"    Retrying in 30s...")
                time.sleep(30)

    print(f"    ⚠ Failed after {retries} attempts — skipping {city_name}")
    return None


city_dfs = []
for city_name, coords in CITIES.items():
    df_city = fetch_city(
        city_name, coords["lat"], coords["lon"],
        start_date, end_date, PARAMS
    )
    if df_city is not None:
        city_dfs.append(df_city)
    time.sleep(2)  # be polite to the API

print(f"\n  Successfully fetched: {len(city_dfs)}/{len(CITIES)} cities")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: Merge cities and compute Illinois average
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 3: Merge cities and compute Illinois-wide averages")

# Outer join all cities on Timestamp
df_weather = city_dfs[0]
for df_city in city_dfs[1:]:
    df_weather = df_weather.merge(df_city, on="Timestamp", how="outer")

df_weather = df_weather.sort_values("Timestamp").reset_index(drop=True)
print(f"  Combined shape: {df_weather.shape}")

# Compute Illinois average per parameter
city_names = [c for c in CITIES.keys() if any(f"{p}_{c}" in df_weather.columns for p in PARAMS)]

for p in PARAMS:
    city_cols = [f"{p}_{c}" for c in city_names if f"{p}_{c}" in df_weather.columns]
    if city_cols:
        df_weather[f"{p}_IL_avg"] = df_weather[city_cols].mean(axis=1)

# Keep only Timestamp + IL averages
avg_cols = ["Timestamp"] + [f"{p}_IL_avg" for p in PARAMS
                             if f"{p}_IL_avg" in df_weather.columns]
df_avg = df_weather[avg_cols].copy()

print(f"  Illinois averages shape: {df_avg.shape}")
print(f"  Weather columns: {[c for c in df_avg.columns if c != 'Timestamp']}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: Save
# ══════════════════════════════════════════════════════════════════════════════
log("STEP 4: Save raw weather data")

out_path = os.path.join(OUT, "illinois_weather_raw.csv")
df_avg.to_csv(out_path, index=False)

print(f"  Saved → {out_path}")
print(f"  Shape : {df_avg.shape}")
print(f"  Range : {df_avg['Timestamp'].min()} → {df_avg['Timestamp'].max()}")
print(f"\n  Missing values:")
print(df_avg.isna().sum()[df_avg.isna().sum() > 0])

log("WEATHER FETCH COMPLETE — run 04b_weather_modeling.py next")