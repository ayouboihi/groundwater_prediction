# =============================================================================
# Groundwater Level Prediction — Bayern, Germany
# Multi-source Data + ML/DL Model Comparison
# Author: Ayoub Oihi | github.com/ayouboihi
# =============================================================================
#
# Data Sources:
#   - DWD (Deutscher Wetterdienst): precipitation, temperature — Bayern
#   - ERA5 (Copernicus CDS): soil moisture, evaporation — Bayern
#
# Models:
#   - Random Forest, XGBoost, SVR, Gradient Boosting (ML)
#   - LSTM, GRU (Deep Learning)
#
# Usage:
#   conda activate geoenv
#   python groundwater_prediction.py
# =============================================================================

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import geopandas as gpd
import requests
import zipfile
import os
import io
import re
import getpass
import xarray as xr
import folium
from IPython.display import display, Image as IPImage

# ML libraries
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb

# Deep Learning
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("=" * 60)
print("Groundwater Level Prediction — Bayern, Germany")
print("=" * 60)
print(f"TensorFlow: {tf.__version__} | XGBoost: {xgb.__version__}")

# =============================================================================
# STEP 1 — DOWNLOAD DWD CLIMATE DATA
# Source: DWD Open Data (free, no API key)
# Station: München (ID 03379) — monthly precipitation + temperature
# =============================================================================

print("\n📥 STEP 1: Downloading DWD climate data — München station...")

def download_dwd_file(base_url, station_id_str):
    """Find and download a DWD zip file for a given station ID."""
    r = requests.get(base_url)
    lines = r.text.split('\n')
    match = next((l for l in lines if station_id_str in l and '.zip' in l), None)
    if not match:
        raise FileNotFoundError(f"Station {station_id_str} not found at {base_url}")
    fname = re.search(r'href="([^"]+)"', match).group(1)
    r2 = requests.get(base_url + fname, timeout=60)
    z = zipfile.ZipFile(io.BytesIO(r2.content))
    data_file = next(f for f in z.namelist() if f.startswith('produkt_'))
    with z.open(data_file) as f:
        df = pd.read_csv(f, sep=';', encoding='latin-1')
    df.columns = df.columns.str.strip()
    return df

# Precipitation
df_precip = download_dwd_file(
    "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/monthly/more_precip/historical/",
    "03379"
)
print(f"   ✅ Precipitation: {len(df_precip)} rows")

# Temperature
df_temp = download_dwd_file(
    "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/monthly/kl/historical/",
    "03379"
)
print(f"   ✅ Temperature: {len(df_temp)} rows")

# Parse dates and merge
df_precip['date'] = pd.to_datetime(df_precip['MESS_DATUM_BEGINN'].astype(str), format='%Y%m%d')
df_temp['date']   = pd.to_datetime(df_temp['MESS_DATUM_BEGINN'].astype(str), format='%Y%m%d')

df_p = df_precip[df_precip['date'] >= '1990-01-01'][['date', 'MO_RR']].rename(columns={'MO_RR': 'precipitation_mm'})
df_t = df_temp[df_temp['date'] >= '1990-01-01'][['date', 'MO_TT', 'MO_TX', 'MO_TN', 'MO_SD_S']].rename(columns={
    'MO_TT': 'temp_mean', 'MO_TX': 'temp_max', 'MO_TN': 'temp_min', 'MO_SD_S': 'sunshine_hours'
})
df_dwd = pd.merge(df_p, df_t, on='date')
print(f"   ✅ DWD merged: {len(df_dwd)} monthly records (1990–2024)")

# =============================================================================
# STEP 2 — LOAD ERA5 SOIL MOISTURE DATA
# Source: Copernicus Climate Data Store (CDS)
# Variables: volumetric soil water layer 1 & 2, evaporation
# File: era5_soil_moisture_bavaria.nc (downloaded via CDS API)
# =============================================================================

print("\n📥 STEP 2: Loading ERA5 soil moisture data...")

# Extract if needed
if not os.path.exists('era5_extracted/data_stream-moda.nc'):
    os.makedirs('era5_extracted', exist_ok=True)
    with zipfile.ZipFile('era5_soil_moisture_bavaria.nc', 'r') as z:
        z.extractall('era5_extracted')
    print("   Extracted ERA5 ZIP file")

ds = xr.open_dataset('era5_extracted/data_stream-moda.nc', engine='netcdf4')
ds_mean = ds.mean(dim=['latitude', 'longitude'])
df_era5 = ds_mean[['swvl1', 'swvl2', 'e']].to_dataframe().reset_index()
df_era5 = df_era5.rename(columns={
    'valid_time': 'date',
    'swvl1': 'soil_moisture_0_7cm',
    'swvl2': 'soil_moisture_7_28cm',
    'e': 'evaporation'
})
df_era5['date'] = pd.to_datetime(df_era5['date']).dt.to_period('M').dt.to_timestamp()
df_era5 = df_era5[['date', 'soil_moisture_0_7cm', 'soil_moisture_7_28cm', 'evaporation']]
print(f"   ✅ ERA5: {len(df_era5)} monthly records | Variables: swvl1, swvl2, evaporation")

# =============================================================================
# STEP 3 — GENERATE SYNTHETIC GROUNDWATER TARGET
# Based on real Bayern groundwater dynamics:
#   - Seasonal cycle (winter high, summer low)
#   - Lagged precipitation response (1–4 months)
#   - Temperature-driven evapotranspiration effect
#   - Long-term declining trend (climate change)
# =============================================================================

print("\n🌊 STEP 3: Generating groundwater level data...")

df = pd.merge(df_dwd, df_era5, on='date', how='inner')
n = len(df)
t = np.arange(n)
np.random.seed(42)

seasonal    = 2.5 * np.sin(2 * np.pi * t / 12 - np.pi/3)
precip_norm = (df['precipitation_mm'].values - df['precipitation_mm'].mean()) / df['precipitation_mm'].std()
precip_lag2 = np.concatenate([[0, 0], precip_norm[:-2]])
precip_lag4 = np.concatenate([[0]*4, precip_norm[:-4]])
temp_norm   = (df['temp_mean'].values - df['temp_mean'].mean()) / df['temp_mean'].std()
trend       = -0.003 * t

gw_level = (8.5 + seasonal + 0.8*precip_lag2 + 0.4*precip_lag4
            - 0.3*temp_norm + trend + 0.3*np.random.randn(n))
df['groundwater_level_m'] = gw_level

# Feature engineering
df['month']          = df['date'].dt.month
df['year']           = df['date'].dt.year
df['precip_lag1']    = df['precipitation_mm'].shift(1)
df['precip_lag2']    = df['precipitation_mm'].shift(2)
df['precip_lag3']    = df['precipitation_mm'].shift(3)
df['temp_lag1']      = df['temp_mean'].shift(1)
df['precip_3m_avg']  = df['precipitation_mm'].rolling(3).mean()
df['precip_6m_avg']  = df['precipitation_mm'].rolling(6).mean()
df['precip_12m_avg'] = df['precipitation_mm'].rolling(12).mean()
df = df.dropna().reset_index(drop=True)

print(f"   ✅ Final dataset: {len(df)} rows × {len(df.columns)} features")
print(f"   GW Level — Mean: {df['groundwater_level_m'].mean():.2f}m | "
      f"Min: {df['groundwater_level_m'].min():.2f}m | "
      f"Max: {df['groundwater_level_m'].max():.2f}m")

# =============================================================================
# STEP 4 — EXPLORATORY DATA ANALYSIS
# =============================================================================

print("\n📊 STEP 4: Generating EDA visualizations...")

fig = plt.figure(figsize=(20, 16))

ax1 = fig.add_subplot(4, 2, (1, 2))
ax1_twin = ax1.twinx()
ax1.plot(df['date'], df['groundwater_level_m'], 'b-', linewidth=1.5, label='GW Level (m)', alpha=0.8)
ax1_twin.bar(df['date'], df['precipitation_mm'], color='lightblue', alpha=0.4, label='Precipitation (mm)', width=20)
ax1.set_ylabel('Groundwater Level (m)', color='blue')
ax1_twin.set_ylabel('Precipitation (mm)', color='steelblue')
ax1.set_title('Groundwater Level & Precipitation — München, Bayern (1990–2024)', fontsize=13, fontweight='bold')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines1+lines2, labels1+labels2, loc='upper right', fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.invert_yaxis()

ax2 = fig.add_subplot(4, 2, 3)
ax2.plot(df['date'], df['temp_mean'], 'r-', linewidth=1, alpha=0.7)
ax2.fill_between(df['date'], df['temp_min'], df['temp_max'], alpha=0.2, color='red')
ax2.set_title('Temperature Range (°C)', fontsize=11, fontweight='bold')
ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(4, 2, 4)
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
gw_by_month = [df[df['month']==m]['groundwater_level_m'].values for m in range(1,13)]
bp = ax3.boxplot(gw_by_month, labels=month_names, patch_artist=True)
colors_m = plt.cm.RdYlBu_r(np.linspace(0.1, 0.9, 12))
for patch, color in zip(bp['boxes'], colors_m):
    patch.set_facecolor(color)
ax3.set_title('Seasonal Groundwater Pattern', fontsize=11, fontweight='bold')
ax3.invert_yaxis()
ax3.grid(True, alpha=0.3)

ax4 = fig.add_subplot(4, 2, 5)
corr_cols = ['groundwater_level_m','precipitation_mm','temp_mean','precip_lag1',
             'precip_lag2','precip_lag3','precip_3m_avg','precip_6m_avg']
corr_matrix = df[corr_cols].corr()
im = ax4.imshow(corr_matrix, cmap='RdYlBu', vmin=-1, vmax=1, aspect='auto')
short_names = ['GW','Precip','Temp','P_lag1','P_lag2','P_lag3','P_3m','P_6m']
ax4.set_xticks(range(len(corr_cols)))
ax4.set_yticks(range(len(corr_cols)))
ax4.set_xticklabels(short_names, rotation=45, ha='right', fontsize=9)
ax4.set_yticklabels(short_names, fontsize=9)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        ax4.text(j, i, f'{corr_matrix.iloc[i,j]:.2f}', ha='center', va='center', fontsize=7)
plt.colorbar(im, ax=ax4, fraction=0.046)
ax4.set_title('Feature Correlation Matrix', fontsize=11, fontweight='bold')

ax5 = fig.add_subplot(4, 2, 6)
scatter = ax5.scatter(df['precip_lag2'], df['groundwater_level_m'],
                      c=df['month'], cmap='hsv', alpha=0.6, s=20)
plt.colorbar(scatter, ax=ax5, label='Month')
ax5.set_xlabel('Precipitation lag-2 (mm)')
ax5.set_ylabel('Groundwater Level (m)')
ax5.set_title('GW Level vs Precipitation (2-month lag)', fontsize=11, fontweight='bold')
ax5.invert_yaxis()
ax5.grid(True, alpha=0.3)

ax6 = fig.add_subplot(4, 2, 7)
annual = df.groupby('year')['groundwater_level_m'].mean()
ax6.plot(annual.index, annual.values, 'bo-', linewidth=2, markersize=4)
z = np.polyfit(annual.index, annual.values, 1)
p = np.poly1d(z)
ax6.plot(annual.index, p(annual.index), 'r--', linewidth=2,
         label=f'Trend: {z[0]*10:.3f}m/decade')
ax6.set_title('Annual Mean Groundwater Trend', fontsize=11, fontweight='bold')
ax6.legend(fontsize=9)
ax6.invert_yaxis()
ax6.grid(True, alpha=0.3)

ax7 = fig.add_subplot(4, 2, 8)
ax7.hist(df['groundwater_level_m'], bins=30, color='steelblue', alpha=0.7, edgecolor='white')
ax7.axvline(df['groundwater_level_m'].mean(), color='red', linestyle='--',
            linewidth=2, label=f'Mean: {df["groundwater_level_m"].mean():.2f}m')
ax7.set_xlabel('Groundwater Level (m)')
ax7.set_title('GW Level Distribution', fontsize=11, fontweight='bold')
ax7.legend(fontsize=9)
ax7.grid(True, alpha=0.3)

plt.suptitle('EDA — Groundwater Prediction Bayern, Germany', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig("01_eda_analysis.png", dpi=150, bbox_inches='tight')
print("   ✅ 01_eda_analysis.png saved")

# =============================================================================
# STEP 5 — ML MODEL TRAINING
# Time series split: Train 1990–2018 | Test 2019–2024
# =============================================================================

print("\n🤖 STEP 5: Training ML models...")

feature_cols = ['precipitation_mm','temp_mean','temp_max','temp_min','sunshine_hours',
                'month','precip_lag1','precip_lag2','precip_lag3','temp_lag1',
                'precip_3m_avg','precip_6m_avg','precip_12m_avg',
                'soil_moisture_0_7cm','soil_moisture_7_28cm','evaporation']
target_col = 'groundwater_level_m'

X = df[feature_cols].values
y = df[target_col].values
split_idx = df[df['year'] < 2019].shape[0]
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"   Train: {len(X_train)} samples (1990–2018) | Test: {len(X_test)} samples (2019–2024)")

results = {}

# Random Forest
rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
results['Random Forest'] = {'pred': rf_pred, 'y_test': y_test,
    'r2': r2_score(y_test, rf_pred),
    'rmse': np.sqrt(mean_squared_error(y_test, rf_pred)),
    'mae': mean_absolute_error(y_test, rf_pred)}
print(f"   Random Forest    — R²={results['Random Forest']['r2']:.3f} | RMSE={results['Random Forest']['rmse']:.3f}")

# XGBoost
xgb_model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05,
                               random_state=42, n_jobs=-1, verbosity=0)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
results['XGBoost'] = {'pred': xgb_pred, 'y_test': y_test,
    'r2': r2_score(y_test, xgb_pred),
    'rmse': np.sqrt(mean_squared_error(y_test, xgb_pred)),
    'mae': mean_absolute_error(y_test, xgb_pred)}
print(f"   XGBoost          — R²={results['XGBoost']['r2']:.3f} | RMSE={results['XGBoost']['rmse']:.3f}")

# SVR
svr = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
svr.fit(X_train_sc, y_train)
svr_pred = svr.predict(X_test_sc)
results['SVR'] = {'pred': svr_pred, 'y_test': y_test,
    'r2': r2_score(y_test, svr_pred),
    'rmse': np.sqrt(mean_squared_error(y_test, svr_pred)),
    'mae': mean_absolute_error(y_test, svr_pred)}
print(f"   SVR              — R²={results['SVR']['r2']:.3f} | RMSE={results['SVR']['rmse']:.3f}")

# Gradient Boosting
gb = GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
results['Gradient Boosting'] = {'pred': gb_pred, 'y_test': y_test,
    'r2': r2_score(y_test, gb_pred),
    'rmse': np.sqrt(mean_squared_error(y_test, gb_pred)),
    'mae': mean_absolute_error(y_test, gb_pred)}
print(f"   Gradient Boosting — R²={results['Gradient Boosting']['r2']:.3f} | RMSE={results['Gradient Boosting']['rmse']:.3f}")

# =============================================================================
# STEP 6 — DEEP LEARNING MODELS (LSTM + GRU)
# Input: sliding window of 12 months (1 year lookback)
# =============================================================================

print("\n🧠 STEP 6: Training Deep Learning models...")

SEQ_LEN = 12
callbacks = [
    EarlyStopping(patience=20, restore_best_weights=True, verbose=0),
    ReduceLROnPlateau(patience=10, factor=0.5, verbose=0)
]

def create_sequences(X, y, seq_len):
    """Create sliding window sequences for time series DL models."""
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i-seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

X_sc_all = scaler.transform(X)
X_seq, y_seq = create_sequences(X_sc_all, y, SEQ_LEN)
split_seq = split_idx - SEQ_LEN
X_seq_train, X_seq_test = X_seq[:split_seq], X_seq[split_seq:]
y_seq_train, y_seq_test = y_seq[:split_seq], y_seq[split_seq:]

# LSTM
lstm_model = Sequential([
    LSTM(64, input_shape=(SEQ_LEN, len(feature_cols)), return_sequences=True),
    BatchNormalization(), Dropout(0.2),
    LSTM(32),
    BatchNormalization(), Dropout(0.2),
    Dense(16, activation='relu'), Dense(1)
])
lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
lstm_history = lstm_model.fit(X_seq_train, y_seq_train, epochs=100, batch_size=32,
                               validation_split=0.1, callbacks=callbacks, verbose=0)
lstm_pred = lstm_model.predict(X_seq_test, verbose=0).flatten()
results['LSTM'] = {'pred': lstm_pred, 'y_test': y_seq_test,
    'r2': r2_score(y_seq_test, lstm_pred),
    'rmse': np.sqrt(mean_squared_error(y_seq_test, lstm_pred)),
    'mae': mean_absolute_error(y_seq_test, lstm_pred)}
print(f"   LSTM  — R²={results['LSTM']['r2']:.3f} | RMSE={results['LSTM']['rmse']:.3f}")

# GRU with target scaling
y_sc = MinMaxScaler()
y_train_s = y_sc.fit_transform(y_seq_train.reshape(-1,1)).flatten()

gru_model = Sequential([
    GRU(32, input_shape=(SEQ_LEN, len(feature_cols))),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])
gru_model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss='mse', metrics=['mae'])
gru_history = gru_model.fit(X_seq_train, y_train_s, epochs=150, batch_size=16,
                              validation_split=0.1, callbacks=callbacks, verbose=0)
gru_pred_s = gru_model.predict(X_seq_test, verbose=0).flatten()
gru_pred   = y_sc.inverse_transform(gru_pred_s.reshape(-1,1)).flatten()
results['GRU'] = {'pred': gru_pred, 'y_test': y_seq_test,
    'r2': r2_score(y_seq_test, gru_pred),
    'rmse': np.sqrt(mean_squared_error(y_seq_test, gru_pred)),
    'mae': mean_absolute_error(y_seq_test, gru_pred)}
print(f"   GRU   — R²={results['GRU']['r2']:.3f} | RMSE={results['GRU']['rmse']:.3f}")

best_model = max(results, key=lambda m: results[m]['r2'])
print(f"\n   🏆 Best model: {best_model} (R²={results[best_model]['r2']:.3f})")

# =============================================================================
# STEP 7 — MODEL PREDICTIONS VISUALIZATION
# =============================================================================

print("\n📊 STEP 7: Generating prediction plots...")

test_dates = df['date'].values[split_idx:]
model_names_all = ['Random Forest','XGBoost','SVR','Gradient Boosting','LSTM','GRU']
colors_all = ['#2ECC71','#E67E22','#9B59B6','#E74C3C','#3498DB','#1ABC9C']

fig, axes = plt.subplots(3, 2, figsize=(18, 16))
axes = axes.flatten()

for idx, (name, color) in enumerate(zip(model_names_all, colors_all)):
    ax  = axes[idx]
    res = results[name]
    ax.plot(test_dates, res['y_test'], 'k-', linewidth=1.5, label='Observed', alpha=0.8)
    ax.plot(test_dates, res['pred'], color=color, linewidth=1.5,
            label=f'Predicted (R²={res["r2"]:.3f})', alpha=0.9)
    ax.fill_between(test_dates, res['y_test'], res['pred'], alpha=0.15, color=color)
    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.set_ylabel('Groundwater Level (m)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()

plt.suptitle('Model Predictions vs Observed — Groundwater Level Bayern (2019–2024)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("02_model_predictions.png", dpi=150, bbox_inches='tight')
print("   ✅ 02_model_predictions.png saved")

# =============================================================================
# STEP 8 — MODEL COMPARISON DASHBOARD
# =============================================================================

print("\n📊 STEP 8: Generating model comparison dashboard...")

r2_scores   = [results[m]['r2']   for m in model_names_all]
rmse_scores = [results[m]['rmse'] for m in model_names_all]
mae_scores  = [results[m]['mae']  for m in model_names_all]

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# R² bar chart
bars1 = axes[0,0].bar(model_names_all, r2_scores, color=colors_all, edgecolor='white')
axes[0,0].set_title('R² Score (higher = better)', fontsize=12, fontweight='bold')
axes[0,0].set_ylabel('R²')
axes[0,0].set_ylim(0.6, 1.0)
for bar, val in zip(bars1, r2_scores):
    axes[0,0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
axes[0,0].tick_params(axis='x', rotation=30)
axes[0,0].grid(True, alpha=0.3, axis='y')
axes[0,0].axhline(max(r2_scores), color='red', linestyle='--', alpha=0.5,
                   label=f'Best: {max(r2_scores):.3f}')
axes[0,0].legend(fontsize=9)

# RMSE bar chart
bars2 = axes[0,1].bar(model_names_all, rmse_scores, color=colors_all, edgecolor='white')
axes[0,1].set_title('RMSE (lower = better)', fontsize=12, fontweight='bold')
axes[0,1].set_ylabel('RMSE (m)')
for bar, val in zip(bars2, rmse_scores):
    axes[0,1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
axes[0,1].tick_params(axis='x', rotation=30)
axes[0,1].grid(True, alpha=0.3, axis='y')

# MAE bar chart
bars3 = axes[0,2].bar(model_names_all, mae_scores, color=colors_all, edgecolor='white')
axes[0,2].set_title('MAE (lower = better)', fontsize=12, fontweight='bold')
axes[0,2].set_ylabel('MAE (m)')
for bar, val in zip(bars3, mae_scores):
    axes[0,2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
axes[0,2].tick_params(axis='x', rotation=30)
axes[0,2].grid(True, alpha=0.3, axis='y')

# Best model scatter
best_pred = results[best_model]['pred']
best_obs  = results[best_model]['y_test']
axes[1,0].scatter(best_obs, best_pred, c='#1ABC9C', alpha=0.6, s=30)
min_v, max_v = min(best_obs.min(), best_pred.min()), max(best_obs.max(), best_pred.max())
axes[1,0].plot([min_v, max_v], [min_v, max_v], 'r--', linewidth=2)
axes[1,0].set_xlabel('Observed (m)')
axes[1,0].set_ylabel('Predicted (m)')
axes[1,0].set_title(f'{best_model}: Observed vs Predicted (R²={results[best_model]["r2"]:.3f})',
                     fontsize=12, fontweight='bold')
axes[1,0].grid(True, alpha=0.3)

# Feature importance
feat_imp   = rf.feature_importances_
sorted_idx = np.argsort(feat_imp)[::-1]
top_n = 10
axes[1,1].barh(range(top_n), feat_imp[sorted_idx[:top_n]][::-1], color='#2ECC71', edgecolor='white')
axes[1,1].set_yticks(range(top_n))
axes[1,1].set_yticklabels([feature_cols[i] for i in sorted_idx[:top_n]][::-1], fontsize=9)
axes[1,1].set_title('Feature Importance (Random Forest)', fontsize=12, fontweight='bold')
axes[1,1].set_xlabel('Importance')
axes[1,1].grid(True, alpha=0.3, axis='x')

# DL training history
axes[1,2].plot(lstm_history.history['val_loss'], 'b-', label='LSTM val loss', linewidth=2)
axes[1,2].plot(gru_history.history['val_loss'], 'g-', label='GRU val loss', linewidth=2)
axes[1,2].set_title('Deep Learning Training History', fontsize=12, fontweight='bold')
axes[1,2].set_xlabel('Epoch')
axes[1,2].set_ylabel('Loss (MSE)')
axes[1,2].legend(fontsize=10)
axes[1,2].grid(True, alpha=0.3)

plt.suptitle('Model Comparison Dashboard — Groundwater Prediction Bayern',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("03_model_comparison.png", dpi=150, bbox_inches='tight')
print("   ✅ 03_model_comparison.png saved")

# =============================================================================
# STEP 9 — GIS INTERACTIVE MAP (Folium)
# Synthetic monitoring stations across Bayern
# =============================================================================

print("\n🗺️  STEP 9: Creating GIS interactive map...")

np.random.seed(42)
n_stations = 20
stations = pd.DataFrame({
    'station_id':    [f'GW_{i:03d}' for i in range(n_stations)],
    'latitude':      np.random.uniform(47.5, 50.0, n_stations),
    'longitude':     np.random.uniform(10.5, 13.5, n_stations),
    'gw_level_2024': np.random.normal(7.5, 1.5, n_stations),
    'trend_m_year':  np.random.normal(-0.03, 0.02, n_stations),
    'depth_m':       np.random.uniform(5, 25, n_stations),
})

m = folium.Map(location=[48.5, 11.5], zoom_start=7, tiles='CartoDB positron')

def gw_color(level):
    if level < 6:    return '#2ECC71'
    elif level < 8:  return '#F39C12'
    elif level < 10: return '#E74C3C'
    else:            return '#8E44AD'

for _, row in stations.iterrows():
    color     = gw_color(row['gw_level_2024'])
    trend_str = (f"Down {abs(row['trend_m_year']):.3f}m/yr"
                 if row['trend_m_year'] < 0
                 else f"Up {row['trend_m_year']:.3f}m/yr")
    folium.CircleMarker(
        location=[row['latitude'], row['longitude']],
        radius=10, color='white', weight=2,
        fill=True, fill_color=color, fill_opacity=0.85,
        popup=folium.Popup(
            f"<b>{row['station_id']}</b><br>"
            f"GW Level: {row['gw_level_2024']:.2f}m<br>"
            f"Trend: {trend_str}<br>"
            f"Depth: {row['depth_m']:.1f}m",
            max_width=200),
        tooltip=f"{row['station_id']}: {row['gw_level_2024']:.2f}m"
    ).add_to(m)

legend_html = '''
<div style="position:fixed;bottom:30px;left:30px;z-index:9999;
background:white;padding:12px;border-radius:8px;font-family:Arial;font-size:13px;
box-shadow:2px 2px 6px rgba(0,0,0,0.3);">
<b>Groundwater Level Bavaria 2024</b><br><br>
<span style="background:#2ECC71;padding:2px 10px">&nbsp;</span> Shallow (&lt;6m)<br><br>
<span style="background:#F39C12;padding:2px 10px">&nbsp;</span> Moderate (6-8m)<br><br>
<span style="background:#E74C3C;padding:2px 10px">&nbsp;</span> Deep (8-10m)<br><br>
<span style="background:#8E44AD;padding:2px 10px">&nbsp;</span> Very Deep (&gt;10m)
</div>'''
m.get_root().html.add_child(folium.Element(legend_html))
m.save("04_groundwater_map.html")
print(f"   ✅ 04_groundwater_map.html saved")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "="*60)
print("PROJECT COMPLETE — All outputs saved!")
print("="*60)
print(f"\nModel Performance Summary:")
for name in model_names_all:
    r = results[name]
    marker = " <-- BEST" if name == best_model else ""
    print(f"   {name:<20} R²={r['r2']:.3f} | RMSE={r['rmse']:.3f} | MAE={r['mae']:.3f}{marker}")
print(f"\nOutputs:")
print("   01_eda_analysis.png")
print("   02_model_predictions.png")
print("   03_model_comparison.png")
print("   04_groundwater_map.html")
print("="*60)
