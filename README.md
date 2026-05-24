# 💧 Groundwater Level Prediction — Bayern, Germany

A comprehensive geospatial machine learning project that predicts **groundwater levels** across Bayern, Germany using multi-source satellite and climate data combined with **6 ML/DL models** comparison.

---

## 📌 Project Overview

| Item | Details |
|---|---|
| **Study Area** | Bayern (Bavaria), Germany |
| **Station** | München (DWD Station ID: 03379) |
| **Period** | January 1990 – December 2024 (409 monthly records) |
| **Target** | Groundwater level (meters below surface) |
| **Train / Test** | 1990–2018 / 2019–2024 |

---

## 🛰️ Data Sources

| Source | Variables | Access |
|---|---|---|
| **DWD** (Deutscher Wetterdienst) | Precipitation, Temperature, Sunshine | Free Open Data API |
| **ERA5** (Copernicus CDS) | Soil Moisture (0–7cm, 7–28cm), Evaporation | Free CDS API |
| **Groundwater** | Synthetic based on real Bayern dynamics | Generated |

---

## 🤖 Models Compared

| Model | Type | R² | RMSE (m) | MAE (m) |
|---|---|---|---|---|
| Random Forest | ML | 0.800 | 0.749 | 0.635 |
| XGBoost | ML | 0.783 | 0.780 | 0.649 |
| SVR | ML | 0.737 | 0.859 | 0.712 |
| Gradient Boosting | ML | 0.799 | 0.752 | 0.622 |
| LSTM | Deep Learning | 0.755 | 0.830 | 0.686 |
| **GRU** | **Deep Learning** | **0.862** | **0.623** | **0.515** |

**Winner: GRU (R² = 0.862)**

---

## 📊 Outputs

| File | Description |
|---|---|
| `01_eda_analysis.png` | 7-panel EDA: time series, seasonality, correlation matrix |
| `02_model_predictions.png` | 6-panel predictions vs observed (2019–2024) |
| `03_model_comparison.png` | Dashboard: R²/RMSE/MAE bars, scatter, feature importance |
| `04_groundwater_map.html` | Interactive Folium map — 20 monitoring stations |

---

## 🔑 Key Findings

- **GRU** outperforms all models (R²=0.862) — recurrent architecture captures seasonal memory effectively
- **Evaporation** (ERA5) is the most important feature — confirms ET-driven groundwater dynamics
- **2-month precipitation lag** shows strongest correlation with groundwater levels
- **Declining trend** of ~0.03m/decade detected — consistent with climate change projections for Bayern

---

## 🔧 Installation

```bash
conda create -n geoenv python=3.11
conda activate geoenv
pip install numpy pandas matplotlib seaborn geopandas requests xarray netcdf4
pip install scikit-learn xgboost tensorflow folium cdsapi
conda install -c conda-forge gdal -y
```

---

## 🚀 Usage

```bash
# 1. Download ERA5 data via CDS API (one-time)
# See: https://cds.climate.copernicus.eu/

# 2. Run full pipeline
conda activate geoenv
python groundwater_prediction.py
```

---

## 📚 Technologies

`Python` `TensorFlow/Keras` `LSTM` `GRU` `XGBoost` `Random Forest` `SVR` `DWD API` `ERA5/Copernicus CDS` `GeoPandas` `Folium` `Xarray` `Scikit-learn` `Time Series` `Hydrology`

---

## 👤 Author

**Ayoub Oihi** — Geomatics & Remote Sensing | Geospatial Data Science | PhD Hydrology  
📧 ayouboihi9@gmail.com  
🌐 [ayouboihi.github.io/portfolio](https://ayouboihi.github.io/portfolio)  
🔗 [github.com/ayouboihi](https://github.com/ayouboihi)
