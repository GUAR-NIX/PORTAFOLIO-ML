🇺🇸 **English** · 🇪🇸 [Español](README.es.md)

# 🚲 How many bikes will leave each station tomorrow? Demand forecast by station and hour (Citi Bike + weather)

Citi Bike moves tens of thousands of bikes a day, and every night they have to be **rebalanced**: bikes are moved to the
stations that will empty during tomorrow's peak hours. Deciding that requires knowing, **the night before**, how many
**departures** each station will have in each hour of the next day. I train a **global LightGBM model** on the **44.3 million
Citi Bike trips of 2024**, aggregated to the **250 busiest stations × 8,784 hours** (2,196,000 rows), with demand lags, calendar,
holidays and **hourly weather from Open-Meteo**. I validate it with **rolling-origin backtesting** and on a **final 28-day test
never seen**, and translate the forecast into **rebalancing alerts with an explicit cost analysis**.

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-global%20model-017620)
![DuckDB](https://img.shields.io/badge/DuckDB-44.3%20M%20trips-FFF200?logo=duckdb&logoColor=black)
![Data](https://img.shields.io/badge/Citi%20Bike-full%202024-1f77b4)
![Open-Meteo](https://img.shields.io/badge/Open--Meteo-hourly%20weather-4a7ab8)
![Streamlit](https://img.shields.io/badge/Streamlit-app%20with%20map-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-41%20passing-success)

---

## 📌 Questions it answers

Results on the **final test (28 days: from December 3, 2024 at 23:00 to December 31, 2024; "the test" from here on)**, with the
**business-horizon** model (forecast issued at midnight for the 24 hours of the next day):

| # | Question | Technique | Answer |
|---|---|---|---|
| 1 | Can tomorrow's demand per station and hour be predicted? | Global LightGBM, only information available the night before | **Yes**: WAPE **50.6%** vs. **72.9%** for the seasonal baseline (**−30.6%**) and 62.0% for the "same hour yesterday" baseline |
| 2 | Is it robust over time? | Rolling-origin backtesting (4 weeks) | Beats the seasonal baseline in all 4 weeks; mean WAPE **38.4%** vs. 54.4% |
| 3 | How much is lost by forecasting one day ahead? | Same model with the previous hour (1-hour forecast) | The 1-hour model reaches **42.3%**, but it cannot be used to plan the night before |
| 4 | Does weather carry signal? | **Ablation**: the same model without weather | **Yes**: without weather WAPE rises to **58.2%** and bias to +22.6%; in the rain it goes from 90.9% to 61.9% |
| 5 | Which variables move the prediction? | SHAP (a single metric) | Demand history 48.5%, **weather 24.6%** (temperature is variable no. 1), calendar 20.0% |
| 6 | How reliable are the intervals? | p10/p90 quantile models | Real coverage **75.1%** (nominal 80%): the interval is somewhat narrow |
| 7 | What does the business gain? | Peak alerts with the cost of false alarms and missed peaks | With the mean, fewer false alarms (717 vs. 2,768) and slightly fewer missed peaks than the baseline; if a missed peak costs more than **3.5** false alarms, alerting with the p90 quantile pays off (recall 58.1%) |

## 🏗️ Architecture

```mermaid
flowchart LR
    S3["Citi Bike System Data (S3)<br/>YYYYMM-citibike-tripdata.zip<br/>12 months · 44.3 M trips"] -->|"descargar_datos.py<br/>resumable · atomic"| R[("data/raw/<br/>monthly CSV")]
    OM["Open-Meteo Historical API<br/>temperature · rain · wind"] --> R
    R --> I["ingesta.py<br/>DuckDB: aggregate to<br/>station × hour (departures/arrivals)"]
    I --> P[("data/procesados/demanda_horaria.parquet<br/>250 stations × 8,784 h")]
    P --> F["features.py<br/>next day: lags ≥ 24 h<br/>1 hour: + 1–3 h lags<br/>calendar · holidays · weather"]
    F --> B["backtesting.py<br/>4 weekly cutoffs + 28-day test<br/>3 feature sets"]
    B --> M["modelos.py<br/>global LightGBM + p10/p90 quantiles"]
    M --> E["evaluacion.py · negocio.py<br/>WAPE/MAE/bias · ablation · costs"]
    E --> RPT["reports/<br/>9 figures · CSV · Parquet · resultados.json"]
    M --> API["FastAPI"] & APP["Streamlit app<br/>forecast · map · errors"]
```

One command runs everything: `python descargar_datos.py` (downloads 8.7 GB, resumable) and `python -m demanda_citibike.pipeline`
(ingestion + 3 backtests + evaluation, **~8 min** on CPU).

## 🧹 Data engineering

| Real problem | Solution |
|---|---|
| 44.3 M trips in CSV (8.7 GB) do not fit in pandas | **DuckDB** aggregates in streaming `GROUP BY station, hour` (departures and arrivals) and leaves a 2,196,000-row table that pandas can handle |
| January's CSVs include trips started on 2023-12-31 | The grid is trimmed to calendar year 2024: 366 days × 24 = **8,784 hours** per station, with explicit zeros in the hours with no trips |
| The download may be interrupted | `descargar_datos.py` is **idempotent and resumable**: it downloads per month, extracts and skips what is already there; atomic write (`.parcial` → rename) |
| **Forecast horizon** | Rebalancing is decided the night before: the main model only uses lags of **24 h or more** (`lag_24`, `lag_48`, `lag_168`, `lag_336`) and moving averages up to yesterday. A test alters the 24 h before each hour and checks that its features do not change |
| Information leakage in the lags | Lags and moving averages with `groupby(station).shift(...)`; the moving average is computed per station on the already shifted series |
| Misleading validation on time series | **Rolling-origin backtesting** (4 weekly cutoffs) + a **final 28-day test never seen**; never random k-fold. All 3 models use the same cutoffs and the same rows |
| Real weather is not available at prediction time | **Actual weather** is used as a stand-in for the 24-h weather forecast (documented limitation) |
| MAPE explodes with zero demand | **WAPE** (Σ\|error\| / Σ actual) is used, robust to hours with no departures |
| Negative predictions from the regressor (2.61% of hours) | Clipped to 0 in the pipeline, the API and the app |
| Test and backtesting predictions are millions of rows | Stored as **zstd Parquet** (`reports/predicciones_test.parquet` and `predicciones_cv.parquet`, ~2 MB each) instead of CSV; they are regenerated by the pipeline and published in the `artifacts-v1` release |

## 📊 Results

### 1 · Business horizon: the model cuts the error by 30.6% vs. the seasonal baseline

Evaluated on the **last 28 days: from December 3, 2024 at 23:00 to December 31, 2024 (673 hours per station, 168,250
station-hours)**, never seen in training. Every figure comes from [`reports/resultados.json`](reports/resultados.json) and can be
recomputed from `reports/predicciones_test.parquet` (checked by `tests/test_readme_cifras.py`):

| Model | Available the night before | MAE | RMSE | WAPE | Bias |
|---|:---:|---:|---:|---:|---:|
| Seasonal baseline (same hour, previous week) | ✅ | 3.64 | 5.80 | 72.9% | +7.4% |
| "Same hour yesterday" baseline | ✅ | 3.10 | 4.91 | 62.0% | +1.7% |
| Next-day LightGBM **without weather** (ablation) | ✅ | 2.91 | 4.31 | 58.2% | +22.6% |
| **Next-day LightGBM (main)** | ✅ | **2.53** | **3.85** | **50.6%** | +7.4% |
| *Comparison: 3-h moving average baseline* | ❌ | 3.03 | 4.74 | 60.6% | +0.3% |
| *Comparison: 1-hour LightGBM* | ❌ | 2.12 | 3.18 | 42.3% | +3.7% |

* The business model improves WAPE by **30.6%** vs. the seasonal baseline and by **18.5%** vs. "same hour yesterday".
* In the **backtesting** (4 weeks, Nov 5 – Dec 3) it beats the baseline every week: WAPE **38.4%** vs. 54.4% (−29.4%). By week:
  31.2 / 31.2 / 43.7 / 60.4% vs. 45.9 / 43.0 / 67.3 / 76.8% for the baseline; the fourth includes Thanksgiving.
* **About the 1-hour model:** it is reported only as a comparison: it uses the previous hour's demand, which is not known when
  rebalancing is planned the night before. Seeing the last hour lowers WAPE from 50.6% to 42.3%: that is the cost of forecasting
  one day ahead, not an improvement achievable for this decision.
* The test falls in **December** (low demand, Christmas, winter weather) and is harder than the November backtesting.

![Prediction vs. actual](reports/figures/02_prediccion_vs_real.png)

### 2 · Demand has a strong daily rhythm

![Hourly demand](reports/figures/01_demanda_horaria.png)

* Two **rush-hour** peaks (≈ 8 a.m. and ≈ 5–6 p.m.) on weekdays; weekends are a midday plateau.
* The relative error is lower in high-demand hours and huge in the early morning (few departures: a small absolute error is a high
  WAPE). Detail per hour in `reports/error_por_hora.csv`:

![Error by hour](reports/figures/04_error_por_hora.png)

### 3 · Weather does carry signal (ablation)

Same next-day model, same cutoffs, **with and without** the 4 weather variables (temperature, precipitation, rain, wind):

| Condition | Station-hours | Seasonal baseline | Without weather | **With weather** |
|---|---:|---:|---:|---:|
| With rain | 28,250 | 88.6% | 90.9% | **61.9%** |
| Without rain | 140,000 | 70.9% | 54.1% | **49.2%** |
| Total | 168,250 | 72.9% | 58.2% | **50.6%** |

* Removing weather **worsens WAPE by 13.1%** on the test and by 15.0% on the backtesting. The effect is huge **when it rains**:
  without weather the model does not know demand will drop and its WAPE (90.9%) is worse than the baseline's.
* Without weather the model overestimates (+22.6% bias): with only lags from previous days it cannot see that December's cold
  reduces trips; temperature gives it that information.
* Measuring the contribution of weather with the *gain* importance of the 1-hour model (which leans on the previous hour) would
  lead to the conclusion that "weather adds little"; the ablation shows the opposite for the business horizon. Feature importance
  does not measure how much the error improves.

![Weather ablation](reports/figures/06_error_lluvia.png)

### 4 · Which variables move the prediction (SHAP)

Importance measured with **a single metric**: the mean |SHAP| over 20,000 test station-hours, in departures per hour, and its
share of the total ([`reports/importancia_shap.csv`](reports/importancia_shap.csv)). The table and the figure use the same metric.

![SHAP importance](reports/figures/03_importancia_variables.png)

| Variable (next-day model) | Mean \|SHAP\| (departures/h) | % of total |
|---|---:|---:|
| Temperature | 1.58 | 17.4% |
| 168-h lag (same hour, previous week) | 1.45 | 15.9% |
| 24-h lag (same hour, yesterday) | 1.44 | 15.8% |
| Hour of day | 1.24 | 13.6% |
| 336-h lag (two weeks before) | 1.20 | 13.1% |
| Station | 0.63 | 6.9% |
| Precipitation | 0.54 | 6.0% |

| Family | Next day | 1 hour |
|---|---:|---:|
| Demand history (lags and averages) | 48.5% | 61.7% |
| Weather | **24.6%** | 12.8% |
| Calendar | 20.0% | 21.2% |
| Station | 6.9% | 4.3% |

* Without the previous hour, the model leans more on weather: its SHAP weight almost doubles compared with the 1-hour model.
* Part of temperature's weight is **seasonal** (December is cold and has fewer trips); SHAP measures how much each variable moves
  the prediction, not whether it improves the error. That question is answered by the ablation in section 3.

### 5 · Errors by station and by day (events)

![Error by station](reports/figures/08_error_por_estacion.png)

* The model beats the seasonal baseline at **every** station with departures in December. The relative error is higher at
  stations with less volume; the worst (WAPE 72–77%) are next to the Hudson River and in west Midtown (W 34 St & 11 Ave, W 20 St
  & 10 Ave, Broadway & W 56 St). Details in `reports/error_por_estacion.csv` and on the app's map.
* **3 stations had no departures at all in December** (closed or with a changed ID): the model cannot know that in advance. Their
  WAPE is left undefined in the CSV.

![Error by day](reports/figures/09_error_por_dia.png)

* The worst days are **Christmas Eve and Christmas** (WAPE 190% and 271%: the model expects a normal Tuesday and Wednesday) and
  **December 28**, with 5.6 mm of rain. On Christmas Eve and Christmas the model is much better than the baseline (which copies
  the previous week), but on December 28 it is worse (139% vs. 108%). Holidays with their own behavior are not well represented
  with a single year of data. `reports/error_por_dia.csv` has the details.

### 6 · Prediction intervals (quantiles)

![Intervals](reports/figures/05_intervalos_prediccion.png)

* Two quantile models (p10 and p90) of the next-day model give a nominal **80%** interval. **Real coverage is 75.1%**: the
  interval is somewhat narrow (it underestimates uncertainty by about 5 points): 14.0% of the hours fall above p90 and 10.9% below
  p10, so it fails mostly on the peaks.

### 7 · Business value: rebalancing alerts with explicit costs

**Assumptions** (in [`negocio.py`](src/demanda_citibike/negocio.py)): a **peak** is an hour in which departures exceed that
station's 90th percentile in training (3,075 of the test's 168,250 station-hours). Every night an **alert** is issued for each
station-hour of tomorrow whose forecast exceeds that threshold, and each alert is one truck trip. There are two errors: a **false
alarm** (a wasted trip) and a **missed peak** (an empty station, trips not served). Cost = false alarms + **r** × missed peaks,
with *r* unknown: there are no data on operating costs or lost revenue.

| Strategy (available the night before) | Alerts | Hits | False alarms | Missed peaks | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal baseline | 3,613 | 845 | 2,768 | 2,230 | 23.4% | 27.5% |
| Next day, alert with the mean | 1,601 | 884 | 717 | 2,191 | 55.2% | 28.7% |
| Next day, alert with the p90 quantile | 5,707 | 1,788 | 3,919 | 1,287 | 31.3% | 58.1% |

| Cost (equivalent wasted trips) | r = 1 | r = 2 | r = 5 | r = 10 |
|---|---:|---:|---:|---:|
| Seasonal baseline | 4,998 | 7,228 | 13,918 | 25,068 |
| Next day, mean | **2,908** | **5,099** | 11,672 | 22,627 |
| Next day, p90 | 5,206 | 6,493 | **10,354** | **16,789** |

![Rebalancing](reports/figures/07_rebalanceo_costos.png)

* **With the mean**, the model **dominates** the baseline: 2,051 fewer false alarms *and* 39 fewer missed peaks. But its recall is
  still low (28.7%): the model regresses toward the mean and does not reach the threshold on most peaks. That is why the cost
  counts both: an avoided false alarm is not a "saved trip" if peaks are missed along the way.
* **With the p90 quantile**, it detects twice as many peaks (58.1%) in exchange for more false alarms. It is cheaper than alerting
  with the mean if a missed peak costs **more than 3.5 false alarms** (break-even ratio 3.54), and cheaper than the baseline from
  *r* = 1.22.
* The choice of rule depends on *r*, which the operator must set. [Notebook 04](notebooks/04_negocio_rebalanceo.ipynb) sweeps the
  alert threshold and gives the optimal point for each *r*.

## 🖥️ API and app

```bash
uvicorn api.main:app --reload          # http://127.0.0.1:8000
streamlit run app/streamlit_app.py     # http://localhost:8501
```

* `GET /pronostico/{estacion}?fecha=2024-12-20` → the day's hourly forecast with the **next-day** model and the actual departures
  for comparison.
* The app has three tabs: **forecast** (actual vs. next day vs. 1 hour vs. baseline for each station and day), **station map**
  (OpenStreetMap, color = WAPE, size = demand) and **error analysis** (worst and best stations, error vs. volume, error by day with
  holidays and rain).

## 📓 Notebooks (executed, with results; in Spanish)

1. [Ingestion and aggregation](notebooks/01_ingesta_agregacion.ipynb): 44.3 M trips, selection of the 250 stations, seasonality,
   zeros, map
2. [Features and horizon](notebooks/02_features.ipynb): next-day vs. 1-hour design, empirical no-leakage test, autocorrelation,
   raw weather
3. [Model evaluation](notebooks/03_evaluacion_modelo.ipynb): metrics by horizon, folds, weather ablation, SHAP, coverage, errors by
   station and by day, residuals
4. [Business: rebalancing](notebooks/04_negocio_rebalanceo.ipynb): false alarms vs. missed peaks, cost sensitivity, threshold curve

## 🧠 Technical decisions

* **The business defines the horizon.** Rebalancing is planned the night before, so the main model forecasts tomorrow's 24 hours
  with information up to midnight: only lags of 24 h or more. The 1-hour model is kept as a comparison to measure what that
  anticipation costs.
* **One global model for 250 stations** (the station is categorical): it shares information across stations and is trained once,
  instead of 250 unstable models.
* **"Month" as a numeric variable, not categorical:** the test falls in December, which does not appear in training; as a category
  it would be an unseen level.
* **DuckDB for ingestion**: it aggregates 44.3 M trips in streaming, without loading the CSVs into pandas.
* **LightGBM instead of a recurrent network**: for 2.1 M modeling rows and ~20 variables, boosted trees are fast, robust and
  explainable with SHAP; they need no GPU.
* **Rolling-origin backtesting and a final 28-day test never seen**, with the same cutoffs for every model.
* **Fixed LightGBM hyperparameters, no search.** A reasonable fixed configuration was used (`PARAMS_LGBM` in
  [`modelos.py`](src/demanda_citibike/modelos.py): learning rate 0.05, 63 leaves, at most 600 trees, `subsample` and
  `colsample_bytree` 0.8, seed 42) and only the number of trees is tuned with *early stopping* on the 14 days before each cutoff.
  Nothing was tuned on the test or the backtesting, so the figures are not inflated by a hyperparameter search; in exchange, a
  search (for example with Optuna over the backtesting cutoffs) could improve them somewhat. The quantile models use the same
  parameters with 400 trees.
* **Always baselines**: seasonal (t−168) and "yesterday" (t−24), both available the night before; the 3-h moving average only as a
  1-hour comparison.
* **Ablation to measure the contribution of weather**, not feature importance: SHAP says how much a variable moves the
  prediction, not whether it improves the error.
* **Quantile intervals** (p10/p90) and measurement of the **real coverage**, not just the nominal one.

### Selection of the 250 stations

Data in [`reports/seleccion_estaciones.json`](reports/seleccion_estaciones.json), generated by `ingesta.resumir_seleccion()` from
the raw CSVs:

* **Criterion:** the 250 stations with the most departures in 2024 (the brief asked for 200–300 of the busiest). Of 2,378 stations
  with departures, these 250 (~10%) concentrate **18,176,018 departures, 41.0%** of the year's 44,302,799 trips.
* **Whom it serves:** station 250 has 50,301 departures in the year, about 6 times the system median (≈ 8,250). These are the
  stations where rebalancing matters most; the model does **not** represent the small or new ones.
* **Leakage through selection?** Choosing them with the full year uses December's information (the 28 test days). Choosing them
  with January–November only gives **247 of 250** in common, so the effect is negligible; even so, in production the selection
  should use only the past.
* **Why not all of them:** with 2,378 series, most with very few trips per hour, WAPE would be dominated by almost empty stations
  and training would be 10 times slower, with nothing gained for the rebalancing decision.

## 🚀 How to run it

Detailed guide for Windows, with interview questions: **[docs/GUIA_PASO_A_PASO.md](docs/GUIA_PASO_A_PASO.md)** (Spanish)

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt               # pinned versions
pip install -e .
python ../scripts/artifacts.py fetch --project demanda-citibike-pronostico   # models, hourly demand and predictions
pytest                                       # 41 tests
uvicorn api.main:app --reload                # API
streamlit run app/streamlit_app.py           # app

# Only to regenerate everything from scratch:
python descargar_datos.py                    # 12 months of trips + weather (resumable, 8.7 GB)
python -m demanda_citibike.pipeline          # ingestion + 3 backtests + evaluation (~8 min)
```

The API and the app **work on a clone without downloading the trips**: the models (`models/`), the aggregated hourly demand
(`data/procesados/demanda_horaria.parquet`, 7.8 MB) and the test predictions are published in the repository's
[`artifacts-v1` release](https://github.com/GUAR-NIX/PORTAFOLIO-ML/releases/tag/artifacts-v1) and are downloaded by the
`fetch` command above (checking their SHA-256); `estaciones.csv` and the hourly weather (`data/raw/clima_nyc_horario.csv`,
0.3 MB) are in Git. The 12 trip zips and CSVs in `data/raw/` (≈ 17 GB) are ignored by git and only downloaded with
`descargar_datos.py` to re-run the ingestion. The files in `reports/` and `models/` are also regenerated by the pipeline.

## 📁 Structure

```
├── descargar_datos.py          Citi Bike trips (12 months) + Open-Meteo weather, resumable
├── src/demanda_citibike/
│   ├── config.py               paths, period, lags for each horizon, constants
│   ├── ingesta.py              DuckDB: trips → departures/arrivals per station × hour; station selection
│   ├── clima.py                hourly weather + NY holidays
│   ├── features.py             next-day (lags ≥ 24 h) and 1-hour features, no leakage
│   ├── modelos.py              global LightGBM + quantiles + baselines
│   ├── backtesting.py          rolling origin (4 cutoffs) + 28-day test, for any feature set
│   ├── evaluacion.py           MAE, RMSE, WAPE, bias, coverage
│   ├── negocio.py              peak alerts, false alarms vs. missed peaks, costs
│   ├── graficos.py             9 figures + SHAP
│   └── pipeline.py             orchestrator
├── api/main.py                 FastAPI (next-day model)
├── app/streamlit_app.py        forecast, station map and error analysis
├── notebooks/                  4 executed notebooks
├── tests/                      41 tests (synthetic data, API with TestClient, README figure checks)
├── data/muestra/               sample for CI (in Git)
├── data/procesados/            hourly demand (Parquet, in the artifacts-v1 release) and stations; the rest is regenerated
├── data/raw/                   hourly weather (in Git) and trip CSVs (ignored by git; .gitkeep)
├── models/                     modelo_lgbm.joblib (next day) and modelo_1h.joblib (comparison), from the release
└── reports/                    figures, CSV, Parquet predictions and resultados.json
```

## 📚 Sources and licenses

* **Citi Bike System Data** — [tripdata S3](https://s3.amazonaws.com/tripdata/), operated by Lyft. Under the
  [Citi Bike data license](https://ride.citibikenyc.com/data-sharing-policy) (public use with attribution). Files
  `YYYYMM-citibike-tripdata.zip` from January to December 2024.
* **Weather** — [Open-Meteo Historical API](https://open-meteo.com/) (2 m temperature, precipitation, rain and 10 m wind, New York
  local time). Data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the CSV with that weather is included in the
  repository with that attribution.
* **Holidays** — the [`holidays`](https://pypi.org/project/holidays/) library (US / New York State holidays).
* Methods: LightGBM (Ke et al., 2017), SHAP (Lundberg & Lee, 2017), WAPE.

Data downloaded in **October 2026**.

**License:** the **code** in this repository is MIT (see [LICENSE](LICENSE)). The **data** keep their own license: the trips,
Citi Bike/Lyft's, and the weather, CC BY 4.0 (Open-Meteo). The aggregated hourly demand is a summary derived from the public
trips, with no personal data.

> **Limitations:** only the 250 busiest stations are modeled (41.0% of trips); **actual** weather is used as a 24-h forecast (the
> weather forecast error is not modeled and would probably worsen the result on rainy days); the bike stock per station is not
> modeled (rebalancing uses the historical 90th percentile as the threshold); holidays with their own behavior (Christmas Eve,
> Christmas) and station closures are not in the features; the intervals are somewhat under-covered (75.1% vs. 80%); a single
> year of data.

## 👤 Author

**Erick Guarnizo** · Systems Engineer · [LinkedIn](https://www.linkedin.com/in/erick-g-571a7b3b4)
