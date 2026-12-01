🇺🇸 **English** · 🇪🇸 [Español](README.es.md)

# 💳 Card fraud detection: unsupervised anomalies vs. supervised models

**Data:** 284,807 real transactions from European cardholders (ULB / Worldline, two days in September 2013), with **492 frauds
(0.17%)**.

Do you need to label frauds, or is it enough to look for what is **rare**? This project compares, with a **temporal split**
(train on the past and evaluate on the future):
- **Baselines:** an amount rule and a logistic regression.
- **Unsupervised:** Isolation Forest (no labels and normals only), LOF in *novelty* mode and an **autoencoder** in PyTorch (CPU).
- **Supervised:** LightGBM with no adjustment, with **class weights** and with **undersampling**.
- **Hybrid:** LightGBM with the anomaly scores as features.

Decisions are made with the **cost of each error** using the real `Amount`: the threshold is chosen on validation and reported on
test, with bootstrap intervals and sensitivity analysis. It includes a **few-labels** curve, **SHAP**, **drift** between days, a
FastAPI API (`/puntuar`) and a Streamlit app.

> The figures in the Spanish README are written by `scripts/generar_readme.py` from `reports/` and a test checks that it matches
> them; this English page is a translation of the same run.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-supervised-2a78d6)
![PyTorch CPU](https://img.shields.io/badge/PyTorch-autoencoder_CPU-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-IF_%C2%B7_LOF-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

---

## 🏆 Test results (last 7.7 hours: 56,962 transactions, 75 frauds)

Main metric: **AUPRC** (area under the precision-recall curve). With 0.13% fraud on test, a random model gets AUPRC ≈ 0.0013 and
"everything is normal" has 99.87% accuracy: that is why **accuracy is never reported**. Precision@80 = the alerts a team that can
review 250 alerts a day can handle in those 7.7 hours. 95% CI: paired bootstrap with 1,000 replicates. The cost uses the threshold
chosen **on validation** (assumptions in the cost section).

| Family | Model | AUPRC [95% CI] | ROC-AUC | Precision@80 | Recall at precision ≥ 80% | Test cost [95% CI] | Saving vs. no model |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Supervised | LightGBM with 1:20 undersampling | 0.807 [0.715; 0.883] | 0.984 | 73.8% | 76.0% | 2,934 EUR [836; 5,680] | 62.0% |
| Supervised | LightGBM with no adjustment | 0.801 [0.710; 0.874] | 0.981 | 72.5% | 76.0% | 3,237 EUR [1,181; 6,142] | 58.1% |
| Supervised | **LightGBM with weights** ⭐ | 0.782 [0.682; 0.865] | 0.928 | 72.5% | 76.0% | 3,651 EUR [1,520; 6,720] | 52.8% |
| Hybrid | Hybrid: LightGBM + anomalies | 0.780 [0.679; 0.860] | 0.924 | 71.2% | 76.0% | 3,257 EUR [1,177; 6,008] | 57.9% |
| Baseline | Logistic regression | 0.684 [0.563; 0.782] | 0.972 | 67.5% | 49.3% | 3,439 EUR [1,306; 6,495] | 55.5% |
| Unsupervised | LOF novelty (normals only) | 0.489 [0.366; 0.619] | 0.936 | 55.0% | 26.7% | 4,598 EUR [1,754; 8,238] | 40.5% |
| Unsupervised | Autoencoder (normals only) | 0.084 [0.059; 0.120] | 0.928 | 2.5% | 0.0% | 5,452 EUR [3,151; 8,482] | 29.5% |
| Unsupervised | Isolation Forest (no labels) | 0.035 [0.025; 0.050] | 0.950 | 0.0% | 0.0% | 8,505 EUR [6,221; 11,659] | -10.0% |
| Unsupervised | Isolation Forest (normals only) | 0.032 [0.023; 0.045] | 0.949 | 0.0% | 0.0% | 8,343 EUR [5,957; 11,617] | -7.9% |
| Baseline | Amount rule | 0.001 [0.001; 0.003] | 0.382 | 0.0% | 0.0% | 8,219 EUR [4,125; 13,397] | -6.3% |

⭐ Model served by the API: the one with the highest AUPRC **on validation** (0.800). On test, the three LightGBM models and the
hybrid cannot be told apart (see the paired differences).

| AUPRC with 95% CI per model | Precision-recall curves on test |
| :---: | :---: |
| ![AUPRC per model](reports/figures/02_auprc_ic_por_modelo.png) | ![PR curves](reports/figures/03_curvas_pr_prueba.png) |

### Key findings

1. **Supervised wins comfortably.** LightGBM with weights: AUPRC 0.782 vs. 0.489 for the best unsupervised model, LOF novelty
   (normals only). The paired difference is 0.284 [0.184; 0.387]. Even the logistic regression (0.684) beats the best
   unsupervised model by 0.187 [0.103; 0.279].
2. **Rare is not the same as fraudulent.** Isolation Forest (0.032) and the autoencoder (0.084) have ROC-AUC of 0.949 and 0.928,
   which looks good, but their first alerts are unusual legitimate purchases: precision@80 of 0.0% and 2.5%. LOF, which measures
   *local* density, does find the fraud clusters (55.0%).
3. **With only 5 labeled frauds**, a logistic regression already beats the best unsupervised model (AUPRC 0.591 vs. 0.489).
   LightGBM needs many more labels: it passes the reference for the first time with 100 and only consistently with all 360.
4. **Handling the imbalance does not change the ranking.** Weights − undersampling: -0.025 [-0.063; 0.004]. Weights − no
   adjustment: -0.019 [-0.054; 0.010]. Weights do lower ROC-AUC (0.928 vs. 0.981) and miscalibrate the probabilities. The
   **hybrid** adds nothing either: -0.002 [-0.017; 0.012].
5. **Ranking by amount is worse than random** (AUPRC 0.001, ROC-AUC 0.382): the median fraud is 9.25 EUR and the median normal
   purchase 22.00 EUR. Fraudsters test with small amounts.

---

## 📌 The problem and the evaluation rules

- **Extreme imbalance:** 1 fraud for every 474 normal transactions in training.
- **The future is not visible.** The split is **temporal** by `Time`, without shuffling. It cuts by time *values*, so all the
  transactions of the same second fall together, including the 1,081 exact duplicates:

| Split | Hours | Transactions | Frauds | Rate | Amount defrauded |
| :--- | :---: | ---: | ---: | ---: | ---: |
| Training | 0 → 33.4 | 170,882 | 360 | 0.211% | 40,168 EUR |
| Validation | 33.4 → 40.4 | 56,963 | 57 | 0.100% | 12,231 EUR |
| Test | 40.4 → 48.0 | 56,962 | 75 | 0.132% | 7,729 EUR |

![Temporal split](reports/figures/01_particion_temporal.png)

Why not a random split? Frauds arrive in **bursts** (up to 43 in one hour, the same attack pattern repeated within minutes). If you
shuffle, the model sees in training near-identical "siblings" of the test frauds and the metric gets inflated. Also, in
production the model always scores transactions later than the ones it learned from.

**Everything decided uses validation:** LightGBM's early stopping, the imbalance scheme, the served model, Platt calibration and
the threshold. The test is only used to report.

---

## 💶 Cost per error (with the real `Amount`)

**Explicit assumptions** (in `src/fraude/config.py`):
- Reviewing an alert costs **5 EUR**: about 6 minutes of an analyst at ~50 EUR/h. It is paid whether it is fraud or not.
- An **undetected** fraud costs **100% of its `Amount`** (no chargeback).
- An alerted fraud is blocked in time and causes no loss (optimistic assumption).
- **Without a model**, 7,729 EUR are lost on test.

The threshold is chosen by minimizing the cost **on validation** and applied as is on test. The **expected loss rule** alerts if
`calibrated_p × Amount > 5 EUR`, with the probability calibrated by Platt on validation (2 parameters, robust with only 57 frauds).

| Policy (served model) | Alerts | Frauds detected / 75 | False alerts | Amount protected | Total cost [95% CI] | Saving |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cost threshold chosen on validation | 157 | 59 | 98 | 4,864 EUR | 3,651 EUR [1,520; 6,720] | 52.8% |
| Expected loss: calibrated p × amount > 5 EUR | 70 | 22 | 48 | 4,801 EUR | 3,278 EUR [1,190; 6,314] | 57.6% |
| Fixed capacity: top 80 (250 alerts/day) | 80 | 58 | 22 | 4,846 EUR | 3,283 EUR [1,173; 6,320] | 57.5% |

| Cost curve: validation (chosen) and test (applied) | Sensitivity to the assumptions |
| :---: | :---: |
| ![Cost curve](reports/figures/05_curva_costo.png) | ![Sensitivity](reports/figures/06_sensibilidad_costo.png) |

**Reading:**
- At 5 EUR per alert, the served model's three policies save between 52.8% and 57.6% vs. using no model.
- The cost CIs are **wide and overlap**: with 75 frauds, a few high amounts decide the outcome (the largest test fraud, 1,505 EUR,
  equals 301 reviews).
- The expected loss rule detects fewer frauds (22 vs. 59), but mostly lets through frauds of a few euros: reviewing them costs
  more than would be lost.

**Sensitivity** (100% of the amount is lost; the threshold is re-chosen on validation for each cost; the best in bold):

| Review cost | Logistic regression | LOF novelty (normals only) | LightGBM with weights | Hybrid: LightGBM + anomalies | LightGBM with weights + p·amount rule |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 EUR | 66.8% | 60.3% | 61.9% | 65.1% | **72.0%** |
| 1.0 EUR | 64.2% | 49.1% | 60.8% | 64.3% | **71.1%** |
| 2.0 EUR | 58.9% | 47.0% | 58.7% | 62.7% | **70.1%** |
| 5.0 EUR | 55.5% | 40.5% | 52.8% | **57.9%** | 57.6% |
| 10.0 EUR | 49.8% | 34.9% | 54.3% | 49.8% | **55.3%** |
| 20.0 EUR | 26.1% | 18.6% | 46.4% | 35.2% | **51.7%** |
| 50.0 EUR | -0.3% | -23.0% | 22.7% | 16.5% | **44.2%** |

When reviewing is expensive (50 EUR per alert), the expected loss rule keeps a 44.2% saving, while the logistic regression drops
to -0.3% and LOF to -23.0%. A policy that uses the amount of **each** transaction is more robust to the assumptions than a single
threshold on the score. The file `reports/sensibilidad_costo.csv` also includes the scenarios in which 25% or 50% of the amount is
lost (with a partial chargeback).

---

## 🏷️ How many labels does the supervised model need?

It is trained with **all the normals** and only *n* training frauds, chosen at random 10 times. There is no early stopping: with
few labels there would be no reliable labeled validation either. The reference is the best unsupervised model, which uses 0 fraud
labels (LOF novelty (normals only): AUPRC 0.489 [0.366; 0.619]).

| Labeled frauds | LightGBM with weights (mean AUPRC ± s.d.) | Logistic regression (mean AUPRC ± s.d.) |
| ---: | ---: | ---: |
| 5 | 0.273 ± 0.182 | 0.591 ± 0.094 |
| 10 | 0.204 ± 0.098 | 0.555 ± 0.139 |
| 20 | 0.315 ± 0.138 | 0.534 ± 0.065 |
| 35 | 0.302 ± 0.150 | 0.524 ± 0.023 |
| 50 | 0.348 ± 0.167 | 0.571 ± 0.031 |
| 100 | 0.502 ± 0.154 | 0.581 ± 0.023 |
| 200 | 0.440 ± 0.193 | 0.630 ± 0.034 |
| 360 | 0.761 | 0.684 |

With n = 360 (all the frauds) LightGBM gets 0.761 and not 0.782 as in the main table, because here it uses 300 fixed trees with no
early stopping.

![Few labels](reports/figures/07_pocas_etiquetas.png)

**Reading:**
- Few labels are enough if the model is **simple**. The logistic regression with 5 frauds already beats the best unsupervised
  model, because it learns a fraud *direction* and uses all the normals as reference.
- LightGBM with few positives (and weights of up to 34,104:1 with 5 frauds) overfits and varies a lot between samples: with 200
  frauds it falls below the reference again.
- Practical conclusion: anomaly detectors are useful **before** you have labels, to prioritize what to review and thus obtain them.
  As soon as there are a few dozen confirmed frauds, it pays to switch to a simple supervised model.

---

## 🔍 Interpretability (SHAP) and temporal drift

![SHAP](reports/figures/08_shap_resumen.png)

- In the frauds, the variables that weigh most are **V14, V4, V12**. `V1`–`V28` are **anonymous PCA components**: SHAP says *which*
  component pushes the decision, but it cannot be translated into "country", "merchant" or "time". It is useful to audit
  stability, not to explain to a customer why their card was blocked.
- **Drift:** a classifier tells day 1 from day 2 with ROC-AUC **0.995** using only `V1`–`V28` and the amount. The components that
  drift most are V1 (PSI 1.57), V3 (1.43) and V28 (1.05). The PCA was fitted on both days together and picks up the temporal
  trend.
- Even so, the served model's AUPRC goes from 0.800 on validation to 0.782 on test: the variables that drift most are not the ones
  that separate fraud most. With more days, drift would have to be monitored (weekly PSI and retraining).

![Drift](reports/figures/09_deriva_temporal.png)

---

## 🧭 Architecture

```mermaid
flowchart LR
    A[OpenML 1597<br/>resumable download] --> B[Temporal split<br/>60/20/20 by Time]
    B --> C1[Baselines<br/>amount · logistic]
    B --> C2[Unsupervised<br/>IF · LOF · autoencoder<br/>normals only]
    B --> C3[LightGBM<br/>no adjustment · weights · undersampling]
    C2 -- out-of-fold scores --> C4[Hybrid]
    C3 --> C4
    C1 & C2 & C3 & C4 --> D[reports/predicciones<br/>validation and test]
    D --> E[evaluar.py<br/>AUPRC + bootstrap CI<br/>cost · sensitivity<br/>few labels · SHAP · drift]
    E --> F[README and MODEL_CARD<br/>generated from reports/]
    E --> G[models/<br/>LightGBM + AE .npz + metadata]
    G --> H[FastAPI /puntuar]
    G --> I[Streamlit app]
```

---

## 🧠 Decisions

- **AUPRC as the main metric.** ROC-AUC rewards ranking tens of thousands of easy normals well. Isolation Forest has a ROC-AUC of
  0.949 and still no fraud among its first 80 alerts. AUPRC measures what matters: how many alerts are fraud.
- **Unsupervised models trained on normals only** (*novelty detection*). In practice "labeled" normals are free: they are the
  transactions with no complaint. Isolation Forest is also trained with no labels at all: with 0.2% contamination, the result is
  almost the same (0.035 vs. 0.032).
- **Autoencoder in PyTorch CPU, served in NumPy.** Torch installed without problems. It is a dense 29 → 20 → 10 → 20 → 29 network
  with tanh activation, trained for 40 epochs with early stopping on held-out normals (without looking at frauds). The weights are
  saved in a ~10 KB `.npz` and inference is pure NumPy: the API does not import torch.
- **Out-of-fold anomaly scores for the hybrid.** If the autoencoder scores the same normals it was trained on, its error comes out
  artificially low and the supervised model learns a separation that does not exist on new data. That is why each normal is
  scored by a detector that did not see it (3 folds).
- **Early stopping on validation AUPRC** in LightGBM (patience 200, learning rate 0.03).
- **1:20 undersampling vs. ~474:1 weights.** Undersampling trains in 4.8 s vs. 11.6 s and performs the same. Both distort the
  probabilities, so the expected loss rule uses Platt calibration (Dal Pozzolo et al. 2015 study exactly this correction).
- **Precision@k from the team's capacity**: 250 alerts/day × 7.65 h / 24 = **80 alerts** on test.
- **Bootstrap with per-row weights.** Each replicate is a count vector and the score ordering is computed once per model: 10 models
  × 1,000 replicates in seconds. With weights = 1 it matches scikit-learn (a test checks it).

## ⚠️ Limitations

- **Only two days and 75 frauds on test.** The served model's AUPRC CIs are ±0.09 wide, and the cost CIs even wider. No difference
  between the LightGBM models is significant.
- **V1–V28 are PCA components already computed by the bank**, and the PCA was fitted on both days (including the "future"). It is a
  small information leak that cannot be undone and would not exist in production.
- **Simplified cost assumptions**: they do not include the friction of a blocked legitimate customer, chargebacks, or that an
  alerted fraud may not be recovered. That is why there is a sensitivity analysis, which does not replace real business data.
- **Exact duplicates** (1,081 rows): kept because they may be legitimate repeated charges. Since the split cuts by second, they do
  not cross splits.
- **Low performance of the autoencoder and Isolation Forest.** With decorrelated PCA components there is little structure left to
  exploit. Their architecture was not tuned with the validation labels, so as not to turn them into covert supervised models.
- **The API serves a single model** (the LightGBM chosen on validation). The hybrid is not packaged because it does not improve.

---

## ▶️ How to reproduce

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .
python descargar_datos.py          # ~73 MB from OpenML, resumable and validated (284,807 rows, 492 frauds)
python -m fraude.entrenar          # trains (2.2 min on CPU) and calls fraude.evaluar
python -m fraude.evaluar           # evaluation only, from reports/predicciones_*.parquet (~3 min)
python -m fraude.graficos          # figures in reports/figures/
python scripts/generar_notebooks.py
python scripts/generar_readme.py   # README.es.md and MODEL_CARD.md from reports/
pytest -q -p no:cacheprovider
```

**API** (works on a clone without downloading the data: `python ../scripts/artifacts.py fetch --project deteccion-fraude-tarjetas`
downloads the models, < 3 MB, from the `artifacts-v1` release):

```bash
uvicorn api.main:app --port 8000
```

A real example with the first fraud of the test sample (`V3`–`V27` abbreviated):

```json
POST /puntuar
{"transacciones": [{"V1": 0.909, "V2": 2.849, "...": "...", "V28": 0.360, "Amount": 1.18}]}
→ {
 "resultados": [
  {
   "puntaje_modelo": 1.0,
   "probabilidad_fraude_calibrada": 0.9782,
   "alerta_umbral_costo": true,
   "perdida_esperada_eur": 1.1543,
   "alerta_perdida_esperada": false,
   "error_reconstruccion_ae": 6.8924,
   "percentil_anomalia_ae": 99
  }
 ]
}
```

**App:** `streamlit run app/app.py`. It scores a test sample (500 transactions, with the 75 test frauds) and lets you move the
review cost to see how the alerts change.

## 📁 Structure

```
├── descargar_datos.py          # resumable download (HTTP Range) from OpenML
├── src/fraude/                 # config, data, models, metrics, cost, drift, train, evaluate, figures, predict
├── api/main.py                 # FastAPI /salud and /puntuar
├── app/app.py                  # Streamlit
├── models/                     # lgbm_servido.txt, autoencoder.npz (from the release), metadata.json
├── reports/                    # metrics, cost, sensitivity, few labels, SHAP, drift, predictions, figures/
├── notebooks/                  # 01 data and drift · 02 models and few labels · 03 cost, SHAP and API
├── scripts/                    # generar_notebooks.py, generar_readme.py
├── tests/                      # leak-free split, metrics, cost, models, API, app, README figures
├── MODEL_CARD.md
└── docs/GUIA_PASO_A_PASO.md
```

## 📚 Data, license and citation

- **Data:** *Credit Card Fraud Detection*, Machine Learning Group of the Université Libre de Bruxelles (ULB) and Worldline.
  Downloaded from OpenML (dataset 1597, "creditcard"). Data license: **Open Database License (ODbL) 1.0**, according to MLG-ULB's
  original publication. The raw data are not stored in Git; `data/muestra/` contains 500 rows of the test split for the app and
  the tests, under the same license.
- **Citation:** Dal Pozzolo, A., Caelen, O., Johnson, R. A. and Bontempi, G. (2015). *Calibrating Probability with Undersampling
  for Unbalanced Classification*. IEEE Symposium Series on Computational Intelligence (SSCI).
- **Code:** MIT license (see `LICENSE`).
