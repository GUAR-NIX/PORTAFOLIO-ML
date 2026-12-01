🇺🇸 **English** · 🇪🇸 [Español](README.es.md)

# 📞 Who should we call? A term-deposit campaign with ML

A model that decides **which customers a bank should call** to offer a term deposit, with the **calibrated** probability that
they accept and a **threshold chosen from the cost/benefit** of each call. Real telemarketing data from a Portuguese bank (UCI
Bank Marketing, **41 thousand customers**, 2008–2010, only 11% accept). It covers the **information leak** in `duration`, a
**class weights vs. resampling** comparison for the imbalance, **SHAP**, a **temporal stress test** and a **FastAPI API**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-classification-2a78d6)
![Calibration](https://img.shields.io/badge/Calibration-Platt%20·%20isotonic-0ca30c)
![SHAP](https://img.shields.io/badge/SHAP-TreeSHAP-eb6834)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-30%20passing-success)

> ⚠️ **Before reading the figures:** every result below uses a **stratified** 80/20 split, which is **optimistic** for this
> problem. When the test that actually mimics real use is run (train on the past and predict the future, the
> [temporal stress test](#-temporal-stress-test)), AUC drops from **0.815** to **0.704**, the model predicts **11.7%** on
> average when the real rate is **25.4%**, and only retraining it every month recovers it (AUC 0.789). The model is useful to
> rank calls within a stable regime; to use it in another period it has to be retrained and monitored for drift.

---

## 📌 The problem

A bank phones its customers to sell them a term deposit. Every customer handled costs agent time and telephony, and **only 1 in
9 accepts**. Calling everyone leaves almost no profit; calling no one leaves money on the table. The question is not "who will
accept?" but **"whom is it worth calling, given what a call costs and what a deposit brings in?"**.

That requires three things a "tutorial" classifier does not have:
1. **No cheating:** the most predictive variable in the dataset (`duration`, the length of the call) **is only known after
   calling**.
2. **Real probabilities** (calibrated), not just a ranking, so they can be compared with the cost.
3. **An economic threshold**, not the default 0.5.

## 🏆 Results (test: 8,236 unseen customers, stratified split)

| | Segment rule<br/>(pivot table) | Logistic regression | **Calibrated LightGBM** |
|---|---:|---:|---:|
| AUC | 0.675 | 0.801 | **0.815** |
| Average precision (base rate 0.113) | 0.246 | 0.444 | **0.490** |
| Brier (lower is better) | 0.0898 | 0.0785 | **0.0751** |
| Brier skill vs. base rate | 0.10 | 0.22 | **0.25** |
| Subscriptions captured calling the top 10% | 27.7% | 44.4% | **47.4%** (lift 4.7×) |

**How much of the ranking between models is chance?** 95% confidence intervals by *paired bootstrap* (2,000 resamples of the
8,236 test customers; each resample is scored with all three models), in
[`reports/bootstrap_metricas_prueba.csv`](reports/bootstrap_metricas_prueba.csv):

| Metric (test) | Segment rule | Logistic regression | **Calibrated LightGBM** | **LightGBM − logistic** |
|---|---:|---:|---:|---:|
| AUC | 0.675 [0.658; 0.693] | 0.801 [0.784; 0.818] | **0.815** [0.798; 0.832] | **+0.014** [+0.008; +0.020] |
| Average precision | 0.246 [0.221; 0.271] | 0.444 [0.408; 0.480] | **0.490** [0.455; 0.525] | **+0.046** [+0.033; +0.059] |
| Brier (lower is better) | 0.0898 [0.0850; 0.0946] | 0.0785 [0.0740; 0.0827] | **0.0751** [0.0706; 0.0793] | **−0.0034** [−0.0044; −0.0025] |

LightGBM beats logistic regression on all three metrics and no interval of the difference includes zero, but the advantage is
**small** (0.014 of AUC): a well-built logistic regression would be a defensible alternative if simplicity were the priority.
Against the segment rule the gap is large (AUC +0.139 [+0.124; +0.154]). These intervals only measure the chance of sampling
8,236 customers: they do **not** include the regime change of the temporal stress test.

**In money** (assumptions: 8 USD per customer handled, 80 USD margin per deposit → threshold 11%):

| Policy on test | Called | Deposits captured | Conversion | Net profit |
|---|---:|---:|---:|---:|
| Call everyone | 100% | 100% | 11.3% | 8,352 USD |
| Rule: segments with rate > 10% | 64.1% | 84.5% | 14.9% | 20,488 USD |
| Calibrated logistic, p ≥ 11% | 20.7% | 64.8% | 35.2% | 34,440 USD |
| **Calibrated LightGBM, p ≥ 11%** | **18.8%** | **65.5%** | **39.3%** | **36,256 USD (×4.3)** |
| Oracle (theoretical ceiling) | 11.3% | 100% | 100% | 66,816 USD |

👉 **Calling fewer than 1 in 5 customers gets 2 out of 3 deposits**, and the campaign's profit is 4.3 times that of calling
everyone.

| | |
|---|---|
| ![Profit by threshold](reports/figures/04_ganancia_umbral.png) | ![Cumulative profit](reports/figures/05_ganancia_acumulada.png) |

## 🚫 The information leak: `duration`

`duration` is the length of the last call. **It is known when the call has ended**: a 0-second call never ends in "yes" and calls
longer than 10 minutes accept 49% of the time. With it AUC rises to **0.952**, the figure that appears in many tutorials… and
that **does not exist in real life**, because when deciding whom to call the duration is unknown.

![Leak](reports/figures/01_fuga_duracion.png)

| Variant (LightGBM, test) | AUC | Average precision |
|---|---:|---:|
| With `duration` (leak) | 0.952 | 0.673 |
| With `campaign` (number of calls in this campaign) | 0.815 | 0.495 |
| **Without leaking variables (final model)** | **0.815** | **0.490** |

**`campaign`** is also excluded, a subtler leak: it counts the calls in this campaign *including the last one*, and the bank
stops calling when the customer accepts, so it depends on the outcome (and before starting nobody knows how many calls will be
needed). It adds almost nothing, but on principle it stays out. An automated test checks that no leaking variable reaches the
model.

## ⚖️ Imbalance: weights vs. resampling

2 models × 4 strategies, with 5 stratified folds (resampling is applied **only** to the training fold; validation keeps the
real proportion):

![Imbalance](reports/figures/02_comparacion_desbalance.png)

| LightGBM (out of fold) | Average precision | Uncalibrated Brier | Mean predicted prob. | Calibrated Brier |
|---|---:|---:|---:|---:|
| **No adjustment** | **0.464** | **0.077** | 11.3% ✓ | **0.077** |
| Balanced weights | 0.464 | 0.155 | 37.7% ✗ | 0.077 |
| Random undersampling | 0.451 | 0.163 | 38.8% ✗ | 0.078 |
| SMOTE-NC | 0.416 | 0.134 | 31.1% ✗ | 0.081 |

- Weights and resampling **do not improve the ranking** (AP equal or worse; SMOTE invents customers by interpolation and makes
  it worse).
- **They do destroy the probability:** the model believes 38% accept when 11% do. With the rule "call if p > 10%" you end up
  calling everyone and profit drops from ~4,100 to ~1,000 USD per 1,000 customers.
- **Conclusion:** imbalance is not fixed by resampling; it is fixed with **calibrated probabilities + an economic threshold**.
  The final model is LightGBM with no adjustment, chosen by calibrated out-of-fold profit.

## 🎯 Calibration and threshold

![Calibration](reports/figures/03_calibracion.png)

- Platt and isotonic were compared **with cross-validation on the out-of-fold predictions** (no customer calibrates its own
  prediction). LightGBM without weights is already almost calibrated (Brier 0.07695 → 0.07695 with Platt); with weights,
  calibration lowers Brier from 0.155 to 0.077.
- **Theoretical threshold:** with calibrated p, calling pays off if `p × 80 − 8 > 0` ⇔ **p > 10%**. The threshold that maximizes
  out-of-fold profit is **11%**: almost the same, another sign that the probabilities are real.
- **If costs change there is no need to retrain:** the threshold becomes `cost / benefit`
  ([sensitivity](reports/sensibilidad_costos.csv)). The API accepts custom costs per request.

| Cost per customer → / Margin per deposit ↓ | 4 USD | 8 USD | 16 USD |
|---|---:|---:|---:|
| **40 USD** | +13.7 k | +41.7 k | +99.0 k |
| **80 USD** | +4.2 k | **+27.5 k** | +83.4 k |
| **160 USD** | −0.2 k | +8.5 k | +54.9 k |

*Improvement in USD of the model vs. calling everyone, on test.* Only when the call is very cheap relative to the margin
(threshold 2.5%) is it worth calling almost everyone, and then the model adds no value.

## 🧠 How it works

```mermaid
flowchart LR
    A["UCI Bank Marketing<br/>41,188 customers"] -->|"descargar_datos.py"| B["datos.py<br/>rebuilt year · no duplicates<br/>pdays 999 → flag"]
    B -->|"excludes duration<br/>and campaign (leak)"| C["80% training<br/>20% test<br/>(stratified)"]
    C --> D["5 stratified folds<br/>rule · logistic · LightGBM<br/>× none · weights · undersampling · SMOTE"]
    D --> E["out-of-fold predictions<br/>→ calibration (Platt)<br/>→ cost threshold (11%)"]
    E --> F["test: AUC, Brier,<br/>profit, lift"]
    E --> G["SHAP<br/>reasons per customer"]
    C -.-> H["temporal stress test<br/>fixed · recalibrated · retrained"]
    F & G --> I["FastAPI<br/>/puntuar · /priorizar"]
```

| Decision | Why |
|---|---|
| **Exclude `duration` and `campaign`** | They are only known after (or during) the campaign: information leak |
| **Stratified 80/20 split + 5 folds** as the main evaluation | 70% of the data are from 2008 and the "future" (2009-05 → 2010-11) is a different regime (25% success vs. 6%). A temporal split would mostly measure the regime change; that is why it is done **separately, as a stress test** |
| **Every decision with cross-validation** | Model, imbalance strategy, calibrator and threshold are chosen out of fold; the test set is looked at only once |
| **Business baseline** (rate per segment) | What an analyst would do with a pivot table; the model has to beat it |
| **No class weights** | Same ranking, real probabilities (see above) |
| **Threshold = cost / benefit** | Turns the probability into a decision with money; with limited capacity the ranking (lift) is used |
| **Native TreeSHAP** (`pred_contrib=True`) | Exact, fast and compatible with LightGBM's native categoricals |

## 🔍 What does the model look at?

| Global importance | Per-customer effect |
|---|---|
| ![SHAP](reports/figures/06_shap_importancia.png) | ![Beeswarm](reports/figures/07_shap_beeswarm.png) |

- **The economy rules:** with few people employed in the economy and a low Euribor (2009–2010) the probability rises a lot.
- **Mobile** beats landline; customers **contacted a few days ago** in a previous campaign (especially if they accepted) respond
  much better.
- **Careful with the month:** March, September, October and December look like "good months", but largely that is the regime
  (those months almost only exist in 2009–2010). I explain it in [notebook 3](notebooks/03_umbral_ganancia_shap_api.ipynb).

## ⏳ Temporal stress test

Train on everything before May 2009 (30,421 customers, 6.3% success) and predict May 2009 → November 2010 (10,755 customers,
**25.4%** success):

| Operation | AUC | Brier | Called | Profit |
|---|---:|---:|---:|---:|
| Fixed model | 0.704 | 0.195 | 21% | 80,120 USD |
| Recalibrate the intercept every month (previous 3 months) | 0.704 | 0.173 | 41% | 126,496 USD |
| **Retrain every month** (growing window) | **0.789** | **0.149** | 46% | **137,112 USD** |
| Call everyone | — | — | 100% | 132,520 USD |

![Temporal](reports/figures/08_prueba_temporal.png)

**Honest reading:** facing a regime change like this, the fixed model underestimates the rate (it predicts 11.7% on average
when the real rate is 25.4%) and leaves 52 thousand USD on the table; recalibrating helps but is not enough, because the "month"
effect learned in 2008 makes the predictions jump. **Retraining every month** (it takes seconds) is the only option that beats
"call everyone". **Recommendation:** retrain monthly and monitor the real vs. predicted rate as a drift alert. Full model card:
**[MODEL_CARD.md](MODEL_CARD.md)** (Spanish).

## 🔌 API

```bash
uvicorn api.main:app --reload          # interactive documentation at http://localhost:8000/docs
```

The field names are in Spanish (`edad` = age, `ocupacion` = job, `mes` = month…); the category values keep the dataset's
original English labels.

```bash
curl -X POST http://localhost:8000/puntuar -H "Content-Type: application/json" -d '{
  "edad": 35, "ocupacion": "admin.", "estado_civil": "single", "educacion": "university.degree",
  "hipoteca": "yes", "tipo_contacto": "cellular", "mes": "may", "dia_semana": "thu",
  "dias_desde_contacto": 6, "contactos_previos": 2, "resultado_previo": "success",
  "var_empleo": -1.8, "ipc": 92.893, "confianza_consumidor": -46.2, "euribor_3m": 1.299, "num_empleados": 5099.1 }'
```

```json
{
  "probabilidad": 0.3256,
  "llamar": true,
  "umbral": 0.11,
  "valor_esperado_usd": 18.05,
  "razones": [
    {"variable": "dias_desde_contacto", "factor": "Días desde el último contacto", "valor": "6", "efecto_log_odds": 0.9356, "sentido": "sube la probabilidad"},
    {"variable": "contactado_antes", "factor": "Contactado antes", "valor": "1", "efecto_log_odds": 0.2627, "sentido": "sube la probabilidad"},
    {"variable": "euribor_3m", "factor": "Euríbor 3 meses", "valor": "1.299", "efecto_log_odds": 0.2332, "sentido": "sube la probabilidad"}
  ]
}
```

| Endpoint | What it does |
|---|---|
| `GET /salud` | service health |
| `GET /modelo` | version, assumptions, threshold, variables excluded for leakage and test metrics |
| `POST /puntuar` | one customer → calibrated probability, call or not, expected value and 3 SHAP reasons (pydantic validation of every field) |
| `POST /priorizar?capacidad=…&costo_llamada=…&beneficio_exito=…` | up to 10,000 customers sorted from highest to lowest probability; respects the call center's capacity and accepts custom costs (threshold = cost/benefit) |

## 📓 Notebooks (executed, with results)

1. [Data, leakage and validation](notebooks/01_datos_y_fuga.ipynb): imbalance, the 2008–2010 economic regime, `duration` and
   `campaign`, why stratified + temporal stress
2. [Models, imbalance and calibration](notebooks/02_modelos_desbalance_calibracion.ipynb): 2 models × 4 strategies, Platt vs.
   isotonic, test metrics
3. [Threshold, profit, SHAP and API](notebooks/03_umbral_ganancia_shap_api.ipynb): profit by threshold, sensitivity, lift by
   deciles, global and local SHAP, temporal test, API usage

The notebooks are in Spanish.

## 🚀 How to run it

Detailed guide for Windows: **[docs/GUIA_PASO_A_PASO.md](docs/GUIA_PASO_A_PASO.md)** (Spanish)

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python ../scripts/artifacts.py fetch --project bank-marketing-umbral-costo   # trained model (150 KB) from the release
pytest                                   # 30 tests
uvicorn api.main:app --reload            # API
python descargar_datos.py                # (to retrain) downloads the UCI CSV to data/raw/ (1 MB)
python -m campana.entrenar               # (optional) full training and evaluation: ~4 min
```

The trained model (150 KB) is published in the repository's
[`artifacts-v1` release](https://github.com/GUAR-NIX/PORTAFOLIO-ML/releases/tag/artifacts-v1), so the API and its tests work
**without downloading the data**.

## 📁 Structure

```
├── descargar_datos.py     downloads bank-additional-full.csv from UCI
├── src/campana/
│   ├── config.py          paths, variables, leaking variables, cost/benefit assumptions
│   ├── datos.py           reading, rebuilt year, pdays, stratified and temporal splits
│   ├── modelos.py         baseline rule, logistic, LightGBM, resampling (undersampling/SMOTE-NC), calibrator
│   ├── evaluacion.py      metrics, out of fold, profit, threshold, lift, deciles
│   ├── explicar.py        global SHAP and reasons per customer
│   ├── graficos.py        8 figures
│   ├── entrenar.py        the whole pipeline in one command
│   └── predecir.py        scorer used by the API
├── api/main.py            FastAPI
├── models/                model + calibrator + threshold (joblib, from the release) and metadata.json
├── notebooks/             3 executed notebooks
├── reports/               figures and tables (comparison, policies, deciles, sensitivity, temporal)
├── tests/                 30 tests: data, hand-computed metrics, bootstrap, models on synthetic data, API
└── MODEL_CARD.md          model card
```

## 📚 Data source

**Bank Marketing** — S. Moro, P. Rita and P. Cortez (2014), UCI Machine Learning Repository:
<https://archive.ics.uci.edu/dataset/222/bank+marketing> · DOI [10.24432/C5K306](https://doi.org/10.24432/C5K306). File
`bank-additional-full.csv` (41,188 rows, 20 variables + target), telemarketing campaigns of a Portuguese bank, May 2008 –
November 2010. License **CC BY 4.0**.

Reference: Moro, Cortez and Rita (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support
Systems 62, 22–31.

The data are not stored in Git; `descargar_datos.py` downloads them from the official site.

**License:** the **code** in this repository is MIT (see [LICENSE](LICENSE)). The **data** keep their own license, CC BY 4.0
(UCI Bank Marketing, Moro, Rita and Cortez).

---

**Erick Guarnizo** · portfolio project (machine learning)
