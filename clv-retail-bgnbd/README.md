🇺🇸 **English** · 🇪🇸 [Español](README.es.md)

# 💎 Who is still alive and what are they worth? CLV and retention in retail (BG/NBD + Gamma-Gamma)

A probabilistic system that estimates **which customers are still active**, **how many times they will buy**, **what their
average ticket will be** and **who is worth rescuing** in a retailer where churn happens silently. Evaluated on **UCI Online
Retail II** (**1.07 million lines**, 2009–2011, a British gift and homeware store) with a strict temporal split (**18 months of
calibration → 6 unseen test months**). It includes an accounting cleanup audit, an exact maximum-likelihood formulation of
**BG/NBD** and **Gamma-Gamma** (Fader, Hardie & Lee, 2005), a comparison with **RFM heuristics** and **supervised LightGBM**
(with bootstrap intervals), **validation of the rescue campaigns with the real spend of the test period**, a **FastAPI API** and
a **Streamlit app**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![BTYD](https://img.shields.io/badge/BTYD-BG%2FNBD%20%C2%B7%20Gamma--Gamma-2a78d6)
![LightGBM](https://img.shields.io/badge/Baseline%20ML-LightGBM%20Hurdle-eb6834)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-31%20passing-success)

---

## 📌 The problem

In retail without subscriptions (*non-contractual retail*), **customers do not tell you when they leave**: they simply stop
buying. That raises three traps that a traditional RFM table or an extrapolation of averages does not solve:

1. **Silent churn vs. a long cycle:** a customer who has not bought for 5 months may be gone for good or may be an active
   seasonal buyer.
2. **The frequent buyer paradox:** for the same time without buying, someone who bought every month and suddenly went quiet has
   a **much lower probability of still being alive** than someone who bought every six months.
3. **Extreme tickets with few purchases:** a customer who made a single 900 GBP purchase will not necessarily always spend 900
   GBP; **empirical Bayes shrinkage** toward the population mean is needed.

---

## 🏆 Results (test: 4,944 customers over the following 6 months, `2011-06-10 → 2011-12-09`)

| Test metric (183 unseen days) | Historical pace<br/>(heuristic) | RFM table<br/>by bands | Supervised LightGBM<br/>(Hurdle) | **BG/NBD +<br/>Gamma-Gamma** |
|---|---:|---:|---:|---:|
| AUC of the 6-month repurchase probability | 0.762 | 0.774 | 0.800 | **0.810** |
| Brier of the repurchase probability (lower is better) | 0.2178 | 0.2006 | 0.1897 | **0.1774** |
| MAE of purchases (days with an order) | 1.064 | 1.191 | 1.097 | **1.045** |
| RMSE of purchases | 1.861 | 2.742 | 2.074 | **1.784** |
| Bias of the portfolio's total count | −3.2% | −21.8% | −26.9% | **−1.4%** |
| Spearman correlation (purchases) | 0.591 | 0.566 | 0.607 | **0.624** |
| Spearman correlation (revenue GBP) | 0.608 | 0.546 | 0.603 | **0.636** |
| Aggregate portfolio revenue error | −12.4% | −23.8% | −40.9% | **−10.0%** |
| Future revenue captured in the **Top 10%** | 55.2% | 51.0% | 56.5% | **57.1% (lift 5.7×)** |
| Future revenue captured in the **Top 20%** | 70.7% | 64.6% | 71.6% | **72.0% (lift 3.6×)** |

*What is measured:* $P(\text{alive})$ is not observable (nobody tells you when they leave), so AUC and Brier are computed on
**$P(Y(6\text{ m}) \ge 1)$, the probability of buying again in the test half-year**, against whether the customer bought or not.

*How the baselines were trained:* LightGBM and the RFM table need labels, so they are trained on an **earlier window** (cutoff
`2010-12-09`, target December 2010 → June 2011) and applied to the 2011 cutoff. That target half-year does not include the
Christmas season (June–November 2011 billed 1.52 times December 2010–May 2011), which explains most of its −40.9% revenue bias.
I also tried LightGBM with the **same season** as the test (cutoff `2010-06-09`, target June → December 2010): the bias flips
(+100.5%) and gets worse (AUC 0.774, Brier 0.2580), because it only has 190 days of history to build features
([`reports/lightgbm_ventanas.csv`](reports/lightgbm_ventanas.csv)). BG/NBD needs no labels and uses all the history up to the
cutoff.

**Is the advantage over LightGBM significant?** Paired bootstrap (1,000 customer resamples, the same for both models),
difference BG/NBD + GG − LightGBM with a 95% CI:

| Metric | BG/NBD + GG | LightGBM | Difference | 95% CI | Significant? |
|---|---:|---:|---:|---:|:---:|
| Repurchase AUC | 0.810 | 0.800 | +0.010 | [+0.004; +0.017] | Yes |
| Repurchase Brier | 0.1774 | 0.1897 | −0.0124 | [−0.0158; −0.0086] | Yes |
| Spearman (purchases) | 0.624 | 0.607 | +0.018 | [+0.008; +0.029] | Yes |
| Spearman (revenue) | 0.636 | 0.603 | +0.033 | [+0.021; +0.046] | Yes |
| Top 20% capture | 72.0% | 71.6% | +0.4 pp | [−0.6; +1.2] pp | **No** |

👉 BG/NBD + Gamma-Gamma ranks and calibrates better than LightGBM, with **small but significant** differences, and its portfolio
revenue is much more accurate (−10.0% vs. −40.9%). To choose **whom to prioritize** (Top 20%), both models are equivalent: the
BG/NBD Top 20% concentrates **72.0%** of future revenue.

| | |
|---|---|
| ![Model comparison](reports/figures/07_comparacion_modelos_clv.png) | ![Segments and campaign](reports/figures/08_segmentos_y_campana_retencion.png) |

---

## 💸 Rescue campaigns: validated with the real spend of the test period

There was **no campaign at all** in the data, so its causal effect cannot be measured (that would require an A/B experiment).
What the holdout can validate is **whom each policy picks** and **how well it would have to work to pay for itself**: for each
policy, what share of those contacted came back on their own and how much margin per half-year those who did **not** come back
generated (spend observed before the cutoff, not a prediction). Assumptions: `6.00 GBP` per contact and a `30%` gross margin.

| Policy (uses only information up to the cutoff) | Contacted | Cost | Came back alone (no campaign) | Real margin per contact in the test | **Rescue needed to cover the cost** (95% CI) |
|---|---:|---:|---:|---:|---:|
| 1. Everyone with > 60 days without buying | 3,362 (68.0%) | 20,172 GBP | 39.1% | 87.18 GBP | 8.6% [7.9; 9.4] |
| 2. Classic RFM rule ($x \ge 2$ and 60–240 d inactive) | 1,016 (20.6%) | 6,096 GBP | 64.7% | 183.33 GBP | 6.8% [5.5; 8.3] |
| 3. Top 20% historical spend with > 60 d without buying | 334 (6.8%) | 2,004 GBP | 69.8% | 351.79 GBP | **3.0%** [2.3; 3.9] |
| 4. BG/NBD + GG: risk zone with expected benefit > cost | 190 (3.8%) | 1,140 GBP | 40.0% | 144.66 GBP | **3.6%** [2.5; 5.0] |

*Rescue needed:* what % of the contacted customers who did **not** come back would have to be recovered (at their historical
spending pace) to pay for the campaign. Lower is better.

👉 **What the data say:**
- Policies 3 and 4 are the most efficient and their intervals **overlap**: with these data **it cannot be claimed that the
  BG/NBD policy beats the historical-spend heuristic**. Both need less than half the rescue of contacting every inactive
  customer (8.6%).
- They differ in whom they pick: **69.8%** of those picked by policy 3 came back without a campaign (risk of giving the incentive
  to people who would have bought anyway), vs. **40.0%** for policy 4, which does pick customers at risk. Choosing between them
  requires an A/B experiment.
- Policy 4 contacts **190 of the 197 customers** in the "High-value at risk" segment (the same risk zone,
  $0.20 \le P(\text{alive}) < 0.70$ and $x \ge 2$, is used in the segmentation, the policy and the API).

**Scenario with assumptions (not validated).** The data contain no campaign, so ROI in money cannot be measured: computing it with
the margin the model itself predicts would be **circular** (policy 4 is chosen with the same formula it would be measured with).
That is why it is reported only as a scenario, with its sensitivity to the assumed rescue effectiveness
([`reports/politicas_sensibilidad.csv`](reports/politicas_sensibilidad.csv)):

| Scenario ROI (effect outside the risk zone: 4%) | Effectiveness 5% | 10% | 25% | 40% |
|---|---:|---:|---:|---:|
| 1. Everyone with > 60 days without buying | −85.2% | −78.4% | −58.1% | −37.8% |
| 2. Classic RFM rule | −69.0% | −55.1% | −13.4% | +28.3% |
| 3. Top 20% historical spend | −23.5% | +14.6% | +128.9% | +243.2% |
| 4. BG/NBD + GG (risk zone) | +6.1% | +112.1% | +430.3% | +748.5% |

The scenario's ROI depends almost entirely on the assumed effectiveness; the only robust result is that **contacting every
inactive customer loses money** under every assumption tested.

![Scenario sensitivity](reports/figures/09_sensibilidad_escenario.png)

---

## 🧹 Cleanup audit and temporal cutoff

Before fitting any probability distribution, we audited the **1,067,371 rows** of the two UCI Online Retail II sheets
(`2009-12-01` to `2011-12-09`):

| Accounting cleanup stage | Rows | % of total | Amount (GBP) | Technical reason |
|---|---:|---:|---:|---|
| 0. Total raw rows | 1,067,371 | 100.0% | 19,287,251 | Two complete annual sheets |
| 1. No `Customer ID` (guest) | 243,007 | 22.8% | 2,638,958 | The individual trajectory cannot be tracked |
| 2. Cancellations (`Invoice` starts with `C`) | 18,744 | 1.8% | −1,095,137 | Credit notes and voids |
| 3. Accounting/shipping codes (`POST`, `M`, `DOT`...) | 2,925 | 0.3% | 308,964 | Postage, bank fees and manual adjustments |
| 4. Price or quantity $\le 0$ | 61 | 0.01% | 0 | Shrinkage or adjustment records with no commercial value |
| 5. Exact line duplicates | 26,055 | 2.4% | 365,882 | Double record of the same item on the same invoice |
| **6. Clean lines kept** | **776,579** | **72.8%** | **17,068,583** | Consolidated into **32,878 purchase days** |

![Cleanup and cutoff](reports/figures/01_limpieza_y_corte_temporal.png)

- **Daily consolidation:** if a customer issues 2 invoices on the same day minutes apart, in BG/NBD it counts as **1 daily
  purchase event** with the sum of the day's amount.
- **Gamma-Gamma assumption (independence between frequency $x$ and average ticket $m_x$): it holds only approximately.** A few
  wholesalers have orders of up to `38,663 GBP`; after capping the daily ticket at the 99.5th percentile (`3,000 GBP`), the
  **linear** correlation is weak (Pearson $r = 0.159$), but the **rank** correlation is $\rho = 0.249$ (Spearman,
  $p \approx 3 \times 10^{-48}$) and does not change when capping or excluding wholesalers ($\rho = 0.249$–$0.250$): more
  frequent customers tend to have somewhat larger tickets. Practical effect: the model shrinks the ticket of very frequent
  customers too much, which contributes to underestimating their revenue (see limitations).

![Gamma-Gamma assumption](reports/figures/02_independencia_frecuencia_ticket.png)

---

## 📐 Probabilistic models: BG/NBD + Gamma-Gamma

### 1. Counting and survival: BG/NBD
Fitted by maximum likelihood on the **4,944 customers** active up to `2011-06-09` ($x, t_x, T$ in weeks):

| Parameter | Estimated value | Business interpretation |
|---|---:|---|
| $r$ (shape of $\lambda$) | **0.6830** | High heterogeneity in the buying pace across customers ($r < 1$) |
| $\alpha$ (scale of $\lambda$, weeks) | **9.4806** | Population mean rate $\mathbb{E}[\lambda] = r/\alpha = 0.072\text{ purchases/week}$ ($\approx 3.7\text{ per year}$) |
| $a$ (Beta shape of dropout $p$) | **0.1518** | Probability of dropping out after each purchase strongly skewed toward low values |
| $b$ (Beta scale of dropout $p$) | **3.3057** | Mean probability of churn after a purchase $\mathbb{E}[p] = a/(a+b) = \mathbf{4.39\%}$ |

| Frequency fit and forecast | $P(\text{alive})$ surface and the high-frequency paradox |
|---|---|
| ![BG/NBD fit](reports/figures/03_ajuste_bgnbd_frecuencia.png) | ![P(alive) surface](reports/figures/04_probabilidad_vivo_matriz.png) |

- **The silent frequent buyer paradox:** with 546 days of tenure and **270 days without buying**, a customer with $x = 12$
  purchases drops to $P(\text{alive}) \approx 6\%$, while one with $x = 1$ keeps $P(\text{alive}) \approx 89\%$ (at 180 days:
  53% vs. 92%). The test data confirm it: with more than 180 days without buying, customers with $x \ge 7$ came back less than
  those with $x$ = 3–6 (notebook 1).
- **$P(\text{alive at } T)$ vs. $P(\text{buy again in 6 months})$:** in BG/NBD dropout happens after a purchase, so
  $P(\text{alive at } T \mid x=0) = 1$. To evaluate and calibrate the real probability that a customer buys in the next
  half-year we compute the exact solution:
  $$P(Y(t) \ge 1 \mid x, t_x, T) = P(\text{alive} \mid x, t_x, T) \cdot \left[1 - \left(\frac{\alpha + T}{\alpha + T + t}\right)^{r + x}\right]$$

### 2. Monetary value and Bayesian shrinkage: Gamma-Gamma
Fitted on the **3,336 customers with repeat purchases** ($x \ge 1$):
- Parameters: **$p = 2.2995$**, **$q = 3.8383$**, **$\gamma = 484.87$** $\implies$ population mean daily ticket
  **$\mu_0 = 392.81\text{ GBP}$**.
- With $x = 1$ repeat purchase, the model gives a weight of **44.8%** to the customer's average and **55.2%** to the population
  mean; with $x \ge 3$ purchases, the customer's own history already weighs **more than 70%**.

| Calibration by deciles | Empirical Bayes shrinkage |
|---|---|
| ![Calibration](reports/figures/05_calibracion_vivo_y_compras.png) | ![Shrinkage](reports/figures/06_shrinkage_gamma_gamma.png) |

---

## 🧭 Actionable portfolio segmentation

Crossing $P(\text{alive})$, historical frequency $x$ and 6-month net CLV (30% margin, 1% monthly discount). To compare prediction
and reality on the same basis, the predicted repurchase is $P(Y(6\text{ m}) \ge 1)$:

| Strategic segment | Customers | % of portfolio | Mean $P(\text{alive})$ | Predicted repurchase (6m) | Real repurchase (6m) | Mean net CLV | Real 6m revenue (GBP) | % of future revenue | Recommended action |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Active champions** | 1,598 | 32.3% | 95.0% | 82.4% | 84.9% | 454.39 GBP | **2,955,955** | **80.4%** | VIP loyalty and early access (no aggressive discount) |
| **High-value at risk** | 197 | 4.0% | 51.8% | 38.2% | 40.6% | 113.63 GBP | 92,641 | 2.5% | **Priority personalized reactivation campaign (rescue)** |
| **New / promising** | 2,299 | 46.5% | 95.8% | 32.9% | 30.5% | 58.39 GBP | 397,155 | 10.8% | Second-purchase sequence (30-day *cross-sell*) |
| **Regular / occasional** | 811 | 16.4% | 85.4% | 52.5% | 52.7% | 92.17 GBP | 216,035 | 5.9% | Low-cost automated newsletter |
| **Inactive / lost** | 39 | 0.8% | 7.5% | 6.2% | 20.5% | 26.77 GBP | 14,498 | 0.4% | No direct budget (passive *retargeting* only) |

---

## ⚠️ Limitations

1. **Without an experiment, there is no validated ROI.** The holdout validates whom each policy picks and how well it would have
   to work to pay for itself, not the campaign's causal effect. The scenario's ROI depends almost entirely on the assumed
   effectiveness.
2. **"Inactive / lost" customers are written off too soon.** Their mean $P(\text{alive})$ is 7.5% (predicted repurchase 6.2%),
   but **20.5%** bought again and spent **4.0 times** what was expected (14,498 vs. 3,603 GBP). They are 39 very frequent
   customers with a long silence, probably seasonal buyers that BG/NBD's constant rate does not capture. In money it weighs
   little (0.4% of revenue), but it justifies keeping passive *retargeting* instead of excluding them.
3. **Christmas seasonality.** BG/NBD assumes a constant buying rate per customer; the test half-year includes the
   September–November peak and the model underestimates portfolio revenue by −10.0% (the Champions spent 1.18 times what was
   expected).
4. **Gamma-Gamma holds only approximately** (Spearman $\rho = 0.249$ between frequency and ticket), which also contributes to
   underestimating the most frequent customers.
5. **Wholesalers:** customers with orders > 3,000 GBP are capped for the model, but in practice they should be managed as B2B
   key accounts.

---

## 🧠 Architecture and technical decisions

```mermaid
flowchart LR
    A["UCI Online Retail II<br/>1,067,371 rows (2009–2011)"] -->|"descargar_datos.py"| B["datos.py<br/>Accounting cleanup · no C* or POST<br/>Daily consolidation (32,878 purchases)"]
    B --> C["Temporal cutoff 2011-06-09<br/>4,944 customers (555 d cal → 183 d test)"]
    C --> D["BG/NBD (exact MLE)<br/>r, α, a, b → P(alive), P(Y≥1), E[Y(t)]"]
    C --> E["Gamma-Gamma (MLE + shrinkage)<br/>p, q, γ → E[M | x, m_x]"]
    C -.-> F["Earlier windows 2010-12-09 / 2010-06-09<br/>RFM table · LightGBM Hurdle (no leakage)"]
    D & E --> G["Discounted net CLV (6m)<br/>+ 5 segments + risk zone"]
    G & F --> H["Holdout evaluation<br/>bootstrap · validated policies · scenario"]
    G --> I["FastAPI (/valorar, /priorizar)<br/>Streamlit app (customer profile)"]
```

| Technical decision | Why |
|---|---|
| **Consolidation by purchase day** | Avoids counting as a "repurchase" two invoices issued minutes apart on the same day |
| **Cap the daily ticket at `3,000 GBP` (p99.5)** | Separates wholesale distributors of up to 38.7 k GBP that would distort Gamma-Gamma's $\gamma$ scale |
| **My own analytical implementation in `scipy`** | Exact log-likelihood with `gammaln`, `betaln` and analytic continuation of ${}_2F_1$ (verified with 64-node Gauss-Legendre quadrature), without depending on archived packages |
| **Expose both $P(\text{alive at } T)$ and $P(Y(t) \ge 1)$** | Solves the classic limitation of $P(\text{alive}\mid x=0)=1$ and provides a purchase probability that can be evaluated against what was observed |
| **LightGBM trained on an earlier window** | It is the only way to train a supervised model without looking at the test period; it is also compared with the same-season window |
| **Validate policies with real spend and not with the model** | Avoids the circular reasoning of measuring a policy with the same formula it was chosen with |

---

## 🔌 FastAPI API

```bash
uvicorn api.main:app --reload          # interactive documentation at http://localhost:8000/docs
```

```bash
curl -X POST http://localhost:8000/valorar -H "Content-Type: application/json" -d '{
  "id_cliente": "13093", "frecuencia": 6, "recencia_dias": 240, "edad_dias": 490, "ticket_medio": 520.0
}'
```

```json
{
  "prob_vivo": 0.5037,
  "prob_recompra": 0.4284,
  "compras_esperadas": 1.087,
  "ticket_esperado_gbp": 498.3,
  "ingreso_esperado_gbp": 541.56,
  "clv_neto_gbp": 156.96,
  "inactividad_dias": 250.0,
  "segmento": "En riesgo de alto valor",
  "accion_recomendada": "Campaña prioritaria de reactivación personalizada (rescate)",
  "conviene_contactar_rescate": true,
  "beneficio_neto_rescate_gbp": 34.02,
  "id_cliente": "13093"
}
```

The field names are in Spanish (`prob_vivo` = P(alive), `prob_recompra` = repurchase probability, `clv_neto_gbp` = net CLV…).
`beneficio_neto_rescate_gbp` uses the assumption of 25% effectiveness (configurable in the request): it serves for ranking, it
is not a validated profit.

| Endpoint | What it does |
|---|---|
| `GET /salud` | Service health |
| `GET /modelo` | Estimated BG/NBD and Gamma-Gamma parameters, financial assumptions and test metrics |
| `POST /valorar` | Values an individual customer ($P(\text{alive})$, $P(\text{repurchase})$, purchases, shrunk ticket, net CLV, segment and rescue benefit) with Pydantic validation ($T \ge t_x$) |
| `POST /priorizar?modo=clv\|rescate&capacidad=…` | Ranks a portfolio of up to 5,000 customers by net CLV or by expected reactivation benefit, respecting the maximum quota |

---

## 🖥️ Streamlit app

```bash
streamlit run app/app.py --server.port 8615
```

Three tabs: **look up a customer** by their `Customer ID` and see their net CLV, $P(\text{alive})$, repurchase probability,
segment, recommended action and what they actually bought in the test; **simulate** a hypothetical customer with the same engine
as the API; and **portfolio and policies** (segments, validated policies and download of the rescue list). It uses the saved
model and [`reports/cartera_clientes.csv`](reports/cartera_clientes.csv), so it does not need the raw data.

![Streamlit app](reports/figures/10_app_streamlit.png)

---

## 📓 Notebooks (executed, with results; in Spanish)

1. [Data, cleanup audit and temporal cutoff](notebooks/01_datos_limpieza_y_corte_temporal.ipynb): accounting rules, daily
   consolidation, monthly seasonality, distributions of the BTYD matrix, real repurchase by frequency and inactivity, and the
   Gamma-Gamma assumption.
2. [BG/NBD, Gamma-Gamma and test evaluation](notebooks/02_bgnbd_gamma_gamma_y_evaluacion.ipynb): MLE parameters, the frequent
   buyer paradox table, calibration by deciles, shrinkage, bootstrap against LightGBM and comparison of training windows.
3. [Segmentation, validated policies and service](notebooks/03_segmentacion_retencion_y_api.ipynb): segments and where the model
   is wrong, rescue policies validated with the holdout, scenario and sensitivity, API and app.

---

## 🚀 How to run it

Detailed guide for Windows with interview questions: **[docs/GUIA_PASO_A_PASO.md](docs/GUIA_PASO_A_PASO.md)** (Spanish) ·
Technical card: **[MODEL_CARD.md](MODEL_CARD.md)** (Spanish)

```powershell
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python ..\scripts\artifacts.py fetch --project clv-retail-bgnbd   # trained model from the artifacts-v1 release
pytest                                   # 31 automated tests
uvicorn api.main:app --reload            # API at http://localhost:8000/docs
streamlit run app/app.py                 # app at http://localhost:8501
python descargar_datos.py                # generates data/raw/online_retail_ii.csv
python -m clv.entrenar                   # retrains everything and regenerates figures and tables (~20 s)
```

---

## 📁 Structure

```text
├── descargar_datos.py     downloads/converts UCI Online Retail II to data/raw/online_retail_ii.csv
├── src/clv/
│   ├── config.py          paths, temporal cutoffs, risk zone and business assumptions
│   ├── datos.py           cleanup audit, daily consolidation and BTYD matrix (x, t_x, T, m_x)
│   ├── modelos.py         BG/NBD (exact MLE + 2F1/quadrature), Gamma-Gamma, heuristics and LightGBM
│   ├── evaluacion.py      holdout metrics, paired bootstrap, calibration, GG assumption and capture curves
│   ├── segmentacion.py    5 segments, policies validated with the holdout and scenario with sensitivity
│   ├── graficos.py        9 figures in reports/figures/
│   ├── entrenar.py        full pipeline in one command
│   └── predecir.py        valuation engine used by the API and the app
├── api/main.py            FastAPI service (/salud, /modelo, /valorar, /priorizar)
├── app/app.py             Streamlit app (customer profile, simulator and portfolio)
├── models/                modelo_clv.joblib (from the release) and metadata.json
├── notebooks/             3 executed notebooks
├── reports/               9 figures + app screenshot, 14 CSV tables and resultados.json
├── tests/                 31 tests (data, BTYD math, evaluation, policies, bootstrap, API and app)
├── MODEL_CARD.md          technical model card
└── docs/GUIA_PASO_A_PASO.md  reproduction guide and interview questions
```

---

## 📚 Data source and references

- **Online Retail II** — Daqing Chen, Sai Laing Sain and Kun Guo (2012), UCI Machine Learning Repository:
  <https://archive.ics.uci.edu/dataset/502/online+retail+ii> · DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D). License
  **CC BY 4.0**.
- **License:** the **code** in this repository is MIT (see [LICENSE](LICENSE)). The **data** (Online Retail II) keep their own
  license, CC BY 4.0, and are not stored in Git: `descargar_datos.py` downloads them from the official site.
- Fader, P. S., Hardie, B. G. S. and Lee, K. L. (2005). *"Counting Your Customers" the Easy Way: An Alternative to the
  Pareto/NBD Model.* Marketing Science, 24(2), 275–284.
- Fader, P. S., Hardie, B. G. S. and Lee, K. L. (2005). *RFM and CLV: Using Iso-Value Curves for Customer Base Analysis.*
  Journal of Marketing Research, 42(4), 415–430.

---

**Erick Guarnizo** · portfolio project (machine learning)
