🇺🇸 **English** · 🇪🇸 [Español](README.es.md)

# 🛰️ Land use with Sentinel-2 (EuroSAT): spectral indices vs. transfer learning on CPU

**Data:** 27,000 EuroSAT RGB scenes in their official splits: **16,200 training · 5,400 validation · 5,400 test**.

Are **spectral indices and texture** enough to classify land use from space, or does **transfer learning with convolutional
networks trained on CPU only** pay off? This project compares five models on EuroSAT's 10 classes (64×64 px patches at 10
m/pixel):
- **M1:** spectral GBDT.
- **M2:** frozen MobileNetV3 with a linear probe.
- **M3:** fusion of CNN embeddings and spectral indices.
- **M4:** partial fine-tuning with $D_4$ symmetry.
- **M5:** calibrated ensemble of M3 and M4.

It also measures bootstrap confidence intervals, calibrates with temperature scaling and chooses on **validation** a threshold
for abstaining and sending a parcel to a human photo-interpreter. It evaluates robustness to **simulated haze, noise and blur**,
explains the predictions with **Grad-CAM** and serves the model with **ONNX Runtime** in a FastAPI API and a Streamlit app.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-inference-005CED?logo=onnx&logoColor=white)
![Sentinel-2](https://img.shields.io/badge/EuroSAT-16%2C200%20%2F%205%2C400%20%2F%205%2C400-15803d)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-49_tests-0284c7)

---

## 📌 The problem

1. **Classes that look alike in color but not in shape.** A highway is 2–3 pixels wide inside a 640×640 m patch, and the rest is
   fields. That is why spectral averages confuse it with rivers and crops.
2. **Errors with different costs.** Confusing an annual crop with a permanent crop is less serious than calling an industrial
   zone "forest" or "water". To compare models, an **assumed** cost matrix is used, not a measured one: 18 USD per human review,
   35 USD per error within the same macro-category and 140 USD per critical error between macro-categories. Sensitivity to those
   values is analyzed below.
3. **No GPU.** Everything is trained and evaluated on a Ryzen 5 4600G with 4 threads. The full pipeline takes **11.3 min**, of
   which about 5 are the 10-epoch fine-tuning.

**Evaluation rules:**
- Everything that is **tuned** is decided on the **validation** split: the fine-tuning epoch, the temperatures, the ensemble
  weight and the threshold τ.
- The **test** split (5,400 images) is only used to report.
- The intervals are a **paired bootstrap** with 2,000 replicates: the same parcels for every model in each replicate.

---

## 🏆 Test results (5,400 unseen scenes)

| Model (CPU) | Top-1 accuracy [95% CI] | Top-2 | Macro-F1 | Log-loss | ECE | Critical errors | Assumed cost / 1,000 parcels [95% CI] | ms/image* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M1** · 54 spectral indices + texture + GBDT | 90.30% [89.50; 91.09] | 97.63% | 0.8988 | 0.2703 | 0.0116 | 374 (6.93%) | 10,668.52 USD [9,696; 11,621] | 0.96 |
| **M2** · Frozen MobileNetV3 + linear probe | 90.67% [89.83; 91.46] | 97.41% | 0.9035 | 0.2883 | 0.0077 | 347 (6.43%) | 10,013.89 USD [9,061; 10,993] | 0.69 |
| **M3** · Fusion: CNN embeddings + 54 indices + MLP | 94.33% [93.72; 94.94] | 98.80% | 0.9419 | 0.1689 | 0.0062 | 226 (4.19%) | 6,377.78 USD [5,619; 7,136] | 1.64 |
| **M4** · Partial fine-tuning of MobileNetV3 ($D_4$ + TTA) | 96.52% [96.00; 96.98] | 99.35% | 0.9639 | 0.1072 | 0.0061 | 140 (2.59%) | 3,940.74 USD [3,351; 4,556] | 1.16 |
| **M5** · Ensemble 0.75·M4 + 0.25·M3, calibrated | **96.98%** [96.50; 97.41] | **99.41%** | **0.9688** | **0.0966** | **0.0059** | **118 (2.19%)** | **3,350.93 USD** [2,813; 3,915] | 2.80 |

\*PyTorch latency, amortized over batches of 128 (M4 and M5 include horizontal TTA). Single-image inference with ONNX is measured
below. Every probability is calibrated with the temperature fitted on validation.

| Accuracy with 95% CI and cost per model | Which differences are significant? |
| :---: | :---: |
| ![Model comparison](reports/figures/02_comparacion_arquitecturas_cpu.png) | ![Bootstrap differences](reports/figures/10_bootstrap_diferencias.png) |

### Which differences are significant? (paired bootstrap, accuracy in points)

| Comparison | Difference | 95% CI | Significant? |
| :--- | ---: | :---: | :---: |
| M2 − M1 (frozen CNN vs. indices) | +0.37 | [−0.61; +1.33] | **No** |
| M3 − M2 (adding indices to the frozen CNN) | +3.67 | [+3.00; +4.39] | Yes |
| M4 − M3 (fine-tuning vs. fusion) | +2.19 | [+1.54; +2.81] | Yes |
| M5 − M4 (ensemble vs. fine-tuning alone) | +0.46 | [+0.20; +0.72] | Yes, but small |
| M5 − M1 | +6.69 | [+5.89; +7.44] | Yes |

**Reading:**
- With 16,200 training images, a **frozen** ImageNet CNN does not significantly beat the 54 spectral indices.
- The gain appears when **combining** both (M3) and, above all, when **fine-tuning** the network (M4).
- The ensemble adds half a point: statistically different from zero, but it costs more than twice the latency.

### Key findings

1. **The CNN wins on classes defined by shape, not by color.** From M1 to M5, F1 rises:
   - from 73.24% to **94.57%** for Highway (+21.33 pts);
   - from 84.47% to **96.74%** for River (+12.27 pts);
   - from 84.92% to **94.48%** for Permanent crop (+9.56 pts).

   For Forest (+0.92) and Sea/Lake (+1.16) the indices were already enough. The confusions left in M5 are geometric: 23
   permanent crops predicted as herbaceous vegetation and 18 rivers as highway. The confusion between annual and permanent crops,
   which the brief asks about, is analyzed below.
2. **Few labels → pretrained features dominate.** With **5 images per class**, the linear hybrid (embeddings + indices) reaches
   69.17% vs. 47.43% for the spectral GBDT (+21.7 pts). With 25 per class: 83.59% vs. 75.56%. With 1,000 per class the advantage
   drops to 2.8 pts (92.74% vs. 89.98%).
3. **Abstention lowers the cost even with the best model** (next section).

| Few-shot curve (5 to 1,000 images per class) | F1 per class: M1 vs. M5 |
| :---: | :---: |
| ![Few-shot curve](reports/figures/03_curva_few_shot_transfer_learning.png) | ![F1 per class](reports/figures/04_f1_por_clase_y_ganancia_transfer.png) |

### Annual crop vs. permanent crop

Both are "Agricultural", so confusing them is a **minor error** (35 USD in the assumed cost matrix), and to the naked eye in RGB
they are among the most similar classes: a plowed or fallow field and an olive grove, vineyard or orchard share furrows and
green-brown tones. Counts on the test (596 annual + 538 permanent parcels = 1,134), taken from
`reports/matriz_confusion_espectral.csv` and `reports/matriz_confusion_mejor_modelo.csv`:

| Model | Annual → permanent | Permanent → annual | Confused with each other (of 1,134) | Total errors in the two classes |
| :--- | ---: | ---: | ---: | ---: |
| M1 · spectral indices | 10 | 16 | 26 (2.29%) | 121 |
| **M5 · ensemble** | 2 | 8 | **10 (0.88%)** | 55 |

- **The network cuts this confusion by 62%** (from 26 to 10), but it is not the main error of either class. For permanent crop
  (the model's lowest *recall*, 92.19%) most errors go to **herbaceous vegetation** (23 of 42 errors, 4.3% of its parcels), not to
  annual crop (8). For annual crop, the 13 errors are spread across pasture (5), herbaceous vegetation (4), forest (2) and
  permanent crop (2). The confusion between the two adds up to 10 of M5's 55 errors in these two classes.
- **It is asymmetric:** 8 of the 10 confusions are permanent → annual. The model calls a permanent crop "annual" more often than
  the reverse.
- **Almost all are caught by abstention.** The mean confidence of those 10 predictions is 71.7%: 7 fall below τ = 0.85 and go to
  human review (7 × 18 = 126 USD). The 3 that pass as automatic have confidence 0.90, 0.96 and 0.99 (3 × 35 = 105 USD). In total
  about 231 USD of the 12,635 USD the whole test costs (1.8%).
- **Why (a hypothesis, not measured here):** the real difference between the two classes is the **crop cycle** (an annual crop
  changes with the season, a permanent one keeps its cover all year), and a single 64×64-pixel RGB image cannot see it. NIR and
  red-edge bands or a time series would probably help; that was not tested.
- **What to do depending on the use:** if the decision does not need to separate them (for example, an inventory of "agricultural
  land"), merging them removes these 10 errors; if it does (subsidies, taxes), a higher abstention threshold for this pair or
  reviewing those parcels with images from another date is advisable.

---

## 🎯 Real calibration and abstention with a threshold chosen on validation

### Temperature scaling (T fitted on validation, ECE measured on test)

| Model | T | ECE before → after | Log-loss before → after |
| :--- | ---: | :---: | :---: |
| M1 · spectral GBDT | 1.22 | 0.0273 → **0.0116** | 0.2780 → 0.2703 |
| M2 · linear probe | 1.91 | 0.0528 → **0.0077** | 0.3807 → 0.2883 |
| M3 · fusion MLP | 2.00 | 0.0347 → **0.0062** | 0.2330 → 0.1689 |
| M4 · fine-tuning | 0.72 | 0.0440 → **0.0061** | 0.1399 → 0.1072 |
| M5 · ensemble | 0.85 | 0.0445 → **0.0059** | 0.1251 → 0.0966 |

**How it is calibrated:**
- The sklearn models come out **overconfident** (T > 1).
- The fine-tuned network comes out **underconfident** (T < 1) because it was trained with 0.05 *label smoothing*.
- In M5, M3 and M4 are calibrated first, mixed with the 0.75 / 0.25 weight that minimizes log-loss on validation, and the mix
  gets its own temperature.

### A fair comparison: with and without abstention (τ chosen on validation for each model)

A parcel with a calibrated confidence below τ goes to a photo-interpreter (18 USD). The rest is classified automatically.
**Accuracy on automatic** only counts the parcels not sent to review; the **cost** includes the reviews.

| Policy | τ (validation) | Automated | Accuracy on automatic | Critical errors | Cost / 1,000 parcels [95% CI] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| M1 without abstention | — | 100% | 90.30% | 374 | 10,668.52 USD [9,696; 11,621] |
| M1 with abstention | 0.85 | 78.96% | 97.23% | 79 | 6,087.59 USD [5,609; 6,556] |
| M5 without abstention | — | 100% | 96.98% | 118 | 3,350.93 USD [2,813; 3,915] |
| **M5 with abstention** | **0.85** | **92.22%** | **99.14%** | **34** | **2,339.81 USD** [2,007; 2,676] |

**Reading:**
- **M5 with abstention vs. M5 without it:** −1,011.11 USD per 1,000 parcels, CI [−1,445; −600].
- **M5 vs. M1, both with abstention:** −3,747.78 USD, CI [−4,258; −3,232].

Both differences are significant.

**About the threshold chosen on validation:**
- With τ = 0.85, validation automated 92.11% at a cost of 2,476.48 USD.
- On test the minimum cost would have been at τ = 0.80. Choosing τ on validation costs a bit of optimism, but it does not
  contaminate the test.

### Sensitivity to the assumed costs (τ re-chosen on validation in each scenario)

| Scenario | τ | Automated | M1 cost without abst. | M5 cost without abst. | M5 cost with abst. | Saving from abstention |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (18 / 35 / 140 USD) | 0.85 | 92.22% | 10,668.52 | 3,350.93 | 2,339.81 | 30.2% |
| Review at 9 USD | 0.90 | 89.98% | 10,668.52 | 3,350.93 | 1,627.59 | 51.4% |
| Review at 36 USD | 0.75 | 95.37% | 10,668.52 | 3,350.93 | 3,176.85 | 5.2% |
| Minor error at 17.5 USD | 0.85 | 92.22% | 10,182.41 | 3,205.09 | 2,310.65 | 27.9% |
| Minor error at 70 USD | 0.85 | 92.22% | 11,640.74 | 3,642.59 | 2,398.15 | 34.2% |
| Critical error at 70 USD | 0.80 | 94.17% | 5,820.37 | 1,821.30 | 1,685.19 | 7.5% |
| Critical error at 280 USD | 0.90 | 89.98% | 20,364.81 | 6,410.19 | 3,203.33 | 50.0% |

**Reading:**
- In the 27 scenarios of `reports/sensibilidad_costos.csv` (each cost ×0.5, ×1 or ×2), M5 with abstention costs between 68.4%
  and 89.0% less than M1 without abstention.
- On the other hand, the saving from abstention **over M5** ranges from −0.5% to 65.0%: if human review is expensive and errors
  cheap, deferring stops paying off.
- The decision to abstain depends on the client's real costs. The decision to use M5 instead of M1 does not.

---

## 🔍 Diagnostic charts

| Confusion matrices (M1 vs. M5) | Calibration and cost by τ (validation vs. test) |
| :---: | :---: |
| ![Confusion matrices](reports/figures/05_matrices_confusion_espectral_vs_transfer.png) | ![Calibration and abstention](reports/figures/06_calibracion_temperatura_y_abstencion.png) |
| **Robustness: simulated haze, noise and blur** | **Occlusion sensitivity (complements Grad-CAM)** |
| ![Robustness](reports/figures/07_robustez_velo_ruido_desenfoque.png) | ![Occlusion](reports/figures/08_mapas_oclusion_espacial.png) |

### Robustness of the 5 models (test accuracy, %)

| Perturbation | M1 | M2 | M3 | M4 | M5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unperturbed | 90.30 | 90.67 | 94.33 | 96.52 | 96.98 |
| **Simulated** haze 20% | 57.61 | 64.56 | 70.26 | 75.69 | 76.09 |
| Gaussian noise σ = 10 | 24.48 | 57.93 | 57.93 | 55.19 | 56.98 |
| Gaussian noise σ = 20 | 12.52 | **38.76** | 27.04 | 29.44 | 30.74 |
| Blur σ = 1 px | 49.59 | 69.94 | 72.70 | 72.02 | 73.57 |

**Reading:**
- **No model is robust.** All were trained on clean images, with no noise or blur augmentation.
- The spectral GBDT is the most fragile: with σ = 10 it falls to 24.48%, because quantiles and gradients blow up with noise.
- With strong noise, the **frozen** CNN (M2) holds up better than the fine-tuned one: tuning the network to clean images made it
  more sensitive to noise.
- The "haze" is a synthetic wavy bright layer, not real Sentinel-2 cloud cover. EuroSAT excludes cloudy scenes.
- Next step: train with noise and blur as data augmentation.

### Grad-CAM: where the network looks (correct predictions on top, high-confidence errors below)

![Grad-CAM](reports/figures/09_grad_cam_aciertos_y_errores.png)

**How it is computed:** Grad-CAM on MobileNetV3's `features[8]` block (a 6×6 grid with a 96×96 input; the last block only gives
3×3).

**What it shows:**
- On correct highway and river predictions, the map concentrates on the road and the riverbed.
- On errors, the network looks at edges, crop textures or dark patches. For example, a river with agricultural banks ends up
  predicted as a highway with P = 98.7%.

The occlusion maps (figure 08) confirm the same with another method.

---

## ⚡ ONNX: same outputs, lower latency on CPU

Two ONNX graphs are exported with the 96×96 rescaling and the normalization **inside** the graph, so the API infers without torch:
- `mobilenetv3_eurosat_finetuned.onnx` (4.32 MB): M4.
- `mobilenetv3_imagenet_extractor.onnx` (3.72 MB): M3's embeddings.

**Verification:** on 512 test images, the maximum logit difference vs. PyTorch is **8.5·10⁻⁵** and the predicted class matches in
**100%** of cases. The automated tests check it again on the 50 samples and verify that the API (ONNX) reproduces M5's
probabilities computed with PyTorch.

| Batch | PyTorch | ONNX Runtime | Speedup |
| ---: | ---: | ---: | ---: |
| 1 image | 5.84 ms | **0.94 ms** | 6.2× |
| 64 images | 0.62 ms/img | **0.26 ms/img** | 2.4× |

Median of 300 (batch 1) and 30 (batch 64) repetitions, both engines with 4 threads and only for M4.

---

## 🧠 System architecture

```mermaid
flowchart LR
    A["EuroSAT RGB · Sentinel-2<br/>27,000 scenes 64×64 px"] -->|"descargar_datos.py"| B["Official splits<br/>16,200 train · 5,400 val · 5,400 test"]
    B --> C1["Spectral branch<br/>54 descriptors (ExG, VARI, IBW,<br/>Sobel, anisotropy, quantiles)"]
    B --> C2["CNN branch · MobileNetV3-Small<br/>ImageNet-1K, 96×96 px"]
    C1 --> D1["M1 · GBDT<br/>90.30%"]
    C2 --> D2["M2 · linear probe<br/>90.67%"]
    C1 & C2 --> D3["M3 · fusion MLP<br/>94.33%"]
    C2 --> D4["M4 · fine-tuning D4 + TTA<br/>96.52%"]
    D3 & D4 --> E["M5 · ensemble 0.75/0.25<br/>T fitted on validation<br/>96.98%"]
    E --> F["Abstention τ = 0.85 (validation)<br/>92.22% automatic · 99.14% accuracy"]
    F --> G["ONNX Runtime<br/>FastAPI API · Streamlit app"]
```

---

## 🔌 REST API (`api/main.py`) and Streamlit app (`app/app.py`)

```powershell
.\.venv\Scripts\uvicorn.exe api.main:app --reload            # API at http://localhost:8000/docs
.\.venv\Scripts\streamlit.exe run app/app.py --server.port 8616   # app
```

Request to `POST /clasificar`:

```bash
curl -X POST http://localhost:8000/clasificar -H "Content-Type: application/json" -d '{"id_parcela": "CATASTRO_084", "archivo_muestra": "08_River_03.png"}'
```

Real response from the service (the `probabilidades` field with the 10 classes is omitted; field names are in Spanish):

```json
{
  "id_parcela": "CATASTRO_084",
  "clase_predicha": "River",
  "nombre_es": "Río / cauce fluvial",
  "macro_categoria": "Cuerpo de agua",
  "confianza": 0.9284,
  "entropia_normalizada": 0.1154,
  "umbral_aplicado": 0.85,
  "decision_operativa": "CLASIFICACION_AUTOMATICA",
  "motivo_triaje": null,
  "top_3": [
    {"clase": "River", "nombre_es": "Río / cauce fluvial", "macro_categoria": "Cuerpo de agua", "probabilidad": 0.9284},
    {"clase": "Highway", "nombre_es": "Autopista / vialidad", "macro_categoria": "Infraestructura antrópica", "probabilidad": 0.0705},
    {"clase": "PermanentCrop", "nombre_es": "Cultivo permanente", "macro_categoria": "Agrícola", "probabilidad": 0.0003}
  ],
  "telemetria_espectral": {
    "exg_vegetacion": 0.0236, "vari_vegetacion": 0.3613, "indice_agua": 0.1965,
    "brillo": 0.3251, "contraste": 0.0705, "rugosidad_espacial": 0.0171,
    "alerta_velo_atmosferico": false
  }
}
```

The app lets you upload a patch or pick one of the 50 test samples. It shows the class, the calibrated confidence, the decision
(automatic or human review) and the per-class probabilities, together with the Grad-CAM for the predicted class:

![Streamlit app](reports/figures/11_app_streamlit.png)

**Models (`artifacts-v1` release, `python ../scripts/artifacts.py fetch --project eurosat-uso-de-suelo`):** `models/` weighs about
17 MB:
- `clasificador_eurosat.joblib` (4.5 MB);
- `mobilenetv3_eurosat_finetuned.pt` (4.4 MB, for Grad-CAM);
- the two ONNX files.

After that `fetch`, the API and the app work on a fresh clone. If a file is missing, the API responds **503** with the
instruction to regenerate it, and `predecir.py` raises `ArtefactoNoEncontrado`. It never silently falls back to a worse model.

---

## 🛰️ Audit of the 27,000 scenes and F1 per class

| ID | Class | Name | Macro-category | Scenes | Test | Mean ExG | (B−R)/(B+R) index | Roughness | F1 M1 | F1 M5 | Δ pts |
| :-: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `AnnualCrop` | Annual crop | Agricultural | 3,000 | 596 | −0.0101 | −0.0280 | 0.0144 | 90.86% | **97.17%** | +6.31 |
| 1 | `Forest` | Dense forest | Natural ecosystem | 3,000 | 608 | +0.0753 | +0.3198 | 0.0077 | 98.18% | **99.10%** | +0.92 |
| 2 | `HerbaceousVegetation` | Herbaceous vegetation | Natural ecosystem | 3,000 | 573 | −0.0113 | +0.0474 | 0.0207 | 91.12% | **94.48%** | +3.36 |
| 3 | `Highway` | Highway / roads | Human infrastructure | 2,500 | 496 | +0.0145 | +0.1083 | 0.0247 | 73.24% | **94.57%** | +21.33 |
| 4 | `Industrial` | Industrial zone | Human infrastructure | 2,500 | 501 | −0.0173 | +0.0501 | 0.0522 | 93.64% | **98.41%** | +4.77 |
| 5 | `Pasture` | Livestock pasture | Agricultural | 2,000 | 396 | +0.0931 | +0.2080 | 0.0108 | 88.23% | **95.63%** | +7.40 |
| 6 | `PermanentCrop` | Permanent crop | Agricultural | 2,500 | 538 | −0.0073 | −0.0164 | 0.0268 | 84.92% | **94.48%** | +9.56 |
| 7 | `Residential` | Residential zone | Human infrastructure | 3,000 | 554 | −0.0148 | +0.0754 | 0.0436 | 95.71% | **98.65%** | +2.94 |
| 8 | `River` | River / watercourse | Water body | 2,500 | 529 | +0.0406 | +0.1947 | 0.0171 | 84.47% | **96.74%** | +12.27 |
| 9 | `SeaLake` | Sea / lake | Water body | 3,000 | 609 | +0.0264 | +0.3365 | 0.0032 | 98.43% | **99.59%** | +1.16 |

![Mosaic of the 10 classes and spectral separability](reports/figures/01_mosaico_clases_y_espectro_sentinel2.png)

---

## 🚀 How to reproduce

```powershell
# 1. Environment (CPU)
py -3.14 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -e .

# 2. Download the 27,000 official images (≈90 MB of Parquet) and prepare the splits
.\.venv\Scripts\python.exe descargar_datos.py

# 3. Train, calibrate, evaluate with bootstrap, export ONNX and write reports/ (≈11 min on CPU)
.\.venv\Scripts\python.exe -m eurosat_suelo.entrenar

# 4. Figures and notebooks
.\.venv\Scripts\python.exe -m eurosat_suelo.graficos
.\.venv\Scripts\python.exe scripts\generar_notebooks.py

# 5. Tests (include ONNX = PyTorch, Grad-CAM and README figures against reports/)
.\.venv\Scripts\pytest.exe -q
```

The published figures are from the Ryzen 5 4600G. With the same seed, another CPU may move the networks' accuracy by about 0.2
points, because PyTorch does not give bit-identical results across processors; the spectral model (M1) comes out the same. If you
retrain on another machine, `tests/test_readme_cifras.py` warns that the README no longer matches your `reports/`: that is the
expected warning, not a pipeline error.

**Limitations:**
- Visible bands only (RGB): no NIR or red edge, which would separate crops and vegetation better.
- EuroSAT is European. In Ecuador it would need refitting with local scenes; the few-shot curve suggests that 25–100 per class
  already help.
- The costs are illustrative.
- The threshold τ is chosen on validation (0.85); on test the minimum cost would have been at τ = 0.80. That difference is the
  small optimism of tuning on one split and reporting on another.
- Annual and permanent crops are confused in 10 of 1,134 parcels (0.88%), mostly permanent → annual (see the analysis above).

Details in [`MODEL_CARD.md`](MODEL_CARD.md) and [`docs/GUIA_PASO_A_PASO.md`](docs/GUIA_PASO_A_PASO.md) (both in Spanish).

## 📜 Data source and license
* **Dataset:** Helber, Bischke, Dengel and Borth (2019), *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and
  Land Cover Classification*, IEEE JSTARS. Open-access Copernicus Sentinel-2 images.
* **Mirror used:** [`huggingface.co/datasets/timm/eurosat-rgb`](https://huggingface.co/datasets/timm/eurosat-rgb) (official
  train/validation/test splits).
* **License:** the **code** is MIT (see [LICENSE](LICENSE)). The **data** (EuroSAT and Copernicus Sentinel-2 images) keep their own
  license, not the code's; the 50 images in `data/muestra_eurosat/` are included only as examples.
