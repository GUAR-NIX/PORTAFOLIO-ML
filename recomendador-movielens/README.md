🇺🇸 **English** · 🇪🇸 [Español](README.es.md)

# 🎬 What should I watch next? A recommender on MovieLens 25M

A movie recommender trained on **25 million ratings** from 162 thousand users (MovieLens 25M, 1995 → 2019). It combines **implicit
collaborative filtering (ALS)**, a **content model** with genres and the **Tag Genome** (1,128 tags per movie) and **recent
popularity** in a hybrid that adapts to how much history each user has. It is evaluated as in real life, with a **global temporal
split** (train on the past, predict what each user watched afterwards) and **by user segment**, including **new users** (cold
start). It includes a **FastAPI API**, a **Streamlit app**, 3 executed notebooks and a model card.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![implicit](https://img.shields.io/badge/implicit-ALS-2a78d6)
![Tag Genome](https://img.shields.io/badge/Content-Tag%20Genome-1baf7a)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-43%20passing-success)

---

## 📌 The problem

A catalog of ~20 thousand movies, and each user has seen a few dozen. The question is not "what rating would they give
*Titanic*?" (the Netflix Prize RMSE), but **"which 10 movies do I show them today so they watch one and like it?"**. That forces
us to:

1. **Rank, not score:** top-K ranking metrics (Precision, Recall, NDCG and MAP @10).
2. **Not look at the future:** a random split (and even *leave-last-one* per user) trains on data later than the moment being
   predicted.
3. **Serve people with no history:** new users who only picked genres or rated 5 movies.
4. **Not recommend only hits:** measure catalog coverage, novelty, diversity and popularity bias.

## 🏆 Results (test: train < 2018-01-01, evaluate 2018-01 → 2019-11)

Relevant = a movie the user rated ≥ 4★ after the cutoff and had not seen. Top-10. In brackets, the bootstrap 95% CI.

**Existing users** (6,267 who had history and came back after the cutoff):

| Model | Precision@10 | Recall@10 | **NDCG@10** | MAP@10 | Coverage | Novelty |
|---|---:|---:|---:|---:|---:|---:|
| Global popularity | 0.067 | 0.031 | 0.080 | 0.042 | 1.8% | 2.1 bits |
| Recent popularity (180 days) | 0.106 | 0.057 | 0.125 | 0.066 | 1.4% | 3.2 bits |
| Content (genres + genome) | 0.094 | 0.045 | 0.109 | 0.057 | 4.2% | 2.7 bits |
| Implicit ALS | 0.127 | 0.060 | 0.148 | 0.082 | **12.7%** | **4.7 bits** |
| **Hybrid (ALS + content + recent)** | **0.142** | **0.072** | **0.166** [0.161–0.171] | 0.092 | 6.2% | 3.9 bits |
| EASE (reference, not served by the API) | 0.141 | 0.070 | 0.167 [0.161–0.172] | **0.095** | 11.2% | 3.7 bits |

**By segment** (NDCG@10; segment = the user's positives before the cutoff):

| Model | New (5-movie onboarding) | Few (1-20) | Medium (21-100) | Many (>100) |
|---|---:|---:|---:|---:|
| Users | 11,710 | 479 | 1,977 | 3,811 |
| Global popularity | 0.286 | 0.145 | 0.081 | 0.071 |
| Recent popularity | 0.364 | 0.186 | 0.110 | 0.124 |
| Content | 0.350 | 0.172 | 0.109 | 0.101 |
| Chosen genres only (no movies) | 0.225 | — | — | — |
| ALS (fold-in for new users) | 0.367 | 0.168 | 0.150 | 0.145 |
| **Hybrid** | **0.415** | **0.211** | 0.160 | 0.163 |
| EASE (reference) | 0.385 | 0.191 | **0.165** | **0.164** |

![NDCG by segment](reports/figures/02_ndcg_por_segmento.png)

👉 **The hybrid is the best servable model in every segment**. Against ALS alone, the improvement (paired bootstrap by user) is
**+0.049 NDCG for new users** [+0.046; +0.051], **+0.044 for "few"** [+0.031; +0.058], +0.010 for "medium" [+0.006; +0.014] and
+0.019 for "many" [+0.016; +0.022]. It ties with EASE on existing users and clearly beats it on cold start, without needing a
1 GB movie × movie matrix. The intervals for the 12 comparisons (hybrid vs. ALS, recent popularity and content, by segment) are
in [`reports/bootstrap_pareado.csv`](reports/bootstrap_pareado.csv).

**The honest reading:**
- **Recent popularity is a tough baseline** on a temporal split: it beats content and, for "few", ALS, because people watch new
  releases. That is why the hybrid includes it with a weight β chosen on validation.
- **Accuracy vs. discovery:** ALS covers 12.7% of the catalog and the hybrid 6.2%. The hybrid wins NDCG by pushing toward popular
  titles (mean popularity percentile 98.0 vs. 96.5 for ALS). If the business wants more discovery, it is enough to lower β.

![Accuracy vs. popularity](reports/figures/03_exactitud_vs_popularidad.png)

## ⏳ Why a global temporal split?

| Split | What is hidden | Problem |
|---|---|---|
| Random 80/20 | random ratings | trains on 2019 to "predict" 2005 |
| *Leave-last-one* per user | each user's last rating | each user has their own clock: **on average 53.8% of training happens after** the moment being predicted (measured in [notebook 1](notebooks/01_datos_y_particion_temporal.ipynb)) |
| **Global cutoff by date** (this project) | everything after the cutoff, for everyone | none: it is what happens in production |

![Activity and cutoffs](reports/figures/01_actividad_y_cortes.png)

- **Validation:** train < 2017-07-01, evaluate 2017-07 → 2017-12. **All** hyperparameters are chosen here.
- **Test:** train < 2018-01-01 (22.5 M ratings, 11.2 M positives, 150,543 users, 17,102 recommendable movies), evaluate
  2018-01 → 2019-11, **only once**.
- **New users:** they appear after the cutoff. Their **first 5 ratings** act as the welcome questionnaire (like MovieLens's real
  onboarding) and the rest is evaluated.
- The test window is long (23 months) because **few users come back**: with 6 months only 271 users were left in the "few"
  segment.

## 🧠 How it works

```mermaid
flowchart LR
    A["MovieLens 25M<br/>25 M ratings<br/>+ Tag Genome"] -->|"descargar_datos.py<br/>(MD5 verified)"| B["Parquet in chunks<br/>positive = ≥ 4★"]
    B --> C["Global temporal split<br/>validation 2017-07 · test 2018-01"]
    C --> D["Bounded search on validation<br/>ALS ×12 · content ×8<br/>hybrid ×20 · EASE ×3"]
    D --> E["Test by segment<br/>NDCG · MAP · coverage<br/>novelty · popularity bias"]
    D --> F["Final model with all the data<br/>13 MB package in models/"]
    F --> G["FastAPI<br/>/recomendar · /similares<br/>/usuario_nuevo"]
    F --> H["Streamlit"]
```

| Model | How | Hyperparameters chosen (validation) |
|---|---|---|
| Global / recent popularity | count of positives (all / last 180 days) | — |
| **Implicit ALS** (`implicit`) | factorization with confidence α, BM25 weights; new users by *fold-in* (one least-squares step with the movies fixed, milliseconds) | 128 factors, λ = 1, α = 2, BM25 |
| **Content** | movie = [Tag Genome reduced with SVD to 64 dims (72.8% of variance) · genres]; profile = average of what they liked; + popularity prior | genre weight 0.2, popularity 0.3 |
| **Hybrid** | `w·z(ALS) + (1−w)·z(content) + β·z(recent)`, with `w = n/(n+k)` | k = 30, β = 2 |
| EASE (reference) | closed-form item-item linear autoencoder (Steck 2019) | λ = 1,000 |

![Hybrid weight](reports/figures/07_peso_hibrido.png)

With k = 30, ALS weighs 12% for a new user with 5 movies (median), 30% for "few", 66% for "medium" and 88% for "many".

| Decision | Why |
|---|---|
| **Implicit signal (≥ 4★)** instead of predicting the rating | the goal is to rank what they will watch and enjoy; it is the signal most companies have (plays, purchases) |
| **Global temporal cutoff** | avoids the 53.8% of "future" that leaks in with *leave-last-one* |
| **Bounded search** (43 configurations, not the full grid) | each ALS costs 0.5-2 min; each result is saved when it finishes and the pipeline resumes if interrupted |
| **BM25 on the positives** | lowers the weight of the hits everyone watches: +0.010 NDCG vs. the best ALS without BM25 (0.118 vs. 0.108) |
| **BM25 IDF from training in the fold-in** | computing it with the evaluated batch gives different weights for the same user (there is an automated test) |
| **`threadpoolctl` when fitting ALS** | BLAS and `implicit`'s threads were competing: 16 min → 0.5-2 min per fit |
| **EASE only as a reference** | B is 17 thousand × 17 thousand (1.2 GB); it does not scale to large catalogs or fit in the API package |
| **Lightweight package to serve** (13 MB) | movie factors, content vectors, popularity and 1,500 demo users; any other user is served by fold-in |

Hybrid tuning and ALS search:

| | |
|---|---|
| ![ALS search](reports/figures/04_busqueda_als.png) | ![Hybrid grid](reports/figures/05_hibrido_rejilla.png) |

The best β (2) landed on the edge of the extended grid, with diminishing returns (+0.004 from β = 1 to β = 2). It was left that
way on purpose so as not to overfit the validation.

## 🧊 Cold start

| What do we know about the new user? | Method | NDCG@10 (11,710 new users) |
|---|---|---:|
| Nothing | recent popularity | 0.364 |
| Only 2-3 favorite genres | genre content + popularity | 0.225 |
| 5 ratings (the ones they liked) | ALS by fold-in | 0.367 |
| 5 ratings | **hybrid** (88% content + recent) | **0.415** |

**Conclusion:** asking for **5 movies** at sign-up is worth much more than asking for genres. With genres only, showing recent
popular titles is better. The API exposes all three paths.

## 📏 Beyond accuracy (existing users)

| Model | Coverage | Novelty (bits) | Genre diversity | Popularity percentile | Δ popularity vs. their history |
|---|---:|---:|---:|---:|---:|
| Global popularity | 1.8% | 2.09 | 0.71 | 99.9 | +8.0 |
| Recent popularity | 1.4% | 3.19 | 0.69 | 98.4 | +6.6 |
| Content | 4.2% | 2.71 | 0.54 | 99.5 | +7.7 |
| ALS | **12.7%** | **4.65** | 0.64 | **96.5** | **+4.7** |
| Hybrid | 6.2% | 3.88 | 0.67 | 98.0 | +6.1 |
| EASE | 11.2% | 3.74 | 0.68 | 98.1 | +6.3 |

Every model recommends movies more popular than the ones the user already watches (Δ > 0): that is the classic **popularity
bias**. The most popular 20% of the catalog concentrates the vast majority of positives ([figure](reports/figures/06_cola_larga.png)).
Content is the **least diverse** (it recommends "more of the same"), and ALS the one that discovers most.

## 🔌 API

```bash
uvicorn api.main:app --reload          # interactive documentation at http://localhost:8000/docs
```

| Endpoint | What it does |
|---|---|
| `GET /recomendar/{usuario}?n=10&metodo=hibrido` | top-N for a user in the demo package, without what they have already seen; includes segment, ALS weight and "because you liked…" |
| `POST /recomendar` | any user, from the movies they liked (fold-in, no retraining) |
| `POST /usuario_nuevo` | cold start with genres only (accepts Spanish: "ciencia ficción", "Terror") |
| `GET /similares/{pelicula}?metodo=hibrido\|als\|contenido` | similar movies by tag DNA, by co-consumption or mixed |
| `GET /buscar?q=matrix` · `GET /usuarios_demo` · `GET /generos` · `GET /modelo` · `GET /salud` | utilities |

```bash
curl -X POST "http://localhost:8000/recomendar?n=5" -H "Content-Type: application/json" \
     -d '{"le_gustaron": [1, 3114, 2355, 4886]}'
```

```json
{"metodo": "hibrido", "positivos_en_historial": 4, "peso_als": 0.118, "recomendaciones": [
  {"movieId": 6377, "titulo": "Finding Nemo (2003)", "generos": ["Adventure", "Animation", "Children", "Comedy"], "porque_te_gusto": "Bug's Life, A (1998)"},
  {"movieId": 4306, "titulo": "Shrek (2001)", "porque_te_gusto": "Monsters, Inc. (2001)"},
  {"movieId": 8961, "titulo": "Incredibles, The (2004)", "porque_te_gusto": "Monsters, Inc. (2001)"}, "…"]}
```

*Similar to The Matrix:* by **content** → The Terminator, Equilibrium, Blade Runner; by **ALS** → Fight Club, Inception, Matrix
Reloaded. They are two different ideas of "similar", and the hybrid mixes both.

## 🖥️ App

```bash
streamlit run app/app.py --server.port 8611
```

Four tabs: existing user (with a "because you liked…" explanation), new user (by genres or picking movies with a search box),
similar movies and evaluation results.

## 📓 Notebooks (executed, with results; in Spanish)

1. [Data and temporal split](notebooks/01_datos_y_particion_temporal.ipynb): implicit signal, how much future *leave-last-one*
   leaks, segments, long tail, Tag Genome
2. [Models and search](notebooks/02_modelos_y_busqueda.ipynb): ALS, content, hybrid and EASE grids; content vs. collaborative
   similarity; fold-in in milliseconds
3. [Evaluation by segment and API](notebooks/03_evaluacion_por_segmento_y_api.ipynb): metrics by segment, paired bootstrap, beyond
   accuracy, cold start, API usage

## 🚀 How to run it

Detailed guide for Windows and interview questions: **[docs/GUIA_PASO_A_PASO.md](docs/GUIA_PASO_A_PASO.md)** (Spanish) · Model
card: **[MODEL_CARD.md](MODEL_CARD.md)** (Spanish)

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python ../scripts/artifacts.py fetch --project recomendador-movielens   # model package (12 MB) from the release
python descargar_datos.py                # 262 MB from GroupLens → data/raw/ (1.2 GB)
python generar_demo.py                   # ~2 min: creates the 3 files in models/ that contain MovieLens data
pytest                                   # tests (the API ones are skipped if those 3 files are missing)
uvicorn api.main:app --reload            # API
streamlit run app/app.py                 # app
python -m recomendador.entrenar          # (optional) search + test + final model: ~1 h the first time
```

The trained model package (12 MB: factors, content vectors, demo users and metadata) is published in the repository's
[`artifacts-v1` release](https://github.com/GUAR-NIX/PORTAFOLIO-ML/releases/tag/artifacts-v1). **Three files of that package are
not published anywhere** because they contain MovieLens data, whose license does not allow redistribution: `peliculas.parquet`
(titles and genres), `demo_positivos.npz` and `demo_vistos.npz` (which movies each demo user rated). `python generar_demo.py`
rebuilds them, identical, from the data downloaded from the official site. If they are missing, the API responds `503` with that
same message and the app shows it on screen. Resources: ~3 GB peak RAM (EASE), a shared 6-core CPU, no GPU.

## 📁 Structure

```
├── descargar_datos.py     downloads ml-25m.zip from GroupLens, checks MD5 and unzips into data/raw/
├── generar_demo.py        creates in models/ the 3 files with MovieLens data (not redistributed)
├── src/recomendador/
│   ├── config.py          paths, temporal cutoffs, positive threshold, segments
│   ├── datos.py           CSV → Parquet in chunks, movies, genome, temporal split and CSR matrices
│   ├── modelos.py         popularity, ALS (fold-in, BM25), EASE, content, hybrid, genres only, top-K
│   ├── metricas.py        P/R/NDCG/AP@K, coverage, novelty, diversity, popularity bias, bootstrap
│   ├── evaluacion.py      batch evaluation of existing and new users, summary by segment
│   ├── busqueda.py        bounded, resumable search on validation
│   ├── entrenar.py        full pipeline in one command
│   ├── demo.py            generates/validates the files in models/ with MovieLens data
│   ├── graficos.py        7 figures
│   └── servicio.py        servable recommender (used by the API and the app)
├── api/main.py            FastAPI
├── app/app.py             Streamlit
├── models/                lightweight package (12 MB, in the artifacts-v1 release): factors, vectors, demo users, metadata; the rest is generated
├── notebooks/             3 executed notebooks
├── reports/               searches, test metrics (by segment and by user), paired bootstrap CIs, figures
├── tests/                 43 tests: hand-computed metrics, leak-free split, models on synthetic data, incomplete package, API
└── MODEL_CARD.md          model card
```

## 📚 Data source

**MovieLens 25M** — GroupLens Research, University of Minnesota: <https://grouplens.org/datasets/movielens/25m/> · file
<https://files.grouplens.org/datasets/movielens/ml-25m.zip>. 25,000,095 ratings and 1,093,360 tags from 162,541 users on 62,423
movies (59,047 with ratings), January 1995 – November 2019, plus the Tag Genome (15.6 M relevance scores of 1,128 tags for 13,816
movies).

**License:** the **code** in this repository is MIT (see [LICENSE](LICENSE)). The **data** keep their own license: according to
MovieLens's [official README](https://files.grouplens.org/datasets/movielens/ml-25m-README.html), use for research and education
is allowed, non-commercially, citing the source; the dataset **cannot be redistributed**. That is why the data are not stored in
Git, `descargar_datos.py` downloads them from the official site, and the three files in `models/` that contain titles or ratings
(`peliculas.parquet`, `demo_positivos.npz`, `demo_vistos.npz`) are not uploaded either and are generated with
`python generar_demo.py`. What is published (in the `artifacts-v1` release) are model parameters (factors for movies and for
1,500 anonymous users identified only by a number) and aggregated metrics.

Citation: F. Maxwell Harper and Joseph A. Konstan (2015). *The MovieLens Datasets: History and Context.* ACM Transactions on
Interactive Intelligent Systems 5(4): 19. DOI [10.1145/2827872](https://doi.org/10.1145/2827872).

Method references: Hu, Koren and Volinsky (2008), *Collaborative Filtering for Implicit Feedback Datasets* · Steck (2019),
*Embarrassingly Shallow Autoencoders for Sparse Data* · Vig, Sen and Riedl (2012), *The Tag Genome* · Ji et al. (2023), *A
Critical Study on Data Leakage in Recommender System Offline Evaluation*.

---

**Erick Guarnizo** · portfolio project (machine learning)
