<div align="center">
  <img src="docs/assets/logo.svg" width="76" alt="Netflix Content Strategy Analysis logo">
  <h1>Netflix Content Strategy Analysis</h1>
  <p><b>Four content-strategy questions, each answered with a statistical test, a held-out validation or a baseline comparison, plus a 10-page dashboard to explore the evidence.</b></p>
  <p>
    <a href="https://github.com/nayana3333/vois-netflix-content-analytics/actions/workflows/verify.yml"><img src="https://github.com/nayana3333/vois-netflix-content-analytics/actions/workflows/verify.yml/badge.svg" alt="verify"></a>
    <img src="https://img.shields.io/badge/python-3.13-3776ab" alt="python 3.13">
    <img src="https://img.shields.io/badge/tests-91-2ea44f" alt="91 tests">
    <img src="https://img.shields.io/badge/titles-7%2C787-555" alt="7,787 titles">
    <img src="https://img.shields.io/badge/hypotheses-3%20of%204%20supported-555" alt="3 of 4 hypotheses supported">
    <img src="https://img.shields.io/badge/dashboard-10%20pages-FF4B4B?logo=streamlit&logoColor=white" alt="10-page Streamlit dashboard">
    <img src="https://img.shields.io/badge/deploy-Render%20ready-46e3b7?logo=render&logoColor=white" alt="Render ready">
  </p>
  <p>
    <a href="notebooks/Netflix_Analysis.ipynb"><b>Notebook</b></a> &nbsp;·&nbsp;
    <a href="#interactive-dashboard"><b>Dashboard</b></a> &nbsp;·&nbsp;
    <a href="#the-four-hypotheses--tested-not-assumed">Hypotheses</a> &nbsp;·&nbsp;
    <a href="#every-decision-question-and-where-to-see-it">Where to see each answer</a> &nbsp;·&nbsp;
    <a href="#results-at-a-glance">Results</a> &nbsp;·&nbsp;
    <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
    <a href="#architecture--repository-structure">Architecture</a> &nbsp;·&nbsp;
    <a href="#how-to-run">Run it</a> &nbsp;·&nbsp;
    <a href="#deploying-to-render">Deploy</a> &nbsp;·&nbsp;
    <a href="#what-is-built-and-where-it-stops">Limits</a>
  </p>
  <sub>Data Analysis Internship project · Vodafone Idea Foundation (VOIS) × Edunet Foundation · built by Nayana S</sub>
</div>

<br>

<p align="center"><img src="docs/screenshots/demo.gif" width="860" alt="Dashboard walkthrough: overview, content mix, genre growth, country sourcing, clustering, live prediction, model evaluation and forecast"></p>

---

## Table of Contents

- [Why This Project Exists](#why-this-project-exists)
- [The Four Hypotheses — Tested, Not Assumed](#the-four-hypotheses--tested-not-assumed)
- [Interactive Dashboard](#interactive-dashboard)
- [Results at a Glance](#results-at-a-glance)
- [How It Works](#how-it-works)
- [Methodology: What Makes This Rigorous](#methodology-what-makes-this-rigorous)
- [Data Quality](#data-quality)
- [Key Findings](#key-findings)
- [Architecture & Repository Structure](#architecture--repository-structure)
- [How to Run](#how-to-run)
- [Testing & Continuous Integration](#testing--continuous-integration)
- [Deploying to Render](#deploying-to-render)
- [Notebook Structure](#notebook-structure)
- [Skills Demonstrated](#skills-demonstrated)
- [Data](#data)
- [What Is Built, and Where It Stops](#what-is-built-and-where-it-stops)
- [Built With](#built-with)
- [Author](#author)

---

## Why This Project Exists

Every catalog dollar Netflix spends acquiring or producing a title is a resource-allocation decision. Most public "Netflix EDA" notebooks stop at pretty charts — this project instead treats the dataset as **evidence for four decisions a content team is implicitly making**, and refuses to call a result "supported" unless a statistical test says so.

| # | Decision Question |
|---|---|
| **D1** | Is Netflix shifting investment toward TV Shows or Movies — and is that shift statistically real? |
| **D2** | Which genres are structurally growing vs. shrinking, with significance, not eyeballing? |
| **D3** | How concentrated is content sourcing by country — is that a strategic risk? |
| **D4** | Can a title's target audience be predicted from metadata alone, at scale? |

## The Four Hypotheses — Tested, Not Assumed

| Hypothesis | Test | Result |
|---|---|---|
| **H1** — TV-share trend is real, not noise | Linear regression, TV-Show share of yearly additions vs. year | ❌ **Not supported** — p = 0.517 (share went from 34% in 2015 to 35% in 2020) |
| **H2** — Top genres show significant growth trends | Per-genre linear regression, 2015–2020 | ✅ **Supported** — 7 of 8 top genres significant (p < 0.05) |
| **H3** — Country sourcing is concentrated | Herfindahl-Hirschman Index (HHI) on primary country | ✅ **Supported** — HHI = 1,870 (US alone = 40% of titles with a known country) |
| **H4** — Metadata predicts audience segment above baseline | Random Forest vs. majority-class baseline, held-out test set **+ 5-fold cross-validation** | ✅ **Supported** — 60% accuracy vs. 46% baseline; 58.2% ± 0.7% under CV vs. 55.2% ± 0.5% for a Logistic Regression baseline |

> **H1 is deliberately reported as failing.** A project optimized to "look impressive" would suppress or spin a null result. This one reports it plainly — the year-to-year TV-share swings are statistically indistinguishable from noise — because that's what the data actually says.

### Every decision question, and where to see it

| Question | Dashboard page | Notebook | Code | Checked by tests |
|---|---|---|---|---|
| **D1** Is the TV/Movie mix shifting? | Content Mix | §6 | `analysis.tv_share_trend`, `trend_test` | `TestTrendTest`, `TestContentMix` |
| **D2** Which genres are really growing? | Genre Growth | §7 | `analysis.genre_trends` | `TestGenreTrends` |
| **D3** Is sourcing too concentrated? | Country Sourcing | §8 | `analysis.country_concentration` | `TestCountryConcentration` |
| **D4** Can the audience be predicted from metadata? | Predict a Title, Model Evaluation | §11, §11.1, §11.2 | `modeling.train_audience_classifier`, `explain_prediction` | `TestClassifier`, `TestPersistence`, `TestTitleInput` |
| Audience vs. category association | Audience Segments | §9 | `analysis.audience_association` | `TestRealData` |
| Content groupings | Clustering | §10 | `modeling.silhouette_by_k`, `cluster_catalog` | `TestClustering` |
| Catalog growth outlook | Growth Forecast | §12 | `modeling.catalog_forecast` | `TestForecast` |
| Is the data trustworthy? | Data Explorer (quality report) | §5 | `data.clean_catalog`, `data_quality_report` | `TestCleanCatalog`, `TestRealCatalog` |

## Interactive Dashboard

Beyond the notebook, the full analysis is wrapped in a **10-page Streamlit + Plotly dashboard** with sidebar navigation: live filters, an interactive K-Means explorer, a Random Forest classifier you can query in real time with a **per-prediction SHAP explanation**, an adjustable-horizon forecast, and a searchable/downloadable data explorer.

| Page | What it answers |
|---|---|
| **Overview** | The four hypotheses and their verdicts at a glance, with the decision rule behind each |
| **Content Mix** | H1 — is the Movie / TV Show split really shifting? |
| **Genre Growth** | H2 — which genres have a statistically significant trend? (filterable) |
| **Country Sourcing** | H3 — HHI and the top sourcing countries (adjustable count), with unknown-origin titles left out of the shares |
| **Audience Segments** | How Kids / Family-Teens / Teens / Adults split across Movies and TV Shows (chi-square + effect size) |
| **Clustering** | K-Means with the silhouette score picking k; pick k and axes yourself |
| **Predict a Title** | Describe a hypothetical title → predicted segment, probabilities and a SHAP explanation |
| **Model Evaluation** | Random Forest vs. Logistic Regression under 5-fold CV, confusion matrix, per-segment report |
| **Growth Forecast** | Linear forecast with a 95% prediction interval and a held-out-years error |
| **Data Explorer** | Search and filter the catalog, export the slice as CSV, see what cleaning fixed |

<table>
<tr>
<td width="50%">

**Overview — hypothesis scorecard**
![Overview](docs/screenshots/01_overview.png)

</td>
<td width="50%">

**Content Mix trend**
![Content Mix](docs/screenshots/02_content_mix.png)

</td>
</tr>
<tr>
<td width="50%">

**Genre Growth (filterable)**
![Genre Growth](docs/screenshots/03_genre_growth.png)

</td>
<td width="50%">

**Country Sourcing**
![Country Sourcing](docs/screenshots/04_country_sourcing.png)

</td>
</tr>
<tr>
<td width="50%">

**Audience Segments**
![Audience Segments](docs/screenshots/05_audience_segments.png)

</td>
<td width="50%">

**K-Means cluster explorer**
![Clustering](docs/screenshots/06_clustering.png)

</td>
</tr>
<tr>
<td width="50%">

**Live prediction + SHAP explanation**
![Predict a Title](docs/screenshots/07_predict_a_title.png)

</td>
<td width="50%">

**Model evaluation (cross-validated)**
![Model Evaluation](docs/screenshots/08_model_evaluation.png)

</td>
</tr>
<tr>
<td width="50%">

**Growth forecast with prediction interval**
![Growth Forecast](docs/screenshots/09_growth_forecast.png)

</td>
<td width="50%">

**Searchable data explorer**
![Data Explorer](docs/screenshots/10_data_explorer.png)

</td>
</tr>
</table>

### What makes the dashboard more than a UI wrapper

- **"Predict a Title"** doesn't just return a label — it runs a live SHAP explanation showing *which specific features* pushed *that specific input* toward its predicted segment, red for "toward," blue for "away from." Inputs are validated before they reach the model.
- **"Model Evaluation"** shows the cross-validated Random Forest vs. Logistic Regression comparison, so the model choice is justified by evidence in the same interface a reviewer is looking at.
- **"Data Explorer"** lets anyone search/filter the 7,787-title catalog and export the filtered slice as CSV — no need to trust a static chart.
- Every number in the dashboard is computed from `data/Netflix_Dataset.csv` — nothing is hardcoded, and the notebook reports identical figures because both use the same `netflix_analytics` package.
- Fast by design: the classifier is trained once at build time and loaded from disk, results are cached, and SHAP is imported only when the Predict page is opened.

## Results at a Glance

Charts exported directly from the notebook's actual execution:

| Content Mix Trend | Genre Growth Significance |
|---|---|
| ![TV share trend](docs/figures/01_tv_share_trend.png) | ![Genre growth](docs/figures/02_genre_growth_trends.png) |

| Country Sourcing Concentration | Audience Segment Mix |
|---|---|
| ![Country concentration](docs/figures/03_country_concentration.png) | ![Audience segment mix](docs/figures/04_audience_segment_mix.png) |

| K-Means Cluster Selection (Silhouette) | Random Forest Feature Importance |
|---|---|
| ![Silhouette scores](docs/figures/05_kmeans_silhouette.png) | ![Feature importance](docs/figures/06_rf_feature_importance.png) |

| Catalog Growth Forecast (Holdout-Validated) | Model Comparison (5-fold CV) |
|---|---|
| ![Growth forecast](docs/figures/07_catalog_growth_forecast.png) | ![Model comparison](docs/figures/08_model_comparison.png) |

| SHAP Explainability (per-feature impact across the model) |
|---|
| ![SHAP summary](docs/figures/09_shap_summary.png) |

## How it works

```mermaid
flowchart LR
    C["Netflix_Dataset.csv<br/>7,789 raw rows"] --> V["Validate and clean<br/>duplicates, dates, garbled text,<br/>duration, genres, countries"]
    V --> A["Statistical tests<br/>trend regression, HHI,<br/>chi-square + Cramer's V"]
    V --> M["Models<br/>Random Forest vs Logistic Regression,<br/>K-Means, linear forecast"]
    A --> S["Hypothesis scorecard<br/>supported or not, with evidence"]
    M --> S
    M --> E["SHAP explanation<br/>for each prediction"]
    S --> D["10-page Streamlit dashboard"]
    E --> D
    S --> N["Notebook report and<br/>exported figures"]
```

The same package runs behind the notebook, the dashboard and the tests, so a number can only be written down once.

## Methodology: What Makes This Rigorous

- **Duration is split by type before comparison** — the raw `Duration` field mixes minutes (movies) and seasons (TV shows) in one text column; treating them as one numeric scale would make cross-category comparisons meaningless.
- **Trend claims are tested, not eyeballed.** Every "genre X is growing" or "TV shows are rising" statement is backed by a regression p-value, not a chart that looks like it's going up. Only complete years (2015–2020) are used; 2021 is a partial year in this extract.
- **Concentration excludes "Unknown".** Titles with no listed country are a data gap, not a supplier; counting them as one would understate the HHI.
- **Significance is paired with effect size.** With thousands of titles a chi-square test is nearly always "significant", so the audience-segment association is also reported as Cramér's V (small, 0.16).
- **Clustering uses a justified k.** K-Means is run for k=2..6 and the silhouette score picks k=3 (score 0.432), rather than assuming 3 clusters upfront. The resulting cohorts are named in business terms: *TV Series*, *International Co-Productions*, *Standard Single-Market Movies*.
- **The forecast is validated on a genuine holdout**, not training-set fit. The last 2 years (2019–2020) are held out and never seen during fitting; the reported 22% MAPE is the honest, unseen-data error — a linear trend over-forecasts 2020, plausibly reflecting COVID-era production slowdowns. The forecast is drawn with a 95% prediction interval, not a single line.
- **The classifier's accuracy is reported against a baseline**, not in isolation — 60% only means something next to the 46% you'd get by always guessing the majority class ("Adults").
- **A single train/test split isn't trusted on its own.** The classifier is re-validated with 5-fold stratified cross-validation (58.2% ± 0.7%) and compared against a Logistic Regression baseline (55.2% ± 0.5%) on the same folds — the Random Forest's added complexity is only kept because it measurably earns it.
- **Feature importance isn't taken as explanation.** `feature_importances_` says which features matter on average across the forest; SHAP values decompose *individual* predictions into per-feature contributions, which is also what powers the live per-title explanation in the dashboard.
- **Reproducibility is enforced, not claimed.** A CI workflow re-installs dependencies, runs the test suite and re-executes the entire notebook on every push — see [Testing & Continuous Integration](#testing--continuous-integration).

## Data Quality

The raw file has real problems, and the cleaning step (`netflix_analytics/data.py`) fixes each one explicitly instead of letting it distort a result. The Data Explorer page shows the same report live.

| Issue in the raw file | Fix | Effect |
|---|---|---|
| Duplicate `Show_Id` rows | Dropped | 7,789 → 7,787 titles |
| Release dates with stray whitespace fail to parse | Stripped before parsing | 88 dates recovered instead of silently becoming "missing" |
| Garbled accented characters in text (mojibake, e.g. `Ã©` for `é`) | Repaired element-wise | 2,757 text cells fixed, so names and countries match correctly |
| Mixed units in `Duration` | Split into number + unit (minutes / seasons) | Duration comparable within a category |
| Multi-valued `Type` and `Country` cells | Split into lists, first country = primary country | Per-genre trends and HHI become possible |
| 507 titles with no country | Labelled "Unknown" and excluded from HHI | Concentration not understated |

## Key Findings

1. **Content mix**: TV-Show share was 34% in 2015 and 35% in 2020 with a year-to-year trend that is statistically indistinguishable from noise (p = 0.517) — don't over-commit production budget to a TV-Show pivot on this evidence alone.
2. **Genre growth**: 7 of the top 8 genres trend upward significantly; International Movies, Dramas, and Comedies lead on absolute growth — the defensible genres for continued investment. Documentaries are the one top genre whose growth is not statistically distinguishable from flat.
3. **Sourcing risk**: HHI of 1,870 (moderately concentrated) with 40% US dependency and 67% from the top 5 countries (among titles with a known country) — a real diversification consideration.
4. **Audience-segment tagging**: A Random Forest classifier can auto-tag new titles by target audience at 60% accuracy (vs. 46% baseline; 58.2% under cross-validation, beating a 55.2% Logistic Regression baseline), viable as first-pass triage with human review on the weaker "Family/Teens" segment (precision 37%). SHAP analysis shows genre tags ("Children & Family Movies", "Kids' TV", "Crime TV Shows") and runtime drive individual predictions more than year or number of genres.
5. **Forecasting discipline**: Present catalog-growth forecasts as a range (22% holdout MAPE), not a single confident number.

## Architecture & Repository Structure

The analysis logic is plain Python with no Streamlit dependency, so the notebook, the dashboard, the training script and the tests all call the same tested code.

```
vois-netflix-content-analytics/
├── app.py                       # Streamlit entry point: page config, navigation, data-validation guard
├── netflix_analytics/           # Analysis package (no UI code)
│   ├── config.py                #   Single source of truth: thresholds, paths, segment mapping
│   ├── data.py                  #   Load, validate, clean, data-quality report
│   ├── analysis.py              #   Trend tests, HHI, chi-square + Cramér's V, hypothesis scorecard
│   ├── modeling.py              #   Classifier, SHAP, K-Means, forecast, model persistence
│   └── train.py                 #   CLI: python -m netflix_analytics.train
├── dashboard/                   # Presentation layer
│   ├── views/                   #   One module per page
│   ├── charts.py                #   Pure Plotly figure builders
│   ├── components.py            #   Shared UI pieces (headers, insight boxes, badges)
│   ├── state.py                 #   Cached accessors for data, model and results
│   └── style.py                 #   Palette, Plotly template, CSS
├── tests/                       # 91 tests: data, analysis, modeling, charts, full app (Streamlit AppTest)
├── notebooks/
│   └── Netflix_Analysis.ipynb   # Full narrative analysis, executed end-to-end, 0 errors
├── data/
│   └── Netflix_Dataset.csv      # 7,789 raw rows (7,787 after cleaning)
├── docs/
│   ├── figures/                 # Charts exported from the notebook
│   └── screenshots/             # Dashboard screenshots + demo.gif
├── scripts/export_figures.py    # Re-exports docs/figures from the executed notebook
├── .streamlit/config.toml       # Theme and server settings
├── render.yaml                  # Render Blueprint (deployment config)
├── requirements.txt             # Runtime dependencies (pinned)
├── requirements-dev.txt         # + tests, linting, notebook tooling
├── pyproject.toml               # Ruff and pytest configuration
├── .python-version              # 3.13
└── .github/workflows/verify.yml # CI: lint, tests, training CLI, notebook re-execution
```

Engineering decisions worth knowing about:

- **Logic and UI are separate.** Chart builders return figures and take plain data; page modules only arrange them. This is what makes the analysis unit-testable.
- **Train once, load fast.** `python -m netflix_analytics.train` fits the Random Forest and saves it with its metrics. The app loads it from disk and retrains only if the file is missing or stale (model version, scikit-learn version or dataset hash changed), so a cold start never waits on training.
- **Defensive inputs.** The dataset is validated on load (a clear error page instead of a stack trace), and the prediction form builds a validated `TitleInput` before anything reaches the model.
- **One config module.** Thresholds (α = 0.05, HHI cut-offs, the rating → segment mapping, the analysis window) live in `netflix_analytics/config.py`, so a rule is never defined twice. Data and artifact paths can be overridden with `NETFLIX_DATA_PATH` / `NETFLIX_ARTIFACT_DIR`.
- **Accessible, consistent charts.** A fixed-order, colour-vision-safe palette where each entity (Movie, TV Show, each audience segment) keeps its colour on every page, no dual-axis charts, and status shown with an icon and a label, never colour alone.

## How to Run

```bash
git clone https://github.com/nayana3333/vois-netflix-content-analytics.git
cd vois-netflix-content-analytics
python -m venv .venv
.venv\Scripts\activate      # Windows  (use: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
python -m netflix_analytics.train   # optional: pre-builds the model (the app builds it on first run otherwise)
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`.

### To reproduce

```bash
pip install -r requirements-dev.txt
```

| To reproduce | Command | Time |
|---|---|---|
| All tests (91) | `pytest` | about 25 s |
| Lint and format check | `ruff check . && ruff format --check .` | seconds |
| Build the model artifact | `python -m netflix_analytics.train` | about 7 s |
| Every number and chart in this README | `jupyter nbconvert --to notebook --execute --inplace notebooks/Netflix_Analysis.ipynb` | about 30 s |
| Refresh `docs/figures/` from the executed notebook | `python scripts/export_figures.py` | instant |

## Testing & Continuous Integration

- **Unit tests** cover data cleaning (dates, duplicates, mojibake, durations), every statistical function, the classifier (feature encoding, input validation, persistence and staleness), clustering, the forecast and its prediction interval, and the chart builders.
- **App tests** drive the real Streamlit app with `AppTest` — every page renders without an exception, the Overview reports all four hypotheses, and the Data Explorer's search, filters and empty state are exercised.
- **CI** ([`.github/workflows/verify.yml`](.github/workflows/verify.yml)) runs on every push and pull request to `main`: it installs the pinned dependencies from scratch, lints, runs the tests, checks that the training CLI builds the model artifact, and re-executes the entire notebook, failing the build on any cell error. The "Verify" badge at the top reflects the live status of that workflow.

## Deploying to Render

The repo is deploy-ready: [`render.yaml`](render.yaml) is a Render Blueprint, so there is nothing to configure by hand.

1. Push the repo to GitHub.
2. In the Render dashboard choose **New → Blueprint** and select this repo.
3. Render reads `render.yaml`, installs `requirements.txt`, trains the model in the build step (`python -m netflix_analytics.train`), and starts the app with `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.
4. Put the resulting `onrender.com` URL in the "live dashboard" links at the top of this README.

| Setting | Value | Why |
|---|---|---|
| Python | 3.13 (from `.python-version`) | Matches local and CI |
| Build command | `pip install -r requirements.txt && python -m netflix_analytics.train` | Model is ready before the first request |
| Start command | `streamlit run app.py --server.port $PORT --server.address 0.0.0.0` | Binds to Render's port on all interfaces |
| Health check | `/_stcore/health` | Streamlit's built-in endpoint |
| `MALLOC_ARENA_MAX=2` | environment | Trims about 20 MB of memory overhead |
| `STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=type` | environment | Visitors see an error type, never a stack trace |

**Memory and plan.** The app is sized for the Free plan's 512 MB: it was tested under a 512 MB memory cap with three visitors at once opening every page, including Clustering and the SHAP-based Predict page, and peaked at about 360 MB with no restarts. The silhouette step in clustering is the one place that needed care — scikit-learn's default would build a distance matrix of several hundred MB, so its working memory is capped in `netflix_analytics/config.py`. Check the **Metrics** tab in Render after the first deploy; if it ever reports out-of-memory restarts, switch the plan in `render.yaml` to `standard` (2 GB). Free services also spin down after 15 minutes without traffic, so the first visit after a quiet spell takes about a minute to wake up.

## Notebook Structure

| Section | Content |
|---|---|
| 1–2 | Business context & hypotheses |
| 3–5 | Setup, data load, cleaning & feature engineering |
| 6 | H1 — content mix trend test |
| 7 | H2 — genre growth trend test |
| 8 | H3 — country concentration (HHI) |
| 9 | Audience segment × category association (chi-square + Cramér's V) |
| 10 | Content clustering (K-Means, silhouette-selected k) |
| 11 | H4 — audience-segment classifier (Random Forest) |
| 11.1 | Model rigor — 5-fold cross-validation vs. Logistic Regression baseline |
| 11.2 | Explainability — SHAP per-prediction feature contributions |
| 12 | Growth forecast with holdout validation (MAPE) and prediction interval |
| 13 | Hypothesis test summary table |
| 14 | Quantified strategic recommendations |
| 15 | Executive summary |

## Skills Demonstrated

- **Statistical inference**: linear regression trend testing, chi-square test of independence with effect size, significance thresholds — not chart-reading
- **Unsupervised learning**: K-Means clustering with silhouette-based model selection
- **Supervised learning**: Random Forest classification, evaluated against an explicit baseline, validated with 5-fold stratified cross-validation, benchmarked against Logistic Regression
- **Model explainability**: SHAP (SHapley Additive exPlanations) for per-prediction, per-feature attribution — beyond aggregate feature importance
- **Time-series validation**: forecast honesty via genuine held-out years, MAPE and prediction intervals, not training-fit error
- **Data cleaning**: duplicate removal, date repair, text-encoding repair, mixed-unit parsing, multi-label genre/country handling
- **Business translation**: every statistical result mapped to a specific, quantified recommendation
- **Software engineering**: a tested package separated from its UI, input validation, model persistence with a freshness check, lint and format enforcement, a CI pipeline, and a Render-ready deployment config
- **Application development**: an interactive dashboard (Streamlit + Plotly) exposing live filtering and real-time model inference — not just a static notebook

## Data

`Netflix_Dataset.csv` — 7,789 rows (7,787 unique titles) with fields: `Show_Id, Category, Title, Director, Cast, Country, Release_Date, Rating, Duration, Type (genres), Description`. Titles were added to Netflix between 2008 and January 2021.

## What is built, and where it stops

Every claim, the evidence behind it, and its limit. **Built** = implemented and measured; **not built** = do not assume it.

| # | Claim | Status | Evidence | Limit |
|---|---|---|---|---|
| 1 | The data is cleaned of real defects before any analysis | built | [`data.py`](netflix_analytics/data.py), `TestCleanCatalog`, the Data Explorer's quality report | Missing countries are labelled "Unknown" and left out of concentration shares, not guessed |
| 2 | The TV-share shift is not statistically real (H1) | built | [`analysis.tv_share_trend`](netflix_analytics/analysis.py), p = 0.517 | Six yearly points, so a trend test has little power; read it as "no evidence of a shift", not "proof of none" |
| 3 | 7 of the top 8 genres have a significant upward trend (H2) | built | [`analysis.genre_trends`](netflix_analytics/analysis.py), `TestGenreTrends` | The 8 tests are not corrected for running them together: with a Bonferroni cut-off (p < 0.006), 4 of 8 stay significant (Dramas, Comedies, International TV Shows, TV Dramas). Straight-line trends only |
| 4 | Sourcing is moderately concentrated (H3) | built | [`analysis.country_concentration`](netflix_analytics/analysis.py), HHI = 1,870 | Uses the first listed country only, so co-productions are credited to one country |
| 5 | Metadata predicts audience segment above baseline (H4) | built | 60% vs 46% baseline; 58.2% vs 55.2% for Logistic Regression under 5-fold CV ([`modeling.py`](netflix_analytics/modeling.py)) | The target comes from the rating code, which is a proxy for the real audience. The "Family/Teens" segment is the weakest (precision 37%), so it is a triage aid, not an autonomous tagger |
| 6 | Each prediction can be explained | built | SHAP TreeExplainer, `test_shap_contributions_are_additive` | Shows what the model relied on, not what causes an audience to watch |
| 7 | Clusters are justified, not assumed | built | Silhouette over k = 2 to 6 picks k = 3, `TestClustering` | A silhouette of 0.43 is moderate: the groups are a useful rough split, not sharp segments |
| 8 | The forecast is validated on unseen years | built | 2 held-out years, 22% MAPE, 95% prediction interval, `TestForecast` | A straight line over a few years; 2020 came in about 28% below it, so treat the forecast as a range |
| 9 | Re-running everything from scratch works | built | [`verify.yml`](.github/workflows/verify.yml) installs, lints, tests and re-executes the notebook on every push | Runs on the pinned versions only |
| 10 | Ready to deploy on Render | built | [`render.yaml`](render.yaml); tested under a 512 MB memory cap | **Not deployed yet**, so there is no live link; it will be added after the first deploy |

**Not built:** viewership or engagement data (this is catalog metadata only: it describes what Netflix has, not what subscribers watch), user accounts, and a live hosted instance.

The natural next step is joining this with engagement data (hours watched, completion rate) to move from describing the catalog to measuring content return on investment.

## Built with

| What | Used for |
|---|---|
| Netflix catalog dataset (`data/Netflix_Dataset.csv`, 7,789 rows) | The only data source |
| pandas, NumPy, SciPy | Cleaning, trend regressions, chi-square, prediction interval |
| scikit-learn | Random Forest, Logistic Regression, K-Means, silhouette, cross-validation |
| SHAP | Per-prediction explanations |
| Streamlit, Plotly | The 10-page dashboard and its charts |
| Matplotlib | Static figures in the notebook |
| pytest, Streamlit `AppTest`, ruff | Tests, full-app checks, lint and format |
| GitHub Actions | CI: lint, tests, training CLI, notebook re-execution |
| Render | Hosting (blueprint included) |

## Author

**Nayana S**
Data Analysis Intern — Vodafone Idea Foundation (VOIS) × Edunet Foundation, Sep–Oct 2025

[GitHub](https://github.com/nayana3333) · [Notebook](notebooks/Netflix_Analysis.ipynb)
