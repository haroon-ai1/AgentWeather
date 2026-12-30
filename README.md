# 🌤️ AgentWeather — 24-hour weather & air-quality forecasting with an agentic layer

[![Tests](https://github.com/haroon-ai1/AgentWeather/actions/workflows/ci.yml/badge.svg)](https://github.com/haroon-ai1/AgentWeather/actions/workflows/ci.yml)
[![Hourly](https://github.com/haroon-ai1/AgentWeather/actions/workflows/hourly.yml/badge.svg)](https://github.com/haroon-ai1/AgentWeather/actions/workflows/hourly.yml)
[![Training](https://github.com/haroon-ai1/AgentWeather/actions/workflows/train.yml/badge.svg)](https://github.com/haroon-ai1/AgentWeather/actions/workflows/train.yml)

**Live dashboard:** https://agentweather-islamabad1.streamlit.app · **Report:** [`docs/REPORT.md`](docs/REPORT.md) · **City:** Islamabad (configurable)

AgentWeather forecasts six weather and air-quality metrics for the next 24 hours, every hour, on a fully
managed serverless stack:

| Metric | Unit | How it is predicted |
|---|---|---|
| Air Quality Index | US EPA AQI | regression on the AQI computed from fused pollutant concentrations |
| Temperature | °C | regression |
| Precipitation | mm/h **and** rain probability (%) | regression for the amount + a separate classifier for the probability |
| Humidity | % | regression |
| UV Index | index | regression |
| Wind | speed (m/s) **and** direction | speed regression + east/north components (u, v), direction = atan2(u, v) |

An end-to-end ML pipeline (automated ingestion, feature engineering, backfill, training, model registry) feeds
a **LangGraph** agent layer with four agents — **Forecast**, **Alert**, **Weather Report** and **Drift** — that
produce forecasts, write public alerts and a news-style report, and watch for data and model drift. Every agent
decision, every LLM call and every drift check is logged in the **Feature Store** and shown on a
**Streamlit** dashboard. **GitHub Actions** runs everything on a schedule.

> **Storage:** the Feature Store and Model Registry of the live system run on a private **Hugging Face** repository,
> because the Hopsworks account could not be initialised. The mentors allowed alternatives; the issue and the reasons
> for this choice are in [section 9 of the report](docs/REPORT.md#9-storage-why-hugging-face-instead-of-hopsworks).
> The Hopsworks backend is still in the code and can be selected with one setting (`STORE_BACKEND`).

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        OM[Open-Meteo<br/>weather + CAMS air + UV]
        OW[OpenWeather<br/>current + air pollution]
        AQ[AQICN<br/>station AQI]
    end
    subgraph GHA[GitHub Actions]
        H[hourly.yml<br/>every hour]
        T[train.yml<br/>daily + on drift]
        S[setup.yml<br/>one-time backfill]
    end
    subgraph HW[Hugging Face private repo<br/>or Hopsworks]
        FS[(Feature Store<br/>features, raw obs,<br/>ledger, logs)]
        MR[(Model Registry<br/>champion per target)]
    end
    subgraph LG[LangGraph agents]
        FA[Forecast Agent] --> AA[Alert Agent] --> RA[Weather Report Agent] --> DA[Drift Agent]
    end
    Sources --> H -->|fuse · impute · features · targets| FS
    FS --> T -->|Prophet · Ridge · RF · LSTM vs naive| MR
    H --> LG
    MR --> FA
    LG -->|ledger · alerts · reports · logs| FS
    DA -.->|retrain request| T
    LLM[Groq LLMs<br/>+ fallbacks] <--> AA & RA
    FS --> D[Streamlit dashboard]
```

### The agent graph

```mermaid
flowchart LR
    START --> L[load_ledger<br/>previous run state] --> F[forecast_agent] --> A[alert_agent] --> G{report due?<br/>daily or new alert}
    G -- yes --> R[weather_report_agent] --> D[drift_agent]
    G -- no --> D
    D --> SV[save_ledger<br/>state + decisions + LLM calls] --> END
```

The four agents share state that is saved in the **Forecast Ledger** between runs (active alerts, last report,
last drift check, last retrain request), so the hourly graph remembers what it already did.

---

## How each requirement is implemented

| Requirement | Where |
|---|---|
| Fetch weather + pollutant data (OpenWeather, AQICN) | `src/agentweather/sources/` (+ Open-Meteo for history, UV and outage fallback) |
| Fuse and time-align sources into one record per hour | `fusion.py` — source priority per variable, all timestamps floored to the UTC hour; secondary sources kept as separate columns |
| Impute gaps with a documented strategy | `fusion.py` — secondary source → ≤3 h interpolation → same hour 24/48 h earlier → hour-of-day profile; method recorded per value in `<var>_imp` |
| Time features and derived features | `features.py` — hour/day/month (+ sine/cosine), rate of change (1 h, 3 h), rolling means/std (3, 6, 24 h), 24 h lags, rain sums |
| Store features and raw observations in a Feature Store | tables `aw_weather_features`, `aw_raw_observations`; `store/huggingface_store.py` (live) or `store/hopsworks_store.py` |
| Run the pipeline every hour | `.github/workflows/hourly.yml` (`python -m agentweather hourly`) |
| Backfill with the same pipeline, targets shifted 24 h, newest 24 h used only for forecasting | `pipelines/feature_pipeline.py::run_backfill` → same `build_feature_frame` → `add_targets` |
| ≥3 model families from different families | Prophet (statistical), Ridge + Random Forest (classical ML), LSTM in PyTorch (deep learning) — `models/` |
| Time-based train/validation split | last `VAL_DAYS` (21) of labelled hours, 24 h embargo — `training_pipeline.py::make_split` |
| Naive baseline (value 24 h ago) | `models/base.py::NaivePredictor`; every model reports skill vs naive |
| RMSE, MAE, R² for every metric | `models/evaluate.py`, stored in `aw_model_evaluations` (+ Brier / ROC-AUC for rain, angular error for wind direction) |
| Model Registry, replace only when better on validation | `models/registry.py`; the current champion is **re-scored on the same validation window** before any replacement |
| Train daily and when the Drift Agent requests it | `train.yml` (daily cron + `workflow_call` from the hourly job) |
| Four agents as nodes in one LangGraph graph with shared state | `agents/graph.py` |
| Forecast Agent: latest features + best model → 24 h forecast saved to the Feature Store | `agents/forecast_agent.py` → `aw_forecast_ledger` |
| Alert Agent: fixed rules for all six metrics, three audiences | `agents/rules.py` (EPA AQI, NOAA heat index, WHO UV, AMS rain rate, Beaufort wind) + `alert_agent.py` |
| Weather Report Agent: news-style report daily and after a new alert | `agents/report_agent.py` |
| LLM with proper fallbacks | `agents/llm.py`: Groq model chain → optional 2nd provider → deterministic template; retries, timeouts, output validation |
| Drift Agent: data drift + model drift, alert team, trigger training | `agents/drift_agent.py` (calibrated PSI vs training features; recent RMSE ÷ validation RMSE) |
| Forecast Ledger, agent call log (prompt, response, latency, status), failure log, drift log — all in the Feature Store | `aw_forecast_ledger`, `aw_ledger_runs`, `aw_agent_calls`, `aw_failed_calls`, `aw_drift_log`, `aw_agent_decisions` |
| Dashboard: 24 h forecasts, report, agent activity + alerts, EDA, SHAP, drift, failed calls | `dashboard/app.py` + `dashboard/ui/` (interface), `src/agentweather/dashboard_data.py` (reads the Feature Store) |
| EDA on each metric | `python -m agentweather eda` → `docs/eda/EDA.md` + dashboard *Data* section and technical details page |
| SHAP explanations | `models/explain.py` (Tree SHAP for Random Forest, linear SHAP for Ridge) → `aw_shap_importance` |
| Report | [`docs/REPORT.md`](docs/REPORT.md) + auto-generated numbers in `docs/RESULTS.md` (`report.yml`) |

---

## Data, fusion and imputation

| Source | Used for | History? |
|---|---|---|
| **Open-Meteo forecast / historical-forecast API** | temperature, humidity, dew point, precipitation, pressure, cloud cover, wind, gusts | yes (same models live and in the archive → no train/serve skew) |
| **Open-Meteo air-quality API (CAMS)** | PM2.5, PM10, O₃, NO₂, SO₂, CO (primary), UV index, its own US AQI as a feature | yes (from Aug 2022) |
| **OpenWeather Air Pollution API** | fallback pollutants during outages | as far back as the plan allows |
| **OpenWeather current weather** | fallback for weather variables during outages | live only |
| **AQICN station feed** | station AQI (kept as a separate column, last-resort AQI fallback), fallback weather | live only |

* **Fusion = source priority per variable.** The primary source of every variable exists both historically and
  live; lower-priority sources fill gaps. Values outside physical ranges are discarded first.
* **AQI** is computed from the fused concentrations with **US EPA breakpoints (2024 PM2.5 revision) and EPA
  averaging windows** (24 h PM, 8 h O₃/CO, 1 h NO₂/SO₂).
* **Imputation codes:** 0 primary source · 1 secondary source · 2 interpolated (≤ 3 h gap) · 3 same hour 24/48 h
  earlier · 4 hour-of-day profile. Training excludes targets imputed with methods 3–4.
* **Self-healing ingestion:** each hourly run re-fetches the last 72 h and rewrites the last 7 days of feature
  rows, so a skipped GitHub Actions run is repaired by the next one and targets are filled in as soon as the
  future hour is observed.

## Models

For every target the training pipeline fits **naive** (value 24 h ago), **Prophet** (with daily/weekly/yearly
seasonality and lagged regressors), **Ridge** (L2-logistic for rain; regularisation chosen with time-series CV),
**Random Forest** and a **multi-output LSTM** (24-hour input window, all nine targets at once, masked loss, early
stopping on the end of the training period). Smooth targets are learned as the **24-hour change** so models start
from persistence and only learn the correction. Inputs are
capped at the range seen in training and the predicted change at the largest change seen, so a record smog day cannot
push the weather forecast to absurd values. The best model per target becomes the champion only if it beats
the current champion **on the same validation window** by at least 0.5 % RMSE (`PROMOTION_MIN_IMPROVEMENT`).

## Agents and fallbacks

* **Forecast Agent** — loads each champion (falls back to the naive model per target if none/failed), forecasts
  t+1…t+24 from the newest 24 feature rows, writes 24 × 8 rows to the Forecast Ledger.
* **Alert Agent** — 21 fixed rules (advisory / warning / danger) × three audiences; only the most severe level per
  hazard and audience is kept; alerts are *new* only when not active in the previous run. An LLM rewrites new
  alerts in plain language, validated as JSON; the rule template is the fallback, so an LLM can never hide or
  invent a hazard.
* **Weather Report Agent** — once a day (first run after 07:00 local) and after any new alert. Every report is published in English and
  Urdu (LLM translation with checked numbers, fixed Urdu template as fallback). The LLM writes
  from a fact sheet; the validator rejects reports with figures not in the fact sheet. Template fallback.
* **Drift Agent** — every 6 h. **Data drift:** PSI of the last 7 days vs the training data of the same season,
  with the threshold calibrated on historical weeks (hourly weather is autocorrelated, so a fixed 0.25 would
  alarm constantly), plus an out-of-range check. **Model drift:** recent RMSE (ledger vs observed) ÷ champion
  validation RMSE > 1.5. On drift: logs, GitHub job summary, optional Slack/Discord webhook, and an extra training
  run (12 h cooldown).
* **LLM chain:** `openai/gpt-oss-120b` → `openai/gpt-oss-20b` → `qwen/qwen3.8-27b` on Groq (configurable with
  `GROQ_MODELS`), then an optional second OpenAI-compatible provider, then the template. Each attempt is retried on
  429/5xx/timeouts and logged.

## Ask AgentWeather (dashboard assistant)

The robot button opens a chat in English or Urdu. Ready-made questions are answered by fixed rules. Typed questions go to the same LLM chain with the last 12 measured and
next 24 forecast hours as the only source; answers with a figure that is not in that table are rejected and the rules
answer instead. Every call is logged in `aw_agent_calls` / `aw_failed_calls`. Limits: 10 typed questions per visit, 40 per
hour for all visitors. It is an extra on top of the four LangGraph agents, not one of them. Code: `assistant.py`.

## Feature Store tables

| Feature group | Content |
|---|---|
| `aw_raw_observations` | raw hourly observations per source |
| `aw_weather_features` | fused + imputed features and 24 h-ahead targets (one row per hour) |
| `aw_forecast_ledger` | **Forecast Ledger**: every forecast (run, created time, target time, metric, value, model) |
| `aw_ledger_runs` | one row per graph run + the shared state carried to the next run |
| `aw_alerts` · `aw_weather_reports` | alerts and reports written by the agents |
| `aw_agent_calls` · `aw_failed_calls` | **agent call log** (prompt, response, latency, status, tokens) and **failure log** |
| `aw_drift_log` | **drift log** (time, metric, drift type, score, threshold, action) |
| `aw_agent_decisions` | every decision of every agent, with its reason |
| `aw_model_evaluations` · `aw_shap_importance` | validation metrics of every model, SHAP explanations |
| `aw_pipeline_runs` | ingestion/backfill/training runs with source health |

---

## Setup (≈ 20 minutes)

### 1. Free accounts and keys
| Service | What to copy |
|---|---|
| [Hopsworks](https://run.hopsworks.ai) (free serverless), or Hugging Face as described below | create a project → *Account settings → API keys* → new key; note the **project name** |
| [OpenWeather](https://home.openweathermap.org/api_keys) | API key (new keys can take up to ~2 h to activate) |
| [AQICN](https://aqicn.org/data-platform/token/) | token |
| [Groq](https://console.groq.com/keys) | API key |

### 2. GitHub
1. Push this folder to a **public** repository.
2. *Settings → Secrets and variables → Actions → Secrets*: add `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`,
   `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `GROQ_API_KEY` (optional: `DRIFT_WEBHOOK_URL`).
3. Optional *Variables* for another city: `CITY_NAME`, `CITY_LAT`, `CITY_LON`, `CITY_TIMEZONE`.
4. *Actions* tab → enable workflows → run **"One-time setup — backfill, train, first forecast"**. It checks every
   key, backfills 730 days, trains the models, produces the first forecast, alerts and report, and commits the EDA
   report to `docs/eda/`.
5. From then on **Hourly** and **Training** run on their own; **Report** refreshes `docs/eda/` and
   `docs/RESULTS.md` every Sunday (or run it by hand before submitting).

### Hugging Face instead of Hopsworks (used by the live system)

Hopsworks is the default in the code because the project brief names it. The live system uses Hugging Face: the same
tables and model versions live in one private dataset repository (free, no card):

1. [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) → new token with **write** access.
2. GitHub *Secrets*: add `HF_TOKEN`. GitHub *Variables*: add `STORE_BACKEND` = `huggingface` and
   `HF_REPO` = `your-username/agentweather-store` (created automatically).
3. Streamlit secrets: `STORE_BACKEND`, `HF_TOKEN` and `HF_REPO` instead of the two Hopsworks ones.

When Hopsworks works again, put all keys in `.env`, run `python -m agentweather copy-store` once, set
`STORE_BACKEND` back to `hopsworks` and run the *Training* workflow. The collected history is kept.

### 3. Dashboard (Streamlit Community Cloud)
1. [share.streamlit.io](https://share.streamlit.io) → *Create app* → this repo, branch `main`, main file
   `dashboard/app.py`, Python 3.11 (*Advanced settings*).
2. *Secrets*:
   ```toml
   HOPSWORKS_API_KEY = "..."
   HOPSWORKS_PROJECT = "..."
   ```
   Optional: add `GROQ_API_KEY = "..."` as well, so visitors can type their own questions in **Ask AgentWeather**.
   Without it the four ready-made questions still work.
3. Deploy and put the URL at the top of this README and in the report.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt && pip install -e . --no-deps
cp .env.example .env                                   # fill in the keys

python -m agentweather check          # keys, sources, store, LLM
python -m agentweather backfill       # 730 days of history
python -m agentweather train
python -m agentweather hourly --force-report
python -m agentweather eda            # docs/eda/EDA.md + figures
python -m agentweather results        # docs/RESULTS.md (numbers for the report)
streamlit run dashboard/app.py
```

**No keys yet?** `python -m agentweather demo` runs the whole system offline (simulated APIs and LLM, local
store) — including a source outage, a smog episode that triggers alerts, drift and retraining, and LLM failures —
then `STORE_BACKEND=local LOCAL_DATA_DIR=data/demo streamlit run dashboard/app.py` shows every panel filled.

Tests (offline, ~20 s): `python -m pytest -q`

## Project structure

```
src/agentweather/
  config.py, metrics.py, schemas.py      settings, metric/target definitions, feature-group schemas
  sources/                               Open-Meteo, OpenWeather, AQICN clients (retries, key redaction)
  fusion.py, aqi.py, features.py         fusion + imputation, EPA AQI, features + targets
  store/                                 Hopsworks, Hugging Face (backup) and local backends (feature store + model registry)
  models/                                naive, Prophet, Ridge/RF, LSTM, evaluation, SHAP, registry
  agents/                                LangGraph graph, 4 agents, rules, LLM client
  pipelines/                             feature/backfill, training, EDA, results, check, demo
  devtools/                              API + LLM simulators (tests and demo only)
dashboard/app.py                         Streamlit dashboard (reads the data, shows the interface)
dashboard/ui/                            the interface: HTML, CSS, JavaScript, cloud images
dashboard/pages/                         technical details page (all tables, full EDA)
.github/workflows/                       hourly, training, one-time setup, weekly report, tests
docs/                                    report, EDA, results
tests/                                   unit + end-to-end tests
```

## Troubleshooting

* **`HOPSWORKS_API_KEY is not set`** — add the secret (Actions) or `.env` (local); or use `STORE_BACKEND=local`.
* **Hopsworks login fails although the key is right** — compare the address in your browser when the project is open. If the
  part after `https://` is not `eu-west.cloud.hopsworks.ai`, add it as the GitHub variable `HOPSWORKS_HOST` (and as a
  Streamlit secret).
* **OpenWeather 401** — a new key needs time to activate; the pipeline keeps running on Open-Meteo meanwhile
  (runs are marked *degraded*).
* **Groq model retired / 404** — set `GROQ_MODELS` to current models from the Groq console; agents fall back to
  templates meanwhile.
* **Scheduled workflows stopped** — GitHub disables cron workflows after 60 days without repository activity;
  re-enable them in the Actions tab.
* **Hopsworks client/server version warning** — pin `hopsworks[python]` in `requirements.txt` to the version shown
  in your Hopsworks UI.
