# 🔬 Agentic Data Scientist

[![CI](https://github.com/aymen0770/agentic-data-scientist-v2/actions/workflows/ci.yml/badge.svg)](https://github.com/aymen0770/agentic-data-scientist-v2/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1f6feb)
![LLM](https://img.shields.io/badge/LLM-Qwen2.5--Coder-orange)
![Sandbox](https://img.shields.io/badge/execution-Docker%20sandbox-2496ed)

An **autonomous data-science agent**. Give it a **raw, messy CSV** and a **natural-language objective**
(e.g. *"Predict customer churn"*). It plans the analysis, **writes its own Python code**, **executes it in an
isolated Docker sandbox**, **repairs its own errors**, trains and compares several scikit-learn / XGBoost models,
and delivers a **comprehensive PDF report**.

> University project — Université Dr. Tahar Moulay – Saïda.
> Author: **Aymen** ([@aymen0770](https://github.com/aymen0770)).

---

## Table of contents

1. [What it does](#what-it-does)
2. [How it works](#how-it-works)
3. [Sample output](#sample-output)
4. [Tech stack](#tech-stack)
5. [Getting started](#getting-started)
6. [Using the agent](#using-the-agent)
7. [Configuration](#configuration)
8. [Project structure](#project-structure)
9. [Testing and CI](#testing-and-ci)
10. [Design decisions](#design-decisions)
11. [Security model](#security-model)
12. [Troubleshooting](#troubleshooting)
13. [Limitations and future work](#limitations-and-future-work)
14. [References](#references)

---

## What it does

| Step | What the agent does autonomously |
|---|---|
| 1. Understand | Detects encoding and delimiter, profiles every column (type, missing values, unique values, examples) |
| 2. Plan | Asks the LLM for the **target column**, the **task type** (classification / regression) and an analysis plan |
| 3. EDA + cleaning | Writes and runs a script that explores the data and fixes placeholders (`?`, `N/A`…), wrong types (`"$65.5"`), inconsistent categories, duplicates, missing values and outliers |
| 4. Modeling | Writes and runs a script that trains **Logistic/Ridge, Random Forest, Gradient Boosting and XGBoost** with 5-fold cross-validation and evaluates them on a held-out test set |
| 5. Self-correction | Any crash (or missing output) is sent back to the LLM together with the traceback to produce a fixed script — up to *N* attempts per stage |
| 6. Report | Builds a PDF: executive summary, cleaning log, model comparison, feature importance, figures and the generated code |

## How it works

The agent is a **LangGraph state machine**. Each node is one responsibility; the conditional edge after
`execute_code` implements the self-correction loop.

```mermaid
flowchart LR
    A[profile_data] --> B[make_plan]
    B --> C[write_code]
    C --> D["execute_code<br/>(Docker sandbox)"]
    D -- "success · stage = clean" --> E[advance_stage]
    E --> C
    D -- "failure · retries left" --> F[debug_code]
    F --> D
    D -- "success · stage = model" --> G[make_report]
    D -- "retries exhausted" --> G
    G --> H((report.pdf))
```

* **Two coding stages** (`clean`, then `model`) keep each LLM task small enough for 7B–32B open models.
* **Output contract.** After every run the agent checks that the promised files exist and are valid
  (`clean.csv` contains the target, `metrics.json` lists models and a best model, …). A script that exits with
  code 0 but produces nothing is still treated as a failure and goes to the debugger — a green exit code is not trusted.
* **Stale-output protection.** Expected deliverables are deleted before each run, so an earlier attempt can never fake a success.
* **Graceful failure.** If the retry budget is exhausted the agent still produces a PDF documenting what happened.
* **Shared state.** A typed `AgentState` carries the objective, target, plan, current code, stdout/stderr, retry counter and logs between nodes.

## Sample output

The pictures below come from the **offline demo** (`python demo_offline.py`): the real pipeline runs end to end, but
the Python code is supplied by a *scripted stand-in* instead of Qwen2.5-Coder. They illustrate the **report format**,
not the quality of LLM-written code. The full file is in
[`examples/sample_report_offline_demo.pdf`](examples/sample_report_offline_demo.pdf).

| Summary page | Model comparison |
|---|---|
| ![summary](docs/report_page_summary.png) | ![models](docs/report_page_models.png) |

## Tech stack

| Component | Role |
|---|---|
| **LangGraph** | State machine: plan → code → execute → debug loop → report |
| **Qwen2.5-Coder** (open-source) | Plans and writes all Python code. Served locally (Ollama) or through any OpenAI-compatible endpoint (Hugging Face Inference Providers, vLLM, OpenRouter…) |
| **Docker** | Isolated execution of LLM-generated code |
| **pandas · scikit-learn · XGBoost** | Used by the generated code |
| **ReportLab** | PDF report |
| **Streamlit** | Web UI (optional; a CLI is also provided) |

## Getting started

Choose the mode that fits your machine. **You do not need Docker or a local model to try the project**
(Mode 0), and you can run the real agent without downloading any model (Mode 1).

| Mode | LLM | Code execution | Needs | Use it for |
|---|---|---|---|---|
| **0 · Offline demo** | scripted stand-in | local subprocess | Python only | See the whole pipeline and the PDF in ~1 minute |
| **1 · Hosted LLM + Docker** *(recommended)* | Qwen2.5-Coder via API | Docker sandbox | Python, Docker, API token | The real agent without a GPU |
| **2 · Fully local** | Qwen2.5-Coder via Ollama | Docker sandbox | Python, Docker, Ollama (~5 GB model) | Offline / private data |
| **3 · No Docker** | any of the above | local subprocess (**not isolated**) | Python | Quick experiments on trusted setups |

### Prerequisites

* Python **3.10+**
* Git
* *(Modes 1–2)* [Docker](https://www.docker.com/products/docker-desktop/)
* *(Mode 1)* an API token for an OpenAI-compatible provider — e.g. [Hugging Face](https://huggingface.co/settings/tokens)
* *(Mode 2)* [Ollama](https://ollama.com)

### Common setup

```bash
git clone https://github.com/aymen0770/agentic-data-scientist-v2.git
cd Agentic-Data-Scientist

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Mode 0 — Offline demo (no LLM, no Docker)

```bash
pip install -r requirements-local.txt
python demo_offline.py
```

Generates a messy churn dataset, runs the full LangGraph pipeline — including a deliberately broken first script
that the debugger repairs — and writes `runs/<timestamp>/output/report.pdf`.

### Mode 1 — Hosted open-source LLM + Docker sandbox (recommended)

```bash
# Linux / macOS
export LLM_BACKEND=openai_compat
export LLM_BASE_URL=https://router.huggingface.co/v1
export LLM_MODEL=Qwen/Qwen2.5-Coder-32B-Instruct
export LLM_API_KEY=hf_xxxxxxxxxxxx        # your token — never commit it
```
```powershell
# Windows PowerShell
$env:LLM_BACKEND="openai_compat"
$env:LLM_BASE_URL="https://router.huggingface.co/v1"
$env:LLM_MODEL="Qwen/Qwen2.5-Coder-32B-Instruct"
$env:LLM_API_KEY="hf_xxxxxxxxxxxx"
```
```bash
python check_setup.py --build       # builds the sandbox image and verifies everything
```

Any other OpenAI-compatible server works the same way (check the provider's documentation for the base URL and
model name). Note that the dataset profile (column names and a few sample rows) and the generated code are sent to the
provider — do not use confidential data with a hosted model.

### Mode 2 — Fully local (Ollama + Docker)

```bash
ollama pull qwen2.5-coder:7b          # ~4.7 GB; fits an 8 GB GPU
python check_setup.py --build
```

No environment variables are needed: the defaults target Ollama on `localhost:11434`.
Use `qwen2.5-coder:14b` or larger only if you have the memory for it.

### Mode 3 — No Docker (development only)

```bash
pip install -r requirements-local.txt
export SANDBOX_MODE=local             # Windows: $env:SANDBOX_MODE="local"
```

Generated code then runs directly on your machine **without isolation**. Use it only when you trust the model and the data.

### Verify the installation

```bash
python check_setup.py
```

It checks Python, the LLM server and model, Docker, the sandbox image, **that the sandbox has no network access**,
and a real *LLM → generated code → sandbox* round-trip. Fix every ❌ before running the agent.

## Using the agent

**Web UI**

```bash
python make_messy_data.py             # optional demo dataset -> data/messy_churn.csv
streamlit run app.py
```

Upload a CSV, type the objective, press **Run agent**. The UI streams the agent's log live and shows the model
table, figures, generated code and a PDF download button.

**Command line**

```bash
python cli.py --data data/messy_churn.csv --objective "Predict customer churn"
```

**Tips**

* If the target column is ambiguous, name it: *"Predict the `Churn` column"*.
* Larger models (32B) fail less often than 7B ones; raise `MAX_RETRIES` if the agent gives up.
* Supervised tabular tasks only (classification and regression), one CSV per run.

Every run creates `runs/<timestamp>/` with the dataset copy, the generated scripts
(`script_clean.py`, `script_model.py`) and `output/` (`clean.csv`, `eda.json`, `metrics.json`,
`best_model.joblib`, `figures/`, **`report.pdf`**).

## Configuration

Environment variables (or the Streamlit sidebar / CLI flags). A template is provided in `.env.example`.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BACKEND` | `ollama` | `ollama` or `openai_compat` |
| `LLM_MODEL` | `qwen2.5-coder:7b` | Model name |
| `LLM_BASE_URL` | `http://localhost:11434` | LLM server URL |
| `LLM_API_KEY` | `not-needed` | API token for hosted endpoints |
| `LLM_TEMPERATURE` | `0.1` | Keep low for reliable code |
| `LLM_NUM_CTX` | `16384` | Context window (Ollama) |
| `MAX_RETRIES` | `4` | Debug attempts per stage |
| `SANDBOX_MODE` | `docker` | `docker` (isolated) or `local` (not isolated) |
| `SANDBOX_IMAGE` | `ads-sandbox:latest` | Docker image used for execution |
| `SANDBOX_TIMEOUT` | `600` | Seconds before a script is killed |
| `SANDBOX_MEMORY` / `SANDBOX_CPUS` | `2g` / `2` | Container resource limits |
| `RUNS_DIR` | `runs` | Where run folders are created |

## Project structure

```text
Agentic-Data-Scientist/
├── app.py                 # Streamlit UI
├── cli.py                 # command-line entry point
├── graph.py               # LangGraph state machine: nodes, routing, run_agent()
├── prompts.py             # planner / coder / debugger / report prompts
├── llm.py                 # LLM client (Ollama or OpenAI-compatible) + code/JSON extraction
├── sandbox.py             # Docker executor (and development-only local executor)
├── report.py              # PDF generation (ReportLab)
├── config.py              # settings
├── check_setup.py         # environment self-check
├── demo_offline.py        # full pipeline without LLM / Docker
├── make_messy_data.py     # messy demo dataset generator
├── Dockerfile.sandbox     # image used to run generated code
├── tests/                 # pipeline tests with a scripted LLM
├── examples/              # sample report from the offline demo
├── docs/                  # README images
├── .github/workflows/     # CI
├── requirements.txt       # agent / UI dependencies
├── requirements-local.txt # data-science libs for running without Docker
└── requirements-test.txt  # test dependencies
```

## Testing and CI

```bash
pip install -r requirements.txt -r requirements-test.txt
pytest -q
```

The tests run the **real LangGraph pipeline** with a scripted stand-in for the LLM (`tests/fake_llm.py`). They verify:

* the graph wiring and stage transitions,
* output-contract validation,
* the **self-correction loop** (a deliberately broken script is repaired by the debugger),
* the graceful-failure path (retries exhausted → a PDF is still produced),
* PDF generation and the code/JSON extraction helpers.

GitHub Actions runs them on every push.

> **What is and is not covered.** CI proves that the pipeline logic, validation and reporting work.
> It does not exercise a real LLM or Docker. Quality of the generated code depends on the model;
> use `python check_setup.py` and a real run on your own data to evaluate that part.

## Design decisions

| Decision | Reason |
|---|---|
| LLM writes *code*, a sandbox runs it | Auditable analysis (every step is a script in the report) and the heavy lifting stays in proven libraries |
| Two stages instead of one big script | Smaller tasks are far more reliable for open models in the 7B–32B range |
| Validation of output files, not just exit codes | Prevents "silent success" where a script exits cleanly but produces nothing useful |
| Debugger receives the original requirements + failing code + error | Stops it from "fixing" a crash by dropping required outputs |
| Typed shared state + conditional routing (LangGraph) | Explicit, inspectable control flow instead of an ad-hoc loop |
| Hosted or local LLM behind one interface | Same agent on a laptop with a GPU, an offline server, or a hosted endpoint |
| `pandas<3` pinned in the sandbox | Pandas 3 changes the default string dtype, which breaks many idioms that LLMs commonly generate (`dtype == 'object'`, `select_dtypes('object')`) |

## Security model

Executing model-written code is the main risk of any code-generating agent, so by default it never runs on the host.
The Docker sandbox is started with:

* `--network none` — no network, so data cannot be exfiltrated and nothing can be downloaded,
* `--read-only` root filesystem with a small `tmpfs` for `/tmp`,
* `--cap-drop ALL` and `--security-opt no-new-privileges`,
* memory, CPU and process-count limits plus a hard timeout (the container is killed on timeout),
* a non-root user on Linux/macOS, and only the run folder mounted at `/work`.

`check_setup.py` verifies the no-network guarantee from inside the container. `SANDBOX_MODE=local` removes all of
these protections and is intended for development only. When using a hosted LLM, remember that the dataset profile
leaves your machine.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` to the LLM | Start the server (`ollama serve`) or check `LLM_BASE_URL` |
| `401 Unauthorized` | Wrong token, token without inference permission, or variables not set in this terminal |
| `model not found` | Pull the model (`ollama pull …`) or check the exact name at your provider |
| `docker not found` / daemon errors | Install Docker and make sure it is running; reopen the terminal |
| Agent keeps failing in the same stage | Use a larger model, increase `MAX_RETRIES`, make the objective more specific |
| Wrong target column picked | Name the column explicitly in the objective |
| `Timeout` on large files | Increase `SANDBOX_TIMEOUT` or sample the data |

## Limitations and future work

* Supervised tabular problems only; one CSV file per run; no time-series or text-specific pipelines.
* Result quality depends on the LLM; generated code should be reviewed before results are used in production.
* Planned: multi-file / relational inputs, hyper-parameter search stage, explainability (SHAP) stage,
  caching of LLM calls, and a benchmark across several public datasets.

## References

1. **LangGraph** — documentation by LangChain: <https://langchain-ai.github.io/langgraph/> — state machines for code generation, loop correction and complex EDA workflows.
2. **Qwen2.5-Coder** series — Hugging Face: <https://huggingface.co/Qwen> — open-source code models used for planning and code generation.
3. scikit-learn, XGBoost, pandas, ReportLab, Streamlit, Docker documentation.
