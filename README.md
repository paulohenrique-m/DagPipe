# dagpipe

**Plan, run, evaluate and improve local LLMs as measurable DAG pipelines.**

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama-000000)
![LangChain](https://img.shields.io/badge/langchain--ollama-ChatOllama-1C3C3C)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/status-work%20in%20progress-orange)

> 🚧 **Work in progress.** dagpipe is under active development. **Phase 1 (Local Foundation)** is being built right now. See the [roadmap](#roadmap) for what is done and what is coming.

---

## Why dagpipe?

Improving prompts and local models by hand is slow, hard to repeat and produces results you can't compare. You run a prompt, read the answer, tweak something, and the evidence is gone.

dagpipe closes that loop with a systematic cycle:

```
plan  →  execute  →  evaluate  →  optimize
```

A complex task is broken into a **DAG of smaller subtasks** and run on **local models through Ollama**. Each result is scored by deterministic metrics and an **LLM-as-Judge**. Every run is recorded, so improvement becomes something you can measure instead of a feeling.

Everything runs locally: no API keys, no per-token cost, no data leaving your machine.

## Highlights

- **Local-first:** runs on your own hardware with any model served by [Ollama](https://ollama.com/).
- **Experiment tracking:** every run is recorded, so you can compare models, prompts and strategies.
- **Task decomposition (planned):** a planner turns one task into a graph of subtasks with explicit dependencies.
- **Real DAG orchestration (planned):** [LangGraph](https://github.com/langchain-ai/langgraph) `StateGraph` with shared state, conditional edges and parallel branches.
- **Self-evaluation (planned):** LLM-as-Judge rubrics plus a reflection loop that re-runs low-scoring steps.
- **Evidence over intuition:** benchmarks comparing a single-call baseline, a decomposed pipeline and a pipeline with reflection.

## Target architecture

The diagram shows where dagpipe is heading. Only the parts marked as done in the [roadmap](#roadmap) exist today.

```mermaid
flowchart TD
    UI["Interface<br/>CLI / Streamlit"] --> P["Planner<br/>LLM builds a structured DAG"]
    P --> E["Executor<br/>LangGraph StateGraph<br/>parallel branches + shared state"]
    E --> J["Evaluator<br/>LLM-as-Judge + deterministic metrics"]
    J -- "score below threshold" --> E
    J --> S["Persistence & Observability<br/>runs, scores, DAGs, dashboard"]
```

## Current architecture (Phase 1)

Phase 1 is the **baseline**: one task, one call to the local model, one recorded result. Later phases are measured against it.

```mermaid
flowchart LR
    ENV[".env / environment"] --> C["config.py<br/>get_config()"]
    C --> O["ollama_client.py<br/>ChatOllama + check_connection()"]
    O --> R["runner.py<br/>run_task()"]
    R --> M[("Ollama<br/>local model")]
    R -.-> ST["storage.py<br/>JSONL log (next)"]
    ST -.-> CLI["cli.py<br/>dagpipe run (next)"]
```

| Module | Responsibility |
|---|---|
| `config.py` | Loads `OLLAMA_HOST` / `OLLAMA_MODEL` from `.env` or the environment, with defaults and validation. |
| `ollama_client.py` | Builds the `ChatOllama` client and checks the connection (server reachable, model installed, inference working). |
| `runner.py` | Runs one task with a single `invoke()` call and maps failures to clear, typed errors. |

## Roadmap

| Phase | Focus | Status |
|---|---|---|
| **1. Local Foundation** | Baseline: send a task to a local model, record the result | 🟡 In progress |
| **2. Static Decomposition** | Planner → list of subtasks → sequential execution | ⏳ Planned |
| **3. LangGraph DAG** | Real `StateGraph` with shared state, conditional edges and parallelism | ⏳ Planned |
| **4. Evaluation & Reflection** | LLM-as-Judge, reflection loop, comparative benchmarks | ⏳ Planned |
| **5. Productization** | Persistent checkpoints, human-in-the-loop, rich CLI, metrics dashboard | ⏳ Planned |

**Phase 1 progress**

- [x] Project setup (Poetry, `src/` layout, pytest)
- [x] Centralized configuration via `.env` and environment variables
- [x] Ollama client with a real connection and model check
- [x] Task runner with typed error handling
- [ ] Experiment log in JSONL
- [ ] `run` command in the CLI
- [ ] Integration tests and full documentation

## Getting started

### Prerequisites

- Python 3.11+
- [Poetry](https://python-poetry.org/)
- [Ollama](https://ollama.com/) running locally, with a model pulled:

```bash
ollama pull gpt-oss-32k:latest   # or any model you prefer
```

### Installation

```bash
git clone https://github.com/paulohenrique-m/DagPipe.git
cd DagPipe
poetry install
cp .env.example .env
```

### Configuration

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | URL of the Ollama server |
| `OLLAMA_MODEL` | `gpt-oss-32k:latest` | Model used to run tasks |

Environment variables take priority over values in `.env`.

### Usage

The CLI is still being built. For now, tasks are run from Python:

```python
from dagpipe import run_task, TaskError

try:
    print(run_task("Explain what a REST API is"))
except TaskError as e:
    print(f"Error: {e}")
```

`run_task` raises typed exceptions, so callers can react to each failure:

| Exception | Raised when |
|---|---|
| `EmptyTaskError` | The task is empty or only whitespace |
| `EmptyResponseError` | The model returned an empty response |
| `TaskCommunicationError` | Ollama is unreachable, the request timed out, the model is not installed, or the service returned an error |
| `TaskExecutionError` | Any other unexpected error |

Coming next in Phase 1:

```bash
python -m dagpipe.cli run "Explain what a REST API is"
```

## Testing

The test suite uses mocks, so it runs without a live Ollama instance.

```bash
poetry run pytest tests/test_ollama_client.py tests/test_runner.py
```

> ⚠️ **Known issue:** the tests in `tests/test_config.py` currently fail because of how they reload the config module, and their fixture deletes the `.env` file in the directory where pytest runs. Back up your `.env` before running the full suite. A fix is planned.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11+ |
| Local LLM runtime | Ollama |
| LLM integration | `langchain-ollama` (`ChatOllama`) |
| Configuration | `python-dotenv` |
| Testing | pytest |
| Orchestration (planned) | LangGraph |
| Persistence (planned) | JSONL → SQLite / PostgreSQL |
| Dashboard (planned) | Streamlit |

## Project structure

```
dagpipe/
├── src/dagpipe/
│   ├── config.py          # configuration loading and validation
│   ├── ollama_client.py   # ChatOllama client and connection check
│   └── runner.py          # single-task execution
├── tests/                 # pytest suite (mocked, no live Ollama needed)
├── .env.example
└── pyproject.toml
```

---