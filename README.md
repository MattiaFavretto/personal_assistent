# Brain

**A local-first personal AI operations system with a sandboxed code-executing agent loop, tiered multi-model routing, SQLite FTS5 indexing, Vision OCR, and human-in-the-loop write governance.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20UI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SQLite FTS5](https://img.shields.io/badge/SQLite-FTS5%20%2B%20WAL-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/fts5.html)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/Tests-161%20passed%20%281%20skipped%29-brightgreen)](#testing--verification)
[![Status](https://img.shields.io/badge/Status-v1%20Core%20Complete%20%C2%B7%20v2%20WIP-blue)](#project-status-implemented-vs-roadmap)

> **Portfolio Note:** This repository is actively evolving. The **v1 core system**—CLI, incremental indexer, handwritten PDF OCR, sandboxed two-phase agent loop, human-approved file writes, session lifecycle, FastAPI Web UI, and benchmark suite—is fully implemented and backed by 161 passing tests. Post-v1 milestones are tracked openly in [the Roadmap](docs/ROADMAP.md).

---

## Why Brain?

Most personal AI assistants rely on either **naive prompt stuffing** (dumping entire notes into expensive context windows) or **opaque vector-chunk RAG** (losing folder structure, code context, and citation provenance) while executing model actions with broad filesystem permissions.

**Brain** takes a systems-engineering approach:

1. **Code-as-Retrieval in a Dual-Backend Sandbox:** Instead of fixed tool schemas or stuffing whole files, the model writes targeted Python snippets (`python run` blocks) executed in an isolated `SubprocessSandbox` or `DockerSandbox`. Data reaches the sandbox *only* through bounded host-side RPC helpers (`brain_api`).
2. **Two-Phase Cost & Quality Optimization:** A cheap/fast `retriever` model explores indexes (`INDEX.md`), FTS5 search results, and targeted slices to assemble a compact **evidence pack**; a stronger `reasoner` model then synthesizes the cited answer without ever running code or seeing raw noise.
3. **Strict Grounding & Trust Boundaries:** All retrieved notes, PDFs, transcripts, and repository files are treated as untrusted data. Every write operation passes host-side path/symlink validation, and edits/deletions block on explicit user approval with unified diffs.

---

## Architecture

```mermaid
flowchart TB
    User["User (CLI / FastAPI Web UI)"] --> SM["SessionManager & ContextManager"]
    SM --> Loop["AgentLoop (Two-Phase: Retriever -> Reasoner)"]
    Loop --> Router["ModelRouter (Anthropic / OpenAI / Ollama / CLI)"]
    Loop --> SB["Execution Sandbox (Subprocess or Docker)"]
    SB <-->|"JSON RPC over stdin/stdout"| RPC["Host Helper Dispatcher (brain_api)"]

    RPC --> Read["Read Helpers (search, grep, read_pdf, repo_read, ...)"]
    RPC --> Write["Write Helpers (create_file, propose_edit, repo_edit, ...)"]
    Write --> Gov["Write Policy & ApprovalBroker (Diffs + Audit DB)"]

    Read --> DB[("SQLite WAL + FTS5 Index")]
    Read --> KB["Local Mirror (Drive / Obsidian / Tablet + Repos)"]
    Pipe["IndexingPipeline + DailyScheduler"] --> DB
    Pipe -->|"Vision OCR & INDEX.md"| KB
```

### Core Architectural Highlights

- **Token-Frugal Two-Phase Agent Loop (`brain/agent`):** Separates retrieval (`GATHER_PROMPT` + sandboxed Python execution) from synthesis (`REASONER_PROMPT`), enforced by per-run iteration, token, and wall-clock budgets (`_Budget`) plus automatic conversation compaction (`ContextManager`).
- **Defense-in-Depth Sandboxing (`brain/sandbox`):**
  - **`SubprocessSandbox`:** Runs `python -I -S -B` in an empty temporary working directory with a scrubbed environment, POSIX `RLIMIT_CPU` / `RLIMIT_AS` / `RLIMIT_FSIZE` limits, an in-process `sys.addaudithook` blocking network calls, subprocess execution, writes, and out-of-root reads, plus a host-enforced wall-clock timeout and RPC call cap.
  - **`DockerSandbox`:** Ephemeral container with `--network none`, `--read-only`, `--cap-drop ALL`, `--security-opt no-new-privileges`, non-root `65534:65534`, PID/memory/CPU limits, and zero host mounts other than `runner.py:ro`.
- **Human-in-the-Loop Write Governance (`brain/writes`):** Host-only write helpers validate paths against traversal (`..`), `.git` tampering, symlink escapes, and size caps (`writes.max_file_bytes`). `propose_edit` and `propose_delete` compute unified diffs and block on user approval via `ApprovalBroker`; `repo_edit` enforces configurable `dirty_tree` / `unpushed_commits` git rules and intentionally withholds auto-commit/push in v1. Every operation is logged in SQLite.
- **Multi-Source Knowledge Graph & OCR (`brain/fs`, `brain/index`, `brain/indexing`):** Merges multiple local mirrors (`drive`, `obsidian`, `tablet`) across categories (`personale`, `conoscenza`, `lavoro`, `scuola`) with hierarchical `folder_rules` inheritance. Incremental SHA-256 + mtime scanning feeds SQLite FTS5 (`unicode61 remove_diacritics 2`), PyMuPDF text extraction, a scanned/handwritten PDF heuristic, page-by-page Vision OCR (`<!-- page N -->` LaTeX-aware markdown transcripts with cost dry-run confirmation), Git repo summaries, and bottom-up `INDEX.md` generation.
- **Tiered Model Routing & Credential Hygiene (`brain/models`, `brain/credentials`, `brain/observability`):** Maps abstract roles (`indexer`, `ocr`, `retriever`, `reasoner`, `summarizer`) to profiles across `AnthropicAdapter` (with prompt caching & SSE streaming), `OpenAIAdapter`, `OpenAICompatAdapter` (e.g., local Ollama), `AntigravityCLIAdapter` (`agy` CLI), and `FakeAdapter`. API keys and GitHub tokens are resolved via environment variables or the OS `keyring` and automatically scrubbed from all logs and error messages.
- **Localhost-Hardened Web UI (`brain/web`):** FastAPI + vanilla JS interface featuring live SSE streaming chat, inline approval diff dialogs, session history search, live config editor, indexing/OCR dashboard with dry-run estimates, and token/cost telemetry—protected by `LocalhostGuardMiddleware` (loopback-only by default, rejects non-local `X-Forwarded-For` headers) and an `AuthHookMiddleware` extension point.

---

## Evaluation & Token Efficiency (`brain eval`)

Brain ships with a deterministic 20-case benchmark suite (`brain/eval/benchmark.yaml`) covering answerable and unanswerable ("not found") queries across multiple topics and sources using `FakeAdapter` profiles.

Running `brain eval` directly compares `AgentLoop` (`ask` & `search`) against naive full-file prompt stuffing:

| Mode | Source Hit Rate | Not-Found Accuracy | Avg Tokens / Query | Total Cost (20 cases) |
| --- | :---: | :---: | :---: | :---: |
| **`search`** (single-phase `retriever`) | `16/16 (100%)` | `4/4 (100%)` | `4,055.8` | `$0.02174` (`$0.001087`/q) |
| **`ask`** (two-phase `retriever` + `reasoner`) | `16/16 (100%)` | `4/4 (100%)` | `6,774.1` | `$0.157666` (`$0.007883`/q) |
| **Naive Full-File Stuffing** (`ask` baseline) | — | — | `20,753.7` | `$1.336842` |

**Measured savings (`ask` vs. naive full-file stuffing):** **67.4% fewer tokens** (`135,482` vs. `415,074` total tokens) and **88.2% lower cost**.

> *Note:* The built-in `brain eval` benchmark runs against scripted `FakeAdapter` responses to provide reproducible, zero-cost regression testing of retrieval routing, citation accuracy, and token budgets.

---

## Project Status: Implemented vs. Roadmap

### Implemented (v1 Core)

- **Configuration & Topic Resolution:** Strict Pydantic v2 config (`brain.config.yaml`), hierarchical `folder_rules` inheritance, topic merging across sources, and `repos.yaml` discovery (`brain config check`).
- **Indexing & OCR Pipeline:** `scan`, `status`, `search`, `init`, `update`, `index`, `ocr` (with `--dry-run` cost estimation), and `schedule` (`status` / `run` / `cron`).
- **Agent Loop & Sandbox:** Single-phase (`search`) and two-phase (`ask`) execution, 13 read-only helpers + 4 host-governed write helpers (`brain helpers --writes`), `SubprocessSandbox`, and `DockerSandbox` (`brain run`).
- **Sessions & Persistence:** Isolated chats with zero cross-session bleed, optional past-summary injection per topic, inactivity expiration, and Markdown `SessionEndReport` generation (`brain sessions list|show|end|expire`).
- **Web UI & API:** Full FastAPI backend + static frontend (`brain web` / `brain serve`), SSE event stream, approval workflow, live settings persistence, and usage tracking.
- **Benchmark & Observability:** `brain eval` CLI (`--json` supported), `--debug` scrubbed prompt logging, and `--json-logs` structured output.

### Planned / In Progress (v2+)

Documented in [`docs/ROADMAP.md`](docs/ROADMAP.md):

1. **Hybrid Semantic Search:** Fuse SQLite FTS5 (BM25) with local vector embeddings via Reciprocal Rank Fusion.
2. **Direct Google Drive API Backend:** `DriveAPIStorage` adapter conforming to `brain.fs.Storage` with incremental Changes API polling (removing the local desktop mirror requirement).
3. **Mobile / PWA Access:** Responsive mobile capture view behind authenticated HTTPS via `AuthHookMiddleware`.
4. **Activating Additional YAML Actions:** Stubs already defined in `brain/actions/definitions/` (`compare`, `study`, `gaps`, `repo_review`, `connect`, `plan`, `free_reason`) waiting to be enabled and tuned.
5. **Git Commit & Push Workflows:** Extending `brain/helpers/writes.py` beyond `repo_edit` with user-approved commits, branch creation, and pushes.
6. **Enhanced Handwriting OCR:** Equation/layout detection, multi-pass verification, and topic-specific glossaries.

---

## Quick Start

### 1. Install

Requires **Python 3.11+** and SQLite built with **FTS5** (standard on modern Linux/macOS/Python builds).

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure

Copy the example configuration and customize your local mirror path, model profiles, and folder rules:

```bash
cp brain.config.example.yaml brain.config.yaml
```

Set API keys via environment variables (or your OS keyring—never store raw keys in YAML):

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
# Optional: for private GitHub repos declared in repos.yaml
export GITHUB_TOKEN="ghp_..."
```

Validate your setup and topic tree:

```bash
brain config check
```

### 3. Index & Run

```bash
# Initial scan, optional OCR (prompts with cost estimate), repo summaries, and INDEX.md generation
brain init

# Incremental update
brain update

# Ask a grounded question scoped to a topic
brain ask "How does Backpropagation Through Time mitigate vanishing gradients?" --topic scuola/machine-learning

# Pure FTS5 + snippet search
brain search "TCP Reno" --topic scuola/reti

# Start an interactive topic chat (end with /end to generate a session summary)
brain chat --topic scuola/machine-learning

# Launch the localhost-only FastAPI Web UI (http://127.0.0.1:8000)
brain web
```

### Useful CLI Commands

| Command | Purpose |
| --- | --- |
| `brain config check` | Validate `brain.config.yaml`, inspect topics, and verify `repos.yaml` entries |
| `brain scan` / `brain status` | Incrementally scan files and inspect pending changes per topic |
| `brain ocr --dry-run` | Estimate handwritten PDF pages and Vision OCR cost without calling models |
| `brain actions list [--all]` | Inspect active (and v2 stub) YAML actions |
| `brain helpers [--writes]` | Print the compact sandbox helper reference injected into prompts |
| `brain run "print(search('gradient'))"` | Execute a Python snippet directly inside the sandbox (`--docker` optional) |
| `brain sessions list \| show \| end \| expire` | Inspect, summarize, or expire chat sessions |
| `brain eval [--json]` | Run the 20-case benchmark and token-efficiency comparison |

---

## Testing & Verification

Run the test suite and built-in evaluation locally:

```bash
pytest -q
brain eval
```

Latest verified run on this codebase:
- **`pytest -q`:** `161 passed, 1 skipped` across 20 test modules covering config rules, FTS5 indexing, OCR, sandboxing, write policies/approvals, model routing, agent loop, sessions, scheduler, FastAPI Web UI, and prompt-injection hardening (`DockerSandbox` integration test is skipped automatically when Docker daemon is unavailable).
- **`brain eval`:** `20/20` benchmark cases passing with `100%` hit rate & not-found accuracy (`67.4%` token reduction, `88.2%` cost reduction vs. naive full-file stuffing).

---

## Repository Structure

```text
.
├── brain/
│   ├── actions/       # YAML-driven action registry (ask, search + v2 stubs)
│   ├── agent/         # Two-phase AgentLoop, prompts, reply parser, context compaction
│   ├── config/        # Strict Pydantic v2 schema & folder_rules inheritance loader
│   ├── eval/          # 20-case benchmark suite & naive-stuffing baseline comparison
│   ├── fs/            # Storage abstraction, multi-source TopicResolver, repos.yaml parser
│   ├── helpers/       # Host-side RPC registry: 13 read helpers + 4 write helpers
│   ├── index/         # SQLite WAL + FTS5 schema/migrations, scanner, PDF extractor
│   ├── indexing/      # Pipeline (init/update/index), Vision OCR, repo summaries, scheduler
│   ├── models/        # Role-based ModelRouter + Anthropic/OpenAI/Ollama/CLI adapters
│   ├── sandbox/       # SubprocessSandbox (audit hooks + rlimits) & DockerSandbox
│   ├── sessions/      # Isolated session store, inactivity timeout, summary writer
│   ├── web/           # FastAPI app, SSE chat, approval UI, localhost security guardrails
│   ├── writes/        # Path/symlink policy, blocking ApprovalBroker, SHA-256 audit log
│   ├── cli.py         # Unified `brain` CLI entry point
│   ├── credentials.py # Env/keyring secret lookup and scrubbing
│   └── observability.py
├── docs/
│   └── ROADMAP.md     # Post-v1 milestones
├── scripts/
│   └── probe_antigravity.py
├── tests/             # 20 test suites (unit, integration, web, security/hardening)
├── brain.config.example.yaml
└── pyproject.toml
```

---

## Tech Stack

- **Language & Validation:** Python 3.11+, Pydantic v2, PyYAML, `platformdirs`
- **Data & Search:** SQLite (WAL mode, FTS5 with `unicode61 remove_diacritics 2`), PyMuPDF (`pymupdf`)
- **Web & API:** FastAPI, Uvicorn, Server-Sent Events (SSE), vanilla HTML/CSS/JS
- **Execution Isolation:** Python isolated subprocess (`-I -S -B`, `sys.addaudithook`, POSIX `resource` limits) & Docker (`--network none`, `--read-only`)
- **Testing:** `pytest`, `httpx` (`TestClient`), deterministic `FakeAdapter`
