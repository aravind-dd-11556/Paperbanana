# CLAUDE.md — PaperBanana

## Project Overview

PaperBanana is a 5-agent agentic pipeline that generates publication-ready academic diagrams and NEET Biology/Physics/Chemistry MCQ question sets. It implements arXiv:2601.23265 using Ollama cloud VLMs for reasoning and Google Imagen for image generation.

## Architecture

### Two Pipeline Modes

**Research mode** (`paperbanana/pipeline.py`) — generates methodology/statistical diagrams from papers:
```
Retriever → Planner → Stylist → [Visualizer ↔ Critic] × max_rounds → PNG
```

**NEET mode** (`paperbanana/neet_pipeline.py`) — generates NEET-style biology/physics/chemistry diagrams + MCQs:
```
NEETPlanner → NEETStylest → [Visualizer ↔ NEETCritic] × max_rounds → QuestionGenerator → PNG + JSON
```

### Agent Responsibilities

| Agent | File | Model | Role |
|-------|------|-------|------|
| Retriever | `agents/retriever.py` | `qwen3-vl:235b-instruct-cloud` | Scores reference images by relevance, returns top-N |
| Planner | `agents/planner.py` | `qwen3-vl:235b-instruct-cloud` | Converts source text → structured `DiagramDescription` |
| Stylist | `agents/stylist.py` | `qwen3-vl:235b-instruct-cloud` | Adds color/shape/typography → `StyledDescription` |
| Visualizer | `agents/visualizer.py` | Google Imagen / `qwen3-coder:480b-cloud` | Generates PNG via Imagen API or Matplotlib subprocess |
| Critic | `agents/critic.py` | `qwen3-vl:235b-instruct-cloud` | Vision-based alignment check → `CriticFeedback` |
| QuestionGenerator | `agents/question_generator.py` | `qwen3-vl:235b-instruct-cloud` | NEET MCQs from diagram structures |

### Key Files

```
main.py                          # CLI entry point (click + rich)
config.yaml                      # All config — models, API keys, pipeline params
paperbanana/
  pipeline.py                    # Research mode orchestrator
  neet_pipeline.py               # NEET mode orchestrator + _SUBJECT_PROMPTS dispatch table
  agents/                        # One file per agent
  models/
    schemas.py                   # Pydantic models for all inter-agent payloads
    prompts.py                   # ALL prompt templates (centralized here)
  utils/
    config_loader.py             # Loads config.yaml, resolves ${ENV_VAR} inline
    image_utils.py               # Base64 encoding, image loading/saving
    code_executor.py             # Sandboxed subprocess runner for Matplotlib code
    pdf_generator.py             # ReportLab NEET-style PDF generator
    pdf_reader.py                # pypdf text extraction + methodology section heuristic
  logging_setup.py               # Rich-based logger setup
outputs/                         # Generated PNGs and JSONs land here
.agents/code-reviews/            # Code review outputs
```

## Running the Project

### Prerequisites

```bash
# Set environment variables (no API keys in code)
export ANTHROPIC_API_KEY="..."   # if using Claude via Anthropic API directly
export GOOGLE_API_KEY="..."      # for Google Imagen

# Install dependencies
pip install -r requirements.txt

# Ollama must be running locally
ollama serve
```

### CLI Commands

```bash
# NEET mode — diagram + MCQs from a question
python main.py --mode neet --text "Draw a well-labelled diagram of a plant cell" --questions 5

# NEET mode — with PDF export
python main.py --mode neet --text "Show the stages of mitosis" --questions 5 --pdf

# Research mode — diagram from PDF
python main.py --input paper.pdf --refs ./references/

# Research mode — force statistical diagram
python main.py --text "accuracy increased from 72% to 89%..." --diagram-type statistical

# Debug logging
python main.py --mode neet --text "..." --verbose
```

### Output Files

NEET mode produces two files per run, timestamped:
- `outputs/neet_YYYYMMDD_HHMMSS_r{N}.png` — diagram (N = round Critic approved)
- `outputs/neet_YYYYMMDD_HHMMSS_questions.json` — MCQ JSON

Research mode produces:
- `outputs/diagram_YYYYMMDD_HHMMSS_r{N}.png`

## Configuration (config.yaml)

```yaml
ollama:
  host: "http://localhost:11434"
  vision_model: "qwen3-vl:235b-instruct-cloud"   # Retriever, Stylist, Critic, NEET agents
  planner_model: "qwen3-vl:235b-instruct-cloud"   # Planner
  coder_model: "qwen3-coder:480b-cloud"            # Statistical diagram code generation

google:
  api_key: "..."                                   # Google Gemini / Imagen API key
  imagen_model: "imagen-4.0-generate-001"

pipeline:
  retriever_top_n: 3                               # Max reference images passed to Planner
  critic_max_rounds: 3                             # Max Visualizer→Critic iterations
  output_dir: "./outputs"
  diagram_type: "auto"                             # auto | methodology | statistical

visualizer:
  aspect_ratio: "16:9"
```

**Note:** `config.yaml` supports inline `${ENV_VAR}` substitution (e.g., `api_key: "${GOOGLE_API_KEY}"`). The `config_loader.py` uses `re.sub` to expand these.

## Data Flow and Schemas (schemas.py)

All inter-agent payloads are Pydantic `BaseModel`s:

- `RetrievedReferences` — Retriever output: `top_images`, `relevance_scores`, `reasoning`
- `DiagramDescription` — Planner output: `nodes`, `connections`, `layout_hint`, `diagram_type`
- `StyledDescription` — Stylist output: `color_palette`, `shape_style`, `line_style`, `typography`, `full_styled_prompt`
- `VisualizerOutput` — image path + metadata
- `CriticFeedback` — `is_acceptable`, `misalignments`, `connectivity_errors`, `refined_description`
- `NEETDiagramDescription` — NEET Planner output: `structures_to_label`, `diagram_view`, `context` (property)
- `NEETOutput` — final: `topic`, `diagram_path`, `questions`, `questions_json_path`
- `MCQQuestion` / `MCQOption` — NEET MCQ with difficulty, NCERT reference

## Prompt Management

All prompts live in `paperbanana/models/prompts.py`. Never embed prompts inline in agents.

NEET subjects are dispatched via `_SUBJECT_PROMPTS` dict in `neet_pipeline.py`:
- Keys: `"Biology"`, `"Physics"`, `"Chemistry"`
- Each has: `planner_system`, `planner_user`, `stylist_system`, `stylist_user`, `critic_system`, `critic_user`

To add a new NEET subject: add prompts to `prompts.py`, add an entry to `_SUBJECT_PROMPTS`.

## Visualizer Modes

The Visualizer picks mode from `styled.base_description.diagram_type`:

- `"statistical"` → calls `qwen3-coder` to generate Matplotlib Python code → validates imports → runs in subprocess with 30s timeout. The generated code must use `OUTPUT_PATH` variable to save the figure.
- Any other type → calls Google Imagen API with `full_styled_prompt`.

## Security: Code Executor

`utils/code_executor.py` blocks dangerous imports before executing LLM-generated code:
```
os, sys, subprocess, shutil, socket, requests, urllib, http,
ftplib, smtplib, pathlib, tempfile, importlib, ctypes,
multiprocessing, threading
```
If a blocked import is detected, `RuntimeError` is raised before any execution. **Never bypass this check.**

## Critic Loop Behaviour

- JSON decode failure from VLM is treated as **rejection** (`is_acceptable: False`), not approval.
- If `max_rounds` is reached without approval, the last generated image is returned with a warning.
- `_apply_critic_feedback` / `_apply_feedback` preserve Stylist style metadata; only `full_styled_prompt` is replaced with the Critic's refined description.
- If `final_image_path` is still `None` after the loop, a `RuntimeError` is raised (guard in both `pipeline.py` and `neet_pipeline.py`).

## Logging

- Use `logger = logging.getLogger(__name__)` in every module — never flat names like `"retriever"`.
- `logging_setup.py` configures Rich handler. Called once in `main.py` via `setup_logger("paperbanana", verbose)`.
- Log level: INFO by default, DEBUG with `--verbose`.

## PDF Generation (utils/pdf_generator.py)

```python
from paperbanana.utils.pdf_generator import generate_neet_pdf

pdf_path = generate_neet_pdf(
    questions_json="outputs/neet_..._questions.json",
    diagram_image="outputs/neet_..._r3.png",   # optional
    output_pdf=None,                            # defaults to same dir/name as JSON
    subject="Biology",                          # Biology | Physics | Chemistry
)
```

The `subject` param controls the header label (`PaperBanana · NEET Biology`). Always pass it explicitly.

## Code Conventions

- **Pydantic everywhere**: all inter-agent data uses schemas from `schemas.py`. No raw dicts between agents (except `NEETCritic` which returns a plain `dict` from `_critique()`).
- **Prompts centralised**: all LLM prompts in `models/prompts.py`.
- **No inline API keys**: use `config.yaml` with `${ENV_VAR}` substitution.
- **Logging**: `getLogger(__name__)` only.
- **Error handling**: catch specific exceptions (`KeyError`, `json.JSONDecodeError`). Never `except Exception` silently.
- **Type hints**: use `Path | None`, `list[str]`, etc. (Python 3.10+ union syntax).

## Common Pitfalls

- Ollama `chat()` calls require `think=False` to disable chain-of-thought output when using cloud models (`qwen3-vl`, `qwen3-coder`). Forgetting this produces verbose reasoning in the response content.
- Imagen safety filter may reject anatomical/NEET-specific prompts — simplify the `full_styled_prompt` if `RuntimeError("Imagen API returned no images")` is raised.
- `encode_image_base64()` only accepts `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`. Other formats raise `ValueError`.
- NEET subjects must be one of `"Biology"`, `"Physics"`, `"Chemistry"` — checked at `run()` entry.

## Integration with NEET-RAG

PaperBanana's outputs can be consumed by the NEET-RAG system at `/Users/aravind-11556/Documents/NEET-RAG/`. The questions JSON and diagram PNG can be passed to `generate_neet_pdf()` and then used in test session generation via NEET-RAG's `TestService`.
