# PaperBanana

An agentic pipeline that automatically generates publication-ready academic diagrams and NEET Biology / Physics / Chemistry MCQ question sets from text or PDF input.

Based on the paper: **[PaperBanana: Automating Academic Illustration for AI Scientists](https://arxiv.org/abs/2601.23265)** (arXiv:2601.23265)

---

## What It Does

**Research mode** — paste a paper's methodology section or upload a PDF and get a clean diagram out:

```
Source Text / PDF  →  Retriever  →  Planner  →  Stylist  →  Visualizer  →  Critic  →  PNG
```

**NEET mode** — give it a NEET Biology / Physics / Chemistry question and get a labelled diagram plus MCQs:

```
Question Text  →  NEET Planner  →  NEET Stylist  →  Visualizer  →  NEET Critic  →  Question Generator  →  PNG + JSON (+ PDF)
```

Both pipelines run a **Critic feedback loop** (up to 3 rounds) where a vision model checks the generated image and refines the prompt if the diagram doesn't match the description.

**Analyze mode** — extract a detailed textual representation from any image using a vision LLM:

```
Image  →  ImageAnalyzerAgent (VLM)  →  Structured JSON (elements, connections, colors, layout, spatial description)
```

**ML Analyze mode** — same output, but using pure classical ML/CV algorithms (no AI/LLM calls):

```
Image  →  MLImageAnalyzerAgent (OpenCV + scikit-learn + Tesseract OCR)  →  Structured JSON
```

The ML analyzer uses adaptive thresholding, contour detection, KMeans color clustering, Hough line transforms, HSV color segmentation, and pytesseract OCR to produce a textual representation detailed enough for an LLM to recreate the original image.

---

## Quick Reference

```bash
# NEET — diagram + 5 MCQs
python main.py --mode neet --text "Draw a well-labelled diagram of a plant cell"

# NEET — custom question count + PDF export
python main.py --mode neet --text "Show the stages of mitosis" --questions 8 --pdf

# NEET — from a text file
python main.py --mode neet --input question.txt --questions 5

# Research — from raw text
python main.py --text "We propose a two-stage pipeline using a transformer encoder..."

# Research — from PDF with reference images
python main.py --input paper.pdf --refs ./references/

# Research — force statistical (Matplotlib) diagram
python main.py --input paper.pdf --diagram-type statistical

# Analyze — image → text (AI/VLM)
python main.py --mode analyze --input diagram.png

# ML Analyze — image → text (no AI, pure ML/CV)
python main.py --mode mlanalyse --input screenshot.png --verbose

# Any mode — debug output
python main.py --mode neet --text "..." --verbose
```

---

## Architecture

Seven specialised agents, each with a focused role:

| Agent | Model | Role |
|-------|-------|------|
| **Retriever** | `qwen3-vl:235b-instruct-cloud` | Scores reference images by structural relevance; returns top-N |
| **Planner** | `qwen3-vl:235b-instruct-cloud` | Converts source text → structured diagram description (nodes, connections, layout) |
| **Stylist** | `qwen3-vl:235b-instruct-cloud` | Synthesises color palette, shapes, typography from reference images |
| **Visualizer** | Google Imagen `imagen-4.0-generate-001` / `qwen3-coder:480b-cloud` | Generates PNG via Imagen API (methodology) or Matplotlib subprocess (statistical) |
| **Critic** | `qwen3-vl:235b-instruct-cloud` | Compares the generated image against the source description; returns refinement feedback |
| **ImageAnalyzer** | `qwen3-vl:235b-instruct-cloud` | Vision LLM image → structured textual representation |
| **MLImageAnalyzer** | OpenCV + scikit-learn + Tesseract | Pure ML/CV image → structured textual representation (no LLM) |

---

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) running locally (`ollama serve`) with cloud model access
- Google Gemini API key (for Imagen image generation)
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) binary installed (for `mlanalyse` mode)

---

## Installation

```bash
git clone https://github.com/your-username/paperbanana.git
cd paperbanana

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### API Key Setup

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

> Get a Google API key at [aistudio.google.com](https://aistudio.google.com) — the Imagen model requires Gemini API access.

---

## Usage

### NEET Mode

Generate a labelled diagram + MCQ questions for a NEET topic:

```bash
# Basic — 5 questions (default)
python main.py --mode neet --text "Draw a well-labelled diagram of a plant cell"

# Custom number of questions
python main.py --mode neet --text "Show the stages of mitosis" --questions 8

# Export as PDF
python main.py --mode neet --text "Draw the structure of a nephron" --questions 5 --pdf

# From a PDF or text file
python main.py --mode neet --input biology_question.txt --questions 5
```

Output files (in `./outputs/`):
```
neet_20260219_222257_r2.png          ← diagram (r2 = approved on round 2)
neet_20260219_222257_questions.json  ← MCQs in JSON
neet_20260219_222257.pdf             ← full question paper (with --pdf)
```

### Research Mode

Generate a diagram from a research paper's methodology section:

```bash
# From raw text
python main.py --text "We propose a two-stage pipeline. Stage 1 encodes input using a transformer encoder. Stage 2 passes the encoding to a decoder via cross-attention."

# From a PDF (auto-extracts methodology section)
python main.py --input paper.pdf

# With reference images to guide style
python main.py --input paper.pdf --refs ./references/

# Force diagram type
python main.py --input paper.pdf --diagram-type statistical

# Custom output directory
python main.py --input paper.pdf --output ./my_outputs/
```

Output files (in `./outputs/`):
```
diagram_20260219_214414_r1.png       ← diagram
```

### Analyze Mode

Extract a structured textual representation from any image using a vision LLM:

```bash
# Basic analysis
python main.py --mode analyze --input diagram.png

# Custom output directory
python main.py --mode analyze --input chart.jpg --output ./analysis/
```

### ML Analyze Mode

Same structured output, but using pure classical ML/CV — no LLM, no API keys, fully offline:

```bash
# Analyze a screenshot
python main.py --mode mlanalyse --input screenshot.png

# With debug logging (shows detection scores, contour counts, etc.)
python main.py --mode mlanalyse --input diagram.png --verbose
```

The ML analyzer classifies images into 7 types (chart, diagram, screenshot, document, table, code, meme/text) and dispatches to a specialised strategy for each. Screenshots get a hierarchical band → column → cell layout parser; diagrams get nested contour detection with parent-child hierarchy.

### All Options

```
Options:
  -m, --mode [research|neet|analyze|mlanalyse]
                                 Pipeline mode (default: research)
  -i, --input FILE               Path to a PDF, .txt, or image file
  -t, --text TEXT                Raw text / question string
  -r, --refs FOLDER              [research] Folder of reference images
  -o, --output DIR               Output directory (default: ./outputs/)
  -c, --config FILE              Path to config.yaml (default: config.yaml)
  --diagram-type [auto|methodology|statistical]
                                 [research] Force diagram type
  -q, --questions INT            [neet] Number of MCQ questions (default: 5)
  --pdf                          [neet] Export diagram + questions as PDF
  -v, --verbose                  Enable debug logging
```

---

## PDF Output

The `--pdf` flag generates a NEET-style two-page question paper:

- **Page 1** — topic header, diagram image, numbered MCQs with difficulty badges (Easy / Medium / Hard)
- **Page 2** — answer key with full explanations and NCERT references

The `subject` in the PDF header (`PaperBanana · NEET Biology`) matches the subject specified when using the pipeline programmatically.

---

## Configuration

Edit `config.yaml` to change models or pipeline parameters:

```yaml
ollama:
  host: "http://localhost:11434"
  vision_model: "qwen3-vl:235b-instruct-cloud"   # Retriever, Stylist, Critic
  planner_model: "qwen3-vl:235b-instruct-cloud"   # Planner
  coder_model: "qwen3-coder:480b-cloud"            # Statistical diagram code gen

google:
  api_key: "${GOOGLE_API_KEY}"                     # loaded from .env
  imagen_model: "imagen-4.0-generate-001"

pipeline:
  retriever_top_n: 3        # max reference images passed to Planner
  critic_max_rounds: 3      # max Visualizer→Critic iterations
  output_dir: "./outputs"
  diagram_type: "auto"      # auto | methodology | statistical

visualizer:
  aspect_ratio: "16:9"
```

---

## Programmatic Usage

```python
from paperbanana.neet_pipeline import NEETPipeline
from paperbanana.utils.pdf_generator import generate_neet_pdf

# NEET Pipeline
pipeline = NEETPipeline(config_path="config.yaml", num_questions=5)
result = pipeline.run(
    question_text="Draw a well-labelled diagram of a plant cell",
    subject="Biology",   # Biology | Physics | Chemistry
)
print(result.diagram_path)        # Path to PNG
print(result.questions_json_path) # Path to JSON

# Export PDF
pdf_path = generate_neet_pdf(
    questions_json=result.questions_json_path,
    diagram_image=result.diagram_path,
    subject="Biology",
)
```

```python
from paperbanana.pipeline import Pipeline

# Research Pipeline
pipeline = Pipeline(config_path="config.yaml")
diagram_path = pipeline.run(
    source_text="We propose a two-stage framework...",
    refs_folder=Path("./references/"),  # optional
    diagram_type="auto",                # auto | methodology | statistical
)
print(diagram_path)
```

```python
from pathlib import Path
from paperbanana.agents.ml_image_analyzer import MLImageAnalyzerAgent

# ML Image Analysis (no LLM, fully offline)
analyzer = MLImageAnalyzerAgent(n_colors=6)
result = analyzer.run(Path("screenshot.png"))
print(result["diagram_type"])                   # e.g. "ui_screenshot"
print(result["full_textual_representation"])    # detailed page layout
print(result["elements"])                       # list of detected elements
print(result["connections"])                    # element relationships
```

---

## Project Structure

```
PaperBanana/
├── main.py                          # CLI entry point
├── config.yaml                      # Models, API keys, pipeline params
├── requirements.txt
├── .env                             # API keys (git-ignored)
│
├── paperbanana/
│   ├── pipeline.py                  # Research mode orchestrator
│   ├── neet_pipeline.py             # NEET mode orchestrator
│   ├── logging_setup.py             # Rich-based logger
│   │
│   ├── agents/
│   │   ├── retriever.py             # VLM image scoring
│   │   ├── planner.py               # Diagram structure planning
│   │   ├── stylist.py               # Style synthesis
│   │   ├── visualizer.py            # Imagen API + Matplotlib runner
│   │   ├── critic.py                # VLM alignment checker
│   │   ├── question_generator.py    # NEET MCQ generation
│   │   ├── image_analyzer.py        # VLM image → text analyzer
│   │   └── ml_image_analyzer.py     # Pure ML/CV image → text analyzer
│   │
│   ├── models/
│   │   ├── schemas.py               # Pydantic data models
│   │   └── prompts.py               # All LLM prompt templates
│   │
│   └── utils/
│       ├── config_loader.py         # YAML config + ${ENV_VAR} resolution
│       ├── image_utils.py           # Image loading, base64 encoding
│       ├── code_executor.py         # Sandboxed Matplotlib subprocess
│       ├── pdf_generator.py         # ReportLab NEET PDF builder
│       └── pdf_reader.py            # pypdf text extraction
│
└── outputs/                         # Generated files (git-ignored)
```

---

## Security

LLM-generated Matplotlib code (statistical diagram mode) is validated before execution. The following modules are blocked and will cause an immediate `RuntimeError` if imported in generated code:

`os`, `sys`, `subprocess`, `shutil`, `socket`, `requests`, `urllib`, `http`, `ftplib`, `smtplib`, `pathlib`, `tempfile`, `importlib`, `ctypes`, `multiprocessing`, `threading`

---

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `Environment variable 'GOOGLE_API_KEY' is not set` | Missing `.env` file | Create `.env` with `GOOGLE_API_KEY=...` |
| `Imagen API returned no images` | Prompt triggered safety filter | Simplify or rephrase the description |
| `No extractable text found` | Scanned PDF (image-based) | Convert to text first or use `--text` |
| `Generated code imports blocked module` | LLM tried to import a dangerous module | Retry; the Critic loop will refine the prompt |
| Ollama connection refused | Ollama not running | Run `ollama serve` in a separate terminal |
| `TesseractNotFoundError` | Tesseract binary not installed | `brew install tesseract` (macOS) or `apt install tesseract-ocr` (Linux) |

---

## License

MIT
