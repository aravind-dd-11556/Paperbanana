from pathlib import Path
from pydantic import BaseModel


class PipelineInput(BaseModel):
    source_text: str
    reference_images: list[Path]
    diagram_type: str = "auto"
    output_dir: Path


class RetrievedReferences(BaseModel):
    top_images: list[Path]
    relevance_scores: list[float]
    reasoning: list[str]


class DiagramDescription(BaseModel):
    raw_description: str
    nodes: list[str]
    connections: list[str]
    layout_hint: str
    diagram_type: str
    reference_images_used: list[Path]


class StyledDescription(BaseModel):
    base_description: DiagramDescription
    color_palette: list[str]
    shape_style: str
    line_style: str
    typography: str
    full_styled_prompt: str


class VisualizerOutput(BaseModel):
    image_path: Path
    diagram_type: str
    generation_round: int


class CriticFeedback(BaseModel):
    is_acceptable: bool
    misalignments: list[str]
    connectivity_errors: list[str]
    refined_description: str
    round_number: int


# ── NEET-specific schemas ────────────────────────────────────────────────────

class ImageAnalysisElement(BaseModel):
    name: str
    shape: str
    position: str
    color: str = ""
    size: str = ""


class ImageAnalysis(BaseModel):
    diagram_type: str
    title: str
    layout: str
    elements: list[ImageAnalysisElement]
    connections: list[str]
    text_content: list[str]
    color_palette: list[str]
    spatial_description: str
    full_textual_representation: str


class NEETDiagramDescription(BaseModel):
    raw_description: str
    structures_to_label: list[str]
    diagram_view: str
    labeling_style: str
    biological_context: str = ""   # Biology-specific context (kept for backward compat)
    subject_context: str = ""      # Physics/Chemistry context
    diagram_type: str = "educational"

    @property
    def context(self) -> str:
        """Unified accessor — returns whichever context field is populated."""
        return self.subject_context or self.biological_context


class NEETStyledDescription(BaseModel):
    base_description: NEETDiagramDescription
    color_palette: list[str]
    outline_style: str
    label_style: str
    full_styled_prompt: str


class MCQOption(BaseModel):
    A: str
    B: str
    C: str
    D: str


class MCQQuestion(BaseModel):
    question_number: int
    question: str
    options: MCQOption
    correct_answer: str
    explanation: str
    difficulty: str
    ncert_reference: str


class NEETOutput(BaseModel):
    topic: str
    diagram_path: Path
    questions: list[MCQQuestion]
    questions_json_path: Path
