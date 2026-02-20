"""
NEET Biology Pipeline
Extends PaperBanana for NEET question paper preparation.

Flow:
  Question Text
    → NEETPlanner (diagram description + structures)
    → NEETStylest (NCERT textbook style)
    → [Visualizer → NEETCritic] × max_rounds
    → QuestionGenerator (MCQ questions from diagram)
    → Output: diagram PNG + questions JSON
"""
import json
import logging
from datetime import datetime
from pathlib import Path

import ollama
from google import genai

from .agents.critic import CriticAgent
from .agents.question_generator import QuestionGeneratorAgent
from .agents.visualizer import VisualizerAgent
from .models.prompts import (
    NEET_CHEMISTRY_CRITIC_SYSTEM,
    NEET_CHEMISTRY_CRITIC_USER,
    NEET_CHEMISTRY_PLANNER_SYSTEM,
    NEET_CHEMISTRY_PLANNER_USER,
    NEET_CHEMISTRY_STYLIST_SYSTEM,
    NEET_CHEMISTRY_STYLIST_USER,
    NEET_CRITIC_SYSTEM,
    NEET_CRITIC_USER,
    NEET_PHYSICS_CRITIC_SYSTEM,
    NEET_PHYSICS_CRITIC_USER,
    NEET_PHYSICS_PLANNER_SYSTEM,
    NEET_PHYSICS_PLANNER_USER,
    NEET_PHYSICS_STYLIST_SYSTEM,
    NEET_PHYSICS_STYLIST_USER,
    NEET_PLANNER_SYSTEM,
    NEET_PLANNER_USER,
    NEET_STYLIST_SYSTEM,
    NEET_STYLIST_USER,
)
from .models.schemas import (
    DiagramDescription,
    MCQQuestion,
    NEETDiagramDescription,
    NEETOutput,
    NEETStyledDescription,
    StyledDescription,
)
from .utils.config_loader import load_config

# Prompt dispatch table — maps subject name to its prompt set
_SUBJECT_PROMPTS: dict[str, dict[str, str]] = {
    "Biology": {
        "planner_system": NEET_PLANNER_SYSTEM,
        "planner_user": NEET_PLANNER_USER,
        "stylist_system": NEET_STYLIST_SYSTEM,
        "stylist_user": NEET_STYLIST_USER,
        "critic_system": NEET_CRITIC_SYSTEM,
        "critic_user": NEET_CRITIC_USER,
    },
    "Physics": {
        "planner_system": NEET_PHYSICS_PLANNER_SYSTEM,
        "planner_user": NEET_PHYSICS_PLANNER_USER,
        "stylist_system": NEET_PHYSICS_STYLIST_SYSTEM,
        "stylist_user": NEET_PHYSICS_STYLIST_USER,
        "critic_system": NEET_PHYSICS_CRITIC_SYSTEM,
        "critic_user": NEET_PHYSICS_CRITIC_USER,
    },
    "Chemistry": {
        "planner_system": NEET_CHEMISTRY_PLANNER_SYSTEM,
        "planner_user": NEET_CHEMISTRY_PLANNER_USER,
        "stylist_system": NEET_CHEMISTRY_STYLIST_SYSTEM,
        "stylist_user": NEET_CHEMISTRY_STYLIST_USER,
        "critic_system": NEET_CHEMISTRY_CRITIC_SYSTEM,
        "critic_user": NEET_CHEMISTRY_CRITIC_USER,
    },
}

logger = logging.getLogger(__name__)


class NEETPipeline:
    def __init__(self, config_path: str = "config.yaml", num_questions: int = 5):
        self.config = load_config(config_path)
        self.num_questions = num_questions
        self._init_clients()
        self._init_agents()

    def _init_clients(self):
        self.ollama_client = ollama.Client(
            host=self.config["ollama"]["host"]
        )
        self.google_client = genai.Client(
            api_key=self.config["google"]["api_key"]
        )

    def _init_agents(self):
        cfg = self.config
        vision_model = cfg["ollama"]["vision_model"]

        self.visualizer = VisualizerAgent(
            ollama_client=self.ollama_client,
            google_client=self.google_client,
            coder_model=cfg["ollama"]["coder_model"],
            imagen_model=cfg["google"]["imagen_model"],
            aspect_ratio=cfg["visualizer"]["aspect_ratio"],
        )
        self.question_generator = QuestionGeneratorAgent(
            client=self.ollama_client,
            model=vision_model,
            num_questions=self.num_questions,
        )
        self.max_rounds = cfg["pipeline"]["critic_max_rounds"]
        self.vision_model = vision_model

    def run(
        self,
        question_text: str,
        output_dir: Path | None = None,
        subject: str = "Biology",
        generate_mcqs: bool = True,
    ) -> NEETOutput:
        """
        Run the NEET pipeline for a single question.
        Returns NEETOutput with diagram path and MCQ questions.
        """
        output_dir = output_dir or Path(self.config["pipeline"]["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if subject not in _SUBJECT_PROMPTS:
            raise ValueError(
                f"Unknown subject '{subject}'. Must be one of: {list(_SUBJECT_PROMPTS)}"
            )

        # ── Step 1: NEET Planner ─────────────────────────────────────────
        logger.info("[1/4] NEET PLANNER | Designing %s diagram...", subject)
        neet_desc = self._plan(question_text, subject)

        # ── Step 2: NEET Stylist ─────────────────────────────────────────
        logger.info("[2/4] NEET STYLIST | Applying NCERT %s textbook style...", subject)
        styled = self._style(neet_desc, subject)

        # ── Step 3: Visualizer + NEET Critic loop ────────────────────────
        current_styled = styled
        final_image_path: Path | None = None

        for round_num in range(1, self.max_rounds + 1):
            output_path = output_dir / f"neet_{timestamp}_r{round_num}.png"
            logger.info(
                f"[3/4] VISUALIZER | Round {round_num}/{self.max_rounds}"
            )
            viz_output = self.visualizer.run(current_styled, output_path, round_num)
            final_image_path = viz_output.image_path

            logger.info(f"[3/4] NEET CRITIC | Round {round_num}/{self.max_rounds}")
            feedback = self._critique(
                question_text, current_styled, viz_output.image_path, round_num, subject
            )

            if feedback["is_acceptable"]:
                logger.info(f"Critic APPROVED on round {round_num}.")
                break
            if round_num < self.max_rounds:
                logger.info(
                    f"Issues: {feedback['misalignments'][:2]} — refining..."
                )
                current_styled = self._apply_feedback(
                    current_styled, feedback["refined_description"]
                )
            else:
                logger.warning(
                    f"Max rounds ({self.max_rounds}) reached. "
                    "Returning best-effort diagram."
                )

        if final_image_path is None:
            raise RuntimeError(
                "Visualizer produced no output after all rounds. "
                "Check that GOOGLE_GEMINI_API_KEY is valid and config.yaml is correct."
            )

        # ── Step 4: Question Generator ───────────────────────────────────
        questions = []
        topic = f"{subject} Diagram"
        if generate_mcqs:
            logger.info("[4/4] QUESTION GENERATOR | Creating NEET MCQs...")
            topic, questions = self.question_generator.run(
                original_question=question_text,
                structures=neet_desc.structures_to_label,
                biological_context=neet_desc.context,
            )
        else:
            logger.info("[4/4] QUESTION GENERATOR | Skipped (generate_mcqs=False)")

        # ── Save questions as JSON ───────────────────────────────────────
        questions_path = output_dir / f"neet_{timestamp}_questions.json"
        self._save_questions(topic, question_text, questions, questions_path)

        result = NEETOutput(
            topic=topic,
            diagram_path=final_image_path,
            questions=questions,
            questions_json_path=questions_path,
        )
        logger.info(
            f"NEET pipeline complete | "
            f"Diagram: {final_image_path.name} | "
            f"Questions: {questions_path.name} | "
            f"MCQs generated: {len(questions)}"
        )
        return result

    # ── Internal helpers ─────────────────────────────────────────────────

    def _plan(self, question_text: str, subject: str = "Biology") -> NEETDiagramDescription:
        prompts = _SUBJECT_PROMPTS[subject]
        response = self.ollama_client.chat(
            model=self.vision_model,
            messages=[
                {"role": "system", "content": prompts["planner_system"]},
                {
                    "role": "user",
                    "content": prompts["planner_user"].format(
                        question_text=question_text
                    ),
                },
            ],
            format="json",
            think=False,
        )
        p = json.loads(response.message.content)
        desc = NEETDiagramDescription(
            raw_description=p["raw_description"],
            structures_to_label=p.get("structures_to_label", []),
            diagram_view=p.get("diagram_view", "schematic"),
            labeling_style=p.get("labeling_style", "callout arrows"),
            biological_context=p.get("biological_context", ""),
            subject_context=p.get("subject_context", ""),
            diagram_type="educational",
        )
        logger.info(
            f"Planned: {desc.diagram_view} | "
            f"Structures to label: {len(desc.structures_to_label)}"
        )
        return desc

    def _style(self, desc: NEETDiagramDescription, subject: str = "Biology") -> StyledDescription:
        prompts = _SUBJECT_PROMPTS[subject]
        response = self.ollama_client.chat(
            model=self.vision_model,
            messages=[
                {"role": "system", "content": prompts["stylist_system"]},
                {
                    "role": "user",
                    "content": prompts["stylist_user"].format(
                        diagram_description=desc.raw_description
                    ),
                },
            ],
            format="json",
            think=False,
        )
        p = json.loads(response.message.content)

        # Build a StyledDescription compatible with VisualizerAgent
        dummy_base = DiagramDescription(
            raw_description=desc.raw_description,
            nodes=desc.structures_to_label,
            connections=[],
            layout_hint="schematic",
            diagram_type="educational",
            reference_images_used=[],
        )
        return StyledDescription(
            base_description=dummy_base,
            color_palette=p.get("color_palette", ["#FFFFFF", "#1A1A1A", "#FFD6CC"]),
            shape_style=p.get("outline_style", "thin black outlines"),
            line_style=p.get("label_style", "thin callout lines"),
            typography="Arial 11pt sans-serif",
            full_styled_prompt=p["full_styled_prompt"],
        )

    def _critique(
        self,
        question_text: str,
        styled: StyledDescription,
        image_path: Path,
        round_number: int,
        subject: str = "Biology",
    ) -> dict:
        prompts = _SUBJECT_PROMPTS[subject]
        response = self.ollama_client.chat(
            model=self.vision_model,
            messages=[
                {"role": "system", "content": prompts["critic_system"]},
                {
                    "role": "user",
                    "content": prompts["critic_user"].format(
                        source_text=question_text,
                        styled_description=styled.full_styled_prompt,
                        round_number=round_number,
                        max_rounds=self.max_rounds,
                    ),
                    "images": [str(image_path)],
                },
            ],
            format="json",
            think=False,
        )
        try:
            return json.loads(response.message.content)
        except json.JSONDecodeError as e:
            logger.warning(
                "Critic returned invalid JSON on round %d: %s — treating as rejection.",
                round_number, e,
            )
            return {
                "is_acceptable": False,
                "misalignments": ["Critic response was not valid JSON — refinement skipped."],
                "connectivity_errors": [],
                "refined_description": "",
            }

    @staticmethod
    def _apply_feedback(styled: StyledDescription, refined: str) -> StyledDescription:
        return StyledDescription(
            base_description=styled.base_description,
            color_palette=styled.color_palette,
            shape_style=styled.shape_style,
            line_style=styled.line_style,
            typography=styled.typography,
            full_styled_prompt=refined,
        )

    @staticmethod
    def _save_questions(
        topic: str,
        original_question: str,
        questions: list[MCQQuestion],
        path: Path,
    ) -> None:
        data = {
            "topic": topic,
            "source_question": original_question,
            "total_questions": len(questions),
            "questions": [
                {
                    "question_number": q.question_number,
                    "question": q.question,
                    "options": {
                        "A": q.options.A,
                        "B": q.options.B,
                        "C": q.options.C,
                        "D": q.options.D,
                    },
                    "correct_answer": q.correct_answer,
                    "explanation": q.explanation,
                    "difficulty": q.difficulty,
                    "ncert_reference": q.ncert_reference,
                }
                for q in questions
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Questions saved: {path}")
