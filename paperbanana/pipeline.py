"""
Pipeline Orchestrator
Wires all 5 agents in sequence and manages the Critic feedback loop.

Flow:
  Retriever → Planner → Stylist → [Visualizer → Critic] × max_rounds
"""
import logging
from datetime import datetime
from pathlib import Path

import ollama
from google import genai

from .agents.critic import CriticAgent
from .agents.planner import PlannerAgent
from .agents.retriever import RetrieverAgent
from .agents.stylist import StylistAgent
from .agents.visualizer import VisualizerAgent
from .models.schemas import StyledDescription
from .utils.config_loader import load_config
from .utils.image_utils import load_reference_images

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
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

        self.retriever = RetrieverAgent(
            client=self.ollama_client,
            model=vision_model,
            top_n=cfg["pipeline"]["retriever_top_n"],
        )
        self.planner = PlannerAgent(
            client=self.ollama_client,
            model=cfg["ollama"]["planner_model"],
        )
        self.stylist = StylistAgent(
            client=self.ollama_client,
            model=vision_model,
        )
        self.visualizer = VisualizerAgent(
            ollama_client=self.ollama_client,
            google_client=self.google_client,
            coder_model=cfg["ollama"]["coder_model"],
            imagen_model=cfg["google"]["imagen_model"],
            aspect_ratio=cfg["visualizer"]["aspect_ratio"],
        )
        self.critic = CriticAgent(
            client=self.ollama_client,
            model=vision_model,
            max_rounds=cfg["pipeline"]["critic_max_rounds"],
        )

    def run(
        self,
        source_text: str,
        refs_folder: Path | None = None,
        output_dir: Path | None = None,
        diagram_type: str = "auto",
    ) -> Path:
        """
        Execute the full PaperBanana pipeline.
        Returns the path to the final generated image.
        """
        output_dir = output_dir or Path(self.config["pipeline"]["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        max_rounds = self.config["pipeline"]["critic_max_rounds"]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # ── Step 1: Load all reference images ──────────────────────────
        all_refs = load_reference_images(refs_folder)
        logger.info(
            f"[1/5] RETRIEVER | {len(all_refs)} total reference image(s) available"
        )

        # ── Step 2: Retriever — score and rank references ───────────────
        retrieved = self.retriever.run(source_text, all_refs)

        # ── Step 3: Planner — build structured diagram description ──────
        logger.info("[2/5] PLANNER")
        description = self.planner.run(source_text, retrieved.top_images)

        # Allow user to override auto-detected diagram type
        if diagram_type != "auto":
            logger.info(f"Overriding diagram type to '{diagram_type}'")
            description.diagram_type = diagram_type

        # ── Step 4: Stylist — synthesize style and augment description ──
        logger.info("[3/5] STYLIST")
        styled = self.stylist.run(description, all_refs)

        # ── Step 5: Critic Loop — Visualizer ↔ Critic × max_rounds ─────
        current_styled = styled
        final_image_path: Path | None = None

        for round_num in range(1, max_rounds + 1):
            output_path = (
                output_dir / f"diagram_{timestamp}_r{round_num}.png"
            )

            logger.info(f"[4/5] VISUALIZER | Round {round_num}/{max_rounds}")
            viz_output = self.visualizer.run(
                current_styled, output_path, round_num
            )

            logger.info(f"[5/5] CRITIC | Round {round_num}/{max_rounds}")
            feedback = self.critic.run(
                source_text, current_styled, viz_output.image_path, round_num
            )

            final_image_path = viz_output.image_path

            if feedback.is_acceptable:
                logger.info(
                    f"Pipeline complete in {round_num} round(s)."
                )
                break

            if round_num < max_rounds:
                logger.info(
                    f"Applying critic feedback for round {round_num + 1}..."
                )
                current_styled = self._apply_critic_feedback(
                    current_styled, feedback.refined_description
                )
            else:
                logger.warning(
                    f"Max rounds ({max_rounds}) reached without Critic approval. "
                    "Returning best-effort image."
                )

        if final_image_path is None:
            raise RuntimeError(
                "Visualizer produced no output after all rounds. "
                "Check that GOOGLE_GEMINI_API_KEY is valid and config.yaml is correct."
            )
        return final_image_path

    @staticmethod
    def _apply_critic_feedback(
        styled: StyledDescription, refined_description: str
    ) -> StyledDescription:
        """
        Produce a new StyledDescription preserving style metadata from the Stylist
        but replacing the generation prompt with the Critic's corrected version.
        """
        return StyledDescription(
            base_description=styled.base_description,
            color_palette=styled.color_palette,
            shape_style=styled.shape_style,
            line_style=styled.line_style,
            typography=styled.typography,
            full_styled_prompt=refined_description,
        )
