"""
Visualizer Agent
Two modes:
  - methodology diagrams: calls Google Imagen API with the styled prompt
  - statistical plots:    calls Ollama (qwen3-coder) to generate Matplotlib code,
                          then executes it in a subprocess

Models: Google Imagen imagen-4.0-generate-001 / qwen3-coder:480b-cloud
"""
import logging
from pathlib import Path

import ollama
from google import genai
from google.genai import types

from ..models.prompts import VISUALIZER_CODE_SYSTEM, VISUALIZER_CODE_USER
from ..models.schemas import StyledDescription, VisualizerOutput
from ..utils.code_executor import execute_matplotlib_code
from ..utils.image_utils import save_image_bytes

logger = logging.getLogger(__name__)


class VisualizerAgent:
    def __init__(
        self,
        ollama_client: ollama.Client,
        google_client: genai.Client,
        coder_model: str,
        imagen_model: str,
        aspect_ratio: str = "16:9",
    ):
        self.ollama_client = ollama_client
        self.google_client = google_client
        self.coder_model = coder_model
        self.imagen_model = imagen_model
        self.aspect_ratio = aspect_ratio

    def run(
        self,
        styled: StyledDescription,
        output_path: Path,
        round_number: int = 1,
    ) -> VisualizerOutput:
        dtype = styled.base_description.diagram_type
        logger.info(f"Visualizing (round {round_number}, type={dtype})...")

        if dtype == "statistical":
            image_path = self._generate_statistical(styled, output_path)
        else:
            image_path = self._generate_methodology(styled, output_path)

        logger.info(f"Image saved: {image_path}")
        return VisualizerOutput(
            image_path=image_path,
            diagram_type=dtype,
            generation_round=round_number,
        )

    def _generate_methodology(
        self, styled: StyledDescription, output_path: Path
    ) -> Path:
        response = self.google_client.models.generate_images(
            model=self.imagen_model,
            prompt=styled.full_styled_prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio=self.aspect_ratio,
            ),
        )
        if not response.generated_images:
            raise RuntimeError(
                "Imagen API returned no images. "
                "The prompt may have triggered the safety filter. "
                "Try simplifying the styled prompt."
            )
        image_bytes = response.generated_images[0].image.image_bytes
        return save_image_bytes(image_bytes, output_path)

    def _generate_statistical(
        self, styled: StyledDescription, output_path: Path
    ) -> Path:
        response = self.ollama_client.chat(
            model=self.coder_model,
            messages=[
                {"role": "system", "content": VISUALIZER_CODE_SYSTEM},
                {
                    "role": "user",
                    "content": VISUALIZER_CODE_USER.format(
                        styled_description=styled.full_styled_prompt
                    ),
                },
            ],
            think=False,
        )
        code = response.message.content.strip()
        # Strip markdown code fences if present
        if code.startswith("```"):
            lines = code.split("\n")
            start = 1
            if lines[1].strip().lower() in ("python", ""):
                start = 2
            end = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
            code = "\n".join(lines[start:end])

        logger.debug(f"Generated matplotlib code preview:\n{code[:200]}...")
        return execute_matplotlib_code(code, output_path)
