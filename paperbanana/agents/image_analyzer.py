"""
Image Analyzer Agent
Takes an uploaded image and produces a detailed textual representation
of its layout, structure, visual elements, colors, text, and spatial
relationships using a vision LLM.

Model: qwen3-vl:235b-instruct-cloud (vision)
"""
import json
import logging
from pathlib import Path

import ollama

from ..models.prompts import IMAGE_ANALYZER_SYSTEM, IMAGE_ANALYZER_USER
from ..models.schemas import ImageAnalysis

logger = logging.getLogger(__name__)


class ImageAnalyzerAgent:
    def __init__(self, client: ollama.Client, model: str):
        self.client = client
        self.model = model

    def run(self, image_path: Path) -> ImageAnalysis:
        """Analyze an image and return a structured textual representation."""
        logger.info(f"Analyzing image: {image_path}")

        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": IMAGE_ANALYZER_SYSTEM},
                {
                    "role": "user",
                    "content": IMAGE_ANALYZER_USER,
                    "images": [str(image_path)],
                },
            ],
            format="json",
            think=False,
        )

        try:
            parsed = json.loads(response.message.content)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Image analysis returned invalid JSON: {e}\n"
                f"Raw response: {response.message.content[:500]}"
            ) from e

        analysis = ImageAnalysis(
            diagram_type=parsed.get("diagram_type", "unknown"),
            title=parsed.get("title", ""),
            layout=parsed.get("layout", "unknown"),
            elements=parsed.get("elements", []),
            connections=parsed.get("connections", []),
            text_content=parsed.get("text_content", []),
            color_palette=parsed.get("color_palette", []),
            spatial_description=parsed.get("spatial_description", ""),
            full_textual_representation=parsed.get("full_textual_representation", ""),
        )

        logger.info(
            f"Analysis complete | Type: {analysis.diagram_type} | "
            f"Elements: {len(analysis.elements)} | "
            f"Connections: {len(analysis.connections)}"
        )
        return analysis
