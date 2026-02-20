"""
Stylist Agent
Analyzes the full reference image collection to synthesize aesthetic guidelines,
then augments the Planner's diagram description with visual style directives.

Model: qwen3-vl:235b-instruct-cloud (vision)
"""
import json
import logging
from pathlib import Path

import ollama

from ..models.prompts import (
    STYLIST_NO_REFERENCE,
    STYLIST_REFERENCE_SECTION,
    STYLIST_SYSTEM,
    STYLIST_USER,
)
from ..models.schemas import DiagramDescription, StyledDescription

logger = logging.getLogger(__name__)

MAX_STYLE_IMAGES = 10


class StylistAgent:
    def __init__(self, client: ollama.Client, model: str):
        self.client = client
        self.model = model

    def run(
        self,
        description: DiagramDescription,
        all_reference_images: list[Path],
    ) -> StyledDescription:
        images = all_reference_images[:MAX_STYLE_IMAGES]
        if len(all_reference_images) > MAX_STYLE_IMAGES:
            logger.warning(
                f"Truncating style references from {len(all_reference_images)} "
                f"to {MAX_STYLE_IMAGES}."
            )
        logger.info(f"Synthesizing style from {len(images)} reference image(s)...")

        if images:
            ref_section = STYLIST_REFERENCE_SECTION.format(n=len(images))
        else:
            ref_section = STYLIST_NO_REFERENCE

        user_message: dict = {
            "role": "user",
            "content": STYLIST_USER.format(
                reference_section=ref_section,
                diagram_description=description.raw_description,
            ),
        }
        if images:
            user_message["images"] = [str(p) for p in images]

        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": STYLIST_SYSTEM},
                user_message,
            ],
            format="json",
            think=False,
        )

        try:
            parsed = json.loads(response.message.content)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Stylist returned invalid JSON: {e}\n"
                f"Raw: {response.message.content[:500]}"
            )

        result = StyledDescription(
            base_description=description,
            color_palette=parsed.get(
                "color_palette", ["#3B82F6", "#E5E7EB", "#1F2937"]
            ),
            shape_style=parsed.get("shape_style", "rounded rectangles"),
            line_style=parsed.get(
                "line_style", "solid arrows with filled arrowheads"
            ),
            typography=parsed.get("typography", "sans-serif, 11pt, dark labels"),
            full_styled_prompt=parsed["full_styled_prompt"],
        )
        logger.info(f"Style synthesized | Palette: {result.color_palette}")
        return result
