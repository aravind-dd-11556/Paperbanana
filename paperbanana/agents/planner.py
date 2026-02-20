"""
Planner Agent
The cognitive core of the pipeline. Converts source methodology text and
retrieved reference images into a structured diagram description.

Model: qwen3-vl:235b-instruct-cloud (vision + strongest reasoning)
"""
import json
import logging
from pathlib import Path

import ollama

from ..models.prompts import (
    PLANNER_NO_REFERENCE_SECTION,
    PLANNER_REFERENCE_SECTION,
    PLANNER_SYSTEM,
    PLANNER_USER,
)
from ..models.schemas import DiagramDescription

logger = logging.getLogger(__name__)


class PlannerAgent:
    def __init__(self, client: ollama.Client, model: str):
        self.client = client
        self.model = model

    def run(
        self, source_text: str, reference_images: list[Path]
    ) -> DiagramDescription:
        logger.info(
            f"Planning diagram with {len(reference_images)} reference(s)..."
        )

        ref_section = (
            PLANNER_REFERENCE_SECTION.format(n=len(reference_images))
            if reference_images
            else PLANNER_NO_REFERENCE_SECTION
        )

        user_message: dict = {
            "role": "user",
            "content": PLANNER_USER.format(
                source_text=source_text, reference_section=ref_section
            ),
        }
        if reference_images:
            user_message["images"] = [str(p) for p in reference_images]

        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM},
                user_message,
            ],
            format="json",
            think=False,
        )

        try:
            parsed = json.loads(response.message.content)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Planner returned invalid JSON: {e}\n"
                f"Raw: {response.message.content[:500]}"
            )

        result = DiagramDescription(
            raw_description=parsed["raw_description"],
            nodes=parsed.get("nodes", []),
            connections=parsed.get("connections", []),
            layout_hint=parsed.get("layout_hint", "left-to-right"),
            diagram_type=parsed.get("diagram_type", "methodology"),
            reference_images_used=reference_images,
        )
        logger.info(
            f"Diagram type: {result.diagram_type} | "
            f"Nodes: {len(result.nodes)} | "
            f"Connections: {len(result.connections)}"
        )
        return result
