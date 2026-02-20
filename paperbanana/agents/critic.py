"""
Critic Agent
Examines the generated image against the source methodology text.
Identifies misalignments (especially connectivity errors) and produces
a refined description for the next Visualizer round.

Model: qwen3-vl:235b-instruct-cloud (vision)
"""
import json
import logging
from pathlib import Path

import ollama

from ..models.prompts import CRITIC_SYSTEM, CRITIC_USER
from ..models.schemas import CriticFeedback, StyledDescription

logger = logging.getLogger(__name__)


class CriticAgent:
    def __init__(
        self, client: ollama.Client, model: str, max_rounds: int = 3
    ):
        self.client = client
        self.model = model
        self.max_rounds = max_rounds

    def run(
        self,
        source_text: str,
        styled: StyledDescription,
        image_path: Path,
        round_number: int,
    ) -> CriticFeedback:
        logger.info(f"Critic reviewing round {round_number}/{self.max_rounds}...")

        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": CRITIC_SYSTEM},
                {
                    "role": "user",
                    "content": CRITIC_USER.format(
                        source_text=source_text[:2000],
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
            parsed = json.loads(response.message.content)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Critic returned invalid JSON: {e}\n"
                f"Raw: {response.message.content[:500]}"
            )

        feedback = CriticFeedback(
            is_acceptable=bool(parsed["is_acceptable"]),
            misalignments=parsed.get("misalignments", []),
            connectivity_errors=parsed.get("connectivity_errors", []),
            refined_description=parsed.get("refined_description", ""),
            round_number=round_number,
        )

        if feedback.is_acceptable:
            logger.info(f"Critic APPROVED on round {round_number}.")
        else:
            logger.info(
                f"Critic REJECTED. Issues ({len(feedback.misalignments)}): "
                f"{feedback.misalignments[:2]}"
            )
        return feedback
