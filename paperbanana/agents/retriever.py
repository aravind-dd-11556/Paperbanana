"""
Retriever Agent
Scores each reference image individually with a VLM for structural relevance
to the source text, then returns the top-N ranked images.

Model: qwen3-vl:235b-instruct-cloud (vision)
"""
import json
import logging
from pathlib import Path

import ollama

from ..models.prompts import RETRIEVER_SYSTEM, RETRIEVER_USER
from ..models.schemas import RetrievedReferences

logger = logging.getLogger(__name__)


class RetrieverAgent:
    def __init__(self, client: ollama.Client, model: str, top_n: int = 3):
        self.client = client
        self.model = model
        self.top_n = top_n

    def run(self, source_text: str, reference_images: list[Path]) -> RetrievedReferences:
        if not reference_images:
            logger.info("No reference images provided; skipping retrieval.")
            return RetrievedReferences(top_images=[], relevance_scores=[], reasoning=[])

        logger.info(f"Scoring {len(reference_images)} reference image(s)...")
        scored = []
        for img_path in reference_images:
            score, reason = self._score_image(source_text, img_path)
            scored.append((img_path, score, reason))
            logger.debug(f"  {img_path.name}: score={score:.2f} | {reason}")

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[: self.top_n]

        logger.info(
            f"Top {len(top)} reference(s) selected: {[t[0].name for t in top]}"
        )
        return RetrievedReferences(
            top_images=[t[0] for t in top],
            relevance_scores=[t[1] for t in top],
            reasoning=[t[2] for t in top],
        )

    def _score_image(self, source_text: str, img_path: Path) -> tuple[float, str]:
        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": RETRIEVER_SYSTEM},
                    {
                        "role": "user",
                        "content": RETRIEVER_USER.format(
                            source_text=source_text[:2000]
                        ),
                        "images": [str(img_path)],
                    },
                ],
                format="json",
                think=False,
            )
            parsed = json.loads(response.message.content)
            return float(parsed["score"]), str(parsed["reasoning"])
        except Exception as e:
            logger.warning(f"Could not score {img_path.name}: {e}. Defaulting to 0.0.")
            return 0.0, "scoring error"
