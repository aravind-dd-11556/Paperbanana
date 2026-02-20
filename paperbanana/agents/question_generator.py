"""
Question Generator Agent
Generates NEET-style MCQ questions based on a biology diagram and its structures.

Model: qwen3-vl:235b-instruct-cloud (strong reasoning)
"""
import json
import logging

import ollama

from ..models.prompts import QUESTION_GENERATOR_SYSTEM, QUESTION_GENERATOR_USER
from ..models.schemas import MCQOption, MCQQuestion

logger = logging.getLogger(__name__)


class QuestionGeneratorAgent:
    def __init__(self, client: ollama.Client, model: str, num_questions: int = 5):
        self.client = client
        self.model = model
        self.num_questions = num_questions

    def run(
        self,
        original_question: str,
        structures: list[str],
        biological_context: str,
    ) -> tuple[str, list[MCQQuestion]]:
        """
        Returns (topic, list_of_MCQQuestion).
        """
        logger.info(f"Generating {self.num_questions} NEET MCQ questions...")

        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": QUESTION_GENERATOR_SYSTEM},
                {
                    "role": "user",
                    "content": QUESTION_GENERATOR_USER.format(
                        original_question=original_question,
                        structures=", ".join(structures),
                        biological_context=biological_context,
                        num_questions=self.num_questions,
                    ),
                },
            ],
            format="json",
            think=False,
        )

        try:
            parsed = json.loads(response.message.content)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"QuestionGenerator returned invalid JSON: {e}\n"
                f"Raw: {response.message.content[:500]}"
            )

        topic = parsed.get("topic", "Biology Diagram")
        questions = []
        for q in parsed.get("questions", []):
            try:
                opts = q["options"]
                questions.append(
                    MCQQuestion(
                        question_number=q.get("question_number", len(questions) + 1),
                        question=q["question"],
                        options=MCQOption(
                            A=opts["A"], B=opts["B"], C=opts["C"], D=opts["D"]
                        ),
                        correct_answer=q["correct_answer"],
                        explanation=q.get("explanation", ""),
                        difficulty=q.get("difficulty", "medium"),
                        ncert_reference=q.get("ncert_reference", ""),
                    )
                )
            except KeyError as e:
                logger.warning("Skipping malformed question (missing key %s): %s", e, q)

        logger.info(f"Generated {len(questions)} MCQ question(s) | Topic: {topic}")
        return topic, questions
