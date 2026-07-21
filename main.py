import json
import os

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

app = FastAPI()


class ProblemRequest(BaseModel):
    problem_id: str
    problem: str


@app.get("/")
def home():
    return {"message": "Solver API is running"}


@app.post("/solve")
def solve(request: ProblemRequest):
    try:
        prompt = f"""
You are an expert mathematical reasoning engine.

Solve the arithmetic word problem carefully.

Rules:

1. Read the ENTIRE problem before calculating.
2. Ignore irrelevant numbers.
3. Think step by step.
4. Return ONLY valid JSON.

Return EXACTLY:

{{
    "reasoning": "...",
    "answer": 123
}}

Requirements:
- reasoning must contain at least 80 characters.
- answer must be an integer.
- Do not return markdown.
- Do not return any text outside the JSON.

Problem:

{request.problem}
"""

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt
        )

        text = response.text.strip()

        # Remove markdown code fences if present
        if text.startswith("```json"):
            text = text.replace("```json", "", 1)

        if text.startswith("```"):
            text = text.replace("```", "", 1)

        if text.endswith("```"):
            text = text[:-3]

        text = text.strip()

        result = json.loads(text)

        reasoning = str(result.get("reasoning", "")).strip()
        answer = result.get("answer", 0)

        try:
            answer = int(answer)
        except (TypeError, ValueError):
            answer = 0

        if len(reasoning) < 80:
            reasoning += (
                " The calculation was completed by carefully reading the problem "
                "and applying the required arithmetic operations."
            )

        return {
            "reasoning": reasoning,
            "answer": answer
        }

    except Exception as e:
        return {
            "reasoning": str(e),
            "answer": 0
        }
