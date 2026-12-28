"""
UpStartInterns - Task 02: Structured Output
--------------------------------------------
Goal: make a model return JSON that code can rely on.

The script does four things:
1. SCHEMA      - defines exactly what the output must look like.
2. VALIDATION  - rejects any output that does not match the schema.
3. RETRY/REPAIR- if the output is bad, it cleans it up, or asks the
                 model again with the error message, up to 3 times.
4. FALLBACK    - if it still fails, it returns a safe, valid object
                 flagged for human review. The caller NEVER receives
                 invalid or untyped data.

Run it:  python3 structured_output.py
No API key is needed for the demo: a mock model simulates real model
behaviour, including one bad reply, so you can see validation and
repair working. To use a real model, replace call_model() with an
API call (an example is at the bottom of this file).
"""

import json
import re
from dataclasses import dataclass, asdict
from datetime import datetime

# ------------------------------------------------------------------
# 1. THE SCHEMA - the contract the model's output must match
# ------------------------------------------------------------------
SCHEMA = {
    "type": "object",
    "additionalProperties": False,          # no extra fields allowed
    "required": ["title", "summary", "priority", "due_date", "tags", "needs_review"],
    "properties": {
        "title":        {"type": "string", "minLength": 1},
        "summary":      {"type": "string", "minLength": 1},
        "priority":     {"type": "string", "enum": ["low", "medium", "high"]},
        "due_date":     {"type": ["string", "null"], "format": "date (YYYY-MM-DD)"},
        "tags":         {"type": "array", "items": {"type": "string"}},
        "needs_review": {"type": "boolean"},
    },
}

# Typed result: callers get this object, never raw text.
@dataclass
class Task:
    title: str
    summary: str
    priority: str            # "low" | "medium" | "high"
    due_date: str | None     # "YYYY-MM-DD" or None
    tags: list[str]
    needs_review: bool

# ------------------------------------------------------------------
# 2. VALIDATION - rejects bad output with a clear reason
# ------------------------------------------------------------------
class ValidationError(Exception):
    pass

def validate(data) -> Task:
    """Return a typed Task, or raise ValidationError explaining why not."""
    if not isinstance(data, dict):
        raise ValidationError(f"Output is not a JSON object (got {type(data).__name__}).")

    required = set(SCHEMA["required"])
    keys = set(data.keys())
    if keys != required:
        missing = required - keys
        extra = keys - required
        problems = []
        if missing: problems.append(f"missing fields: {sorted(missing)}")
        if extra:   problems.append(f"unexpected fields: {sorted(extra)}")
        raise ValidationError("; ".join(problems))

    if not isinstance(data["title"], str) or not data["title"].strip():
        raise ValidationError("'title' must be a non-empty string.")
    if not isinstance(data["summary"], str) or not data["summary"].strip():
        raise ValidationError("'summary' must be a non-empty string.")
    if data["priority"] not in ("low", "medium", "high"):
        raise ValidationError(f"'priority' must be low/medium/high, got {data['priority']!r}.")
    if data["due_date"] is not None:
        if not isinstance(data["due_date"], str):
            raise ValidationError("'due_date' must be a string or null.")
        try:
            datetime.strptime(data["due_date"], "%Y-%m-%d")
        except ValueError:
            raise ValidationError(f"'due_date' must be YYYY-MM-DD, got {data['due_date']!r}.")
    if not isinstance(data["tags"], list) or not all(isinstance(t, str) for t in data["tags"]):
        raise ValidationError("'tags' must be a list of strings.")
    if not isinstance(data["needs_review"], bool):
        raise ValidationError("'needs_review' must be true or false.")

    return Task(**data)

# ------------------------------------------------------------------
# 3. REPAIR - fix common model mistakes before giving up
# ------------------------------------------------------------------
def repair(raw: str) -> str:
    """Strip code fences and surrounding chatter; keep only the JSON object."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)   # opening ```json
    text = re.sub(r"\s*```$", "", text)             # closing ```
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]                  # drop text before/after JSON
    return text

# ------------------------------------------------------------------
# The prompt: schema is given to the model up front
# ------------------------------------------------------------------
def build_prompt(text: str, error: str | None = None) -> str:
    prompt = (
        "Extract task information from the text below.\n"
        "Reply with ONLY a JSON object matching this schema exactly.\n"
        "No explanations, no markdown, no extra fields.\n\n"
        f"Schema:\n{json.dumps(SCHEMA, indent=2)}\n\n"
        f"Text: {text}"
    )
    if error:  # retry: tell the model exactly what was wrong
        prompt += (
            f"\n\nYour previous reply was rejected: {error}\n"
            "Fix that problem and reply with only the corrected JSON object."
        )
    return prompt

# ------------------------------------------------------------------
# The model call (mock for the demo - swap in a real API below)
# ------------------------------------------------------------------
_attempt = {"count": 0}

def call_model(prompt: str) -> str:
    """
    Mock model. First reply is deliberately bad (wrapped in markdown,
    wrong priority value, missing a field) to prove validation works.
    The retry reply is valid.
    """
    _attempt["count"] += 1
    if _attempt["count"] == 1:
        return """Sure! Here is the task:
```json
{"title": "Submit prompt engineering document",
 "summary": "Upload the document and submit the link",
 "priority": "urgent",
 "due_date": "06-01-2027",
 "tags": ["internship", "submission"]}
```"""
    return json.dumps({
        "title": "Submit prompt engineering document",
        "summary": "Upload the document to Drive and submit the link on UpStartInterns.",
        "priority": "high",
        "due_date": "2027-01-06",
        "tags": ["internship", "submission"],
        "needs_review": False,
    })

# ------------------------------------------------------------------
# 4. MAIN FLOW - validate, repair, retry, and always return valid data
# ------------------------------------------------------------------
def extract_task(text: str, max_attempts: int = 3) -> Task:
    error = None
    for attempt in range(1, max_attempts + 1):
        raw = call_model(build_prompt(text, error))
        try:
            data = json.loads(repair(raw))   # repair, then parse
            task = validate(data)            # then validate strictly
            print(f"  Attempt {attempt}: valid output accepted.")
            return task
        except (json.JSONDecodeError, ValidationError) as e:
            error = str(e)
            print(f"  Attempt {attempt}: REJECTED - {error}")
            # loop again: the error is sent back to the model to fix

    # Fallback: never crash, never return invalid data.
    print("  All attempts failed - returning safe fallback for human review.")
    return Task(
        title="Untitled task",
        summary=text[:200],
        priority="medium",
        due_date=None,
        tags=[],
        needs_review=True,
    )

if __name__ == "__main__":
    print("Input: 'Submit the prompt engineering document link before 6 Jan, it is urgent'")
    task = extract_task("Submit the prompt engineering document link before 6 Jan, it is urgent")
    print("\nFinal typed result:")
    print(json.dumps(asdict(task), indent=2))
    print(f"\nType check: title={type(task.title).__name__}, "
          f"priority={type(task.priority).__name__}, "
          f"tags={type(task.tags).__name__}, "
          f"needs_review={type(task.needs_review).__name__}")

# ------------------------------------------------------------------
# Using a REAL model instead of the mock:
# Replace call_model() with an API call, for example with OpenAI:
#
#   import os
#   from openai import OpenAI
#   client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
#
#   def call_model(prompt: str) -> str:
#       response = client.chat.completions.create(
#           model="gpt-4o-mini",
#           messages=[{"role": "user", "content": prompt}],
#           response_format={"type": "json_object"},  # JSON mode
#           temperature=0,                            # less randomness
#       )
#       return response.choices[0].message.content
#
# Everything else - schema, validation, repair, retry, fallback -
# stays exactly the same. That is the point: never trust the model,
# always validate.
# ------------------------------------------------------------------
