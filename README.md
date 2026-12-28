# Task 02 — Structured Output

**Brief:** Make a model return JSON your code can rely on.
**Due:** 12 January

## What this script does

`structured_output.py` extracts task information from plain text and always
returns valid, typed data — never raw model text.

| Requirement | Where it is in the script |
|---|---|
| A schema the output must match | `SCHEMA` — title, summary, priority (low/medium/high), due_date (YYYY-MM-DD or null), tags (list of strings), needs_review (boolean). No extra fields allowed. |
| Validation that rejects bad output | `validate()` — checks fields, types, allowed values and date format, and raises `ValidationError` with a clear reason. |
| A retry or repair path when it fails | `repair()` strips markdown fences and chatter around the JSON. If validation still fails, the error is sent back to the model and it retries, up to 3 attempts. |
| Always returns valid, typed data | Returns a typed `Task` dataclass. If all attempts fail, it returns a safe fallback object with `needs_review: true` instead of crashing. |

## How to run

```bash
python3 structured_output.py
```

No API key or extra packages are needed for the demo. A mock model simulates
real model behaviour — its first reply is deliberately bad (markdown wrapping,
`"priority": "urgent"`, a missing field, a wrong date format) so you can watch
validation reject it and the retry succeed.

Expected output:

```
Input: 'Submit the prompt engineering document link before 6 Jan, it is urgent'
  Attempt 1: REJECTED - missing fields: ['needs_review']
  Attempt 2: valid output accepted.

Final typed result:
{
  "title": "Submit prompt engineering document",
  "summary": "Upload the document to Drive and submit the link on UpStartInterns.",
  "priority": "high",
  "due_date": "2027-01-06",
  "tags": ["internship", "submission"],
  "needs_review": false
}
```

## Using a real model

Replace `call_model()` with an API call — an OpenAI example using JSON mode
and `temperature=0` is included at the bottom of the script. The schema,
validation, repair, retry and fallback stay exactly the same.

## Key idea

Never trust the model's output. Give it a schema, validate everything,
repair what you safely can, retry with the error message, and fall back to a
safe typed object. That is what makes JSON from a model reliable enough for
real code.
