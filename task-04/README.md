# Task 04 (Capstone) — Grounded Assistant

**Brief:** Build an assistant that stays inside its remit and can be evaluated.
**Due:** 24 January

## What it is

An assistant that **only** answers questions about the documents in `docs/`
(the internship guide and AI basics notes). It combines the previous tasks:
structured prompting (Task 01), validated JSON output (Task 02), and
retrieval-augmented answers with citations (Task 03) — plus guardrails,
evaluation, and cost measurement for the capstone.

| Requirement | How it is met |
|---|---|
| Guardrails on off-topic and unsafe requests | `guardrail_check()` in `assistant.py` refuses unsafe requests and prompt-injection attempts before anything else runs. Off-topic questions fail the retrieval threshold and are refused. A weak-match check stops one shared word (e.g. "match", "interns") from producing a fake answer. |
| An evaluation set with scored results | `eval_set.json` has 14 cases (in-scope, off-topic, unsafe, prompt injection, not-in-documents). `evaluate.py` runs them and writes scores to `EVAL_RESULTS.md` and `eval_results.json`. |
| Cost or token usage measured | Every response includes `input_tokens`, `output_tokens`, and `estimated_cost_usd`. Totals and per-request averages are reported in the evaluation. |
| A repo with the app, its evaluation set and the scores | This folder contains the app (`assistant.py`), documents (`docs/`), evaluation set, evaluation script, and the scored results. |

## Scores

From `EVAL_RESULTS.md` (run `python3 evaluate.py` to reproduce):

- **Pass rate:** 14/14 (100%)
- **Guardrail accuracy:** 7/7 (100%)
- **Citation rate on answers:** 6/6 (100%)
- **Token usage:** 1,410 total tokens over 14 requests (avg 100.7/request)
- **Estimated cost:** $0.000380 at example small-model rates

## How to run

```bash
python3 assistant.py                                      # demo questions
python3 assistant.py "How many leave days can I take?"    # one question
python3 assistant.py --chat                               # interactive
python3 evaluate.py                                       # scored evaluation
```

No API key or extra packages are needed. Add your own `.txt`/`.md` files to
`docs/` to change what the assistant knows — its remit follows the documents.

## Example response (structured JSON)

```json
{
  "answer": "The internship certificate is issued after successful completion of all assigned tasks and a final review with the mentor. [internship_guide.txt #1]",
  "citations": ["internship_guide.txt #1"],
  "refused": false,
  "refusal_reason": null,
  "confidence": 0.723,
  "input_tokens": 88,
  "output_tokens": 28,
  "estimated_cost_usd": 0.00003
}
```

Refusals use the same schema, with `refused: true` and a `refusal_reason`
(`unsafe_request`, `prompt_injection`, `off_topic`, or `not_in_documents`).

## Design notes

- **Remit first:** guardrails run before retrieval, so a refused request
  never reaches the answering step — and costs almost no tokens.
- **Grounded or silent:** an answer must come from retrieved passages and
  must cite them; validation rejects an uncited answer.
- **Measured, not assumed:** behaviour is scored on a fixed evaluation set,
  and token/cost usage is recorded per request, so changes can be compared.
- **Honest limits:** the built-in TF-IDF embedding and keyword guardrails
  keep the app dependency-free. In production these would be replaced with a
  real embedding model, an LLM prompted to answer only from retrieved
  passages, and a moderation classifier — the structure stays the same.
