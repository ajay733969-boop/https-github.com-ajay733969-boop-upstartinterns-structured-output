# Task 03 — Retrieval-Augmented Answers (RAG)

**Brief:** Answer questions from your own documents instead of the model's memory.
**Due:** 18 January

## What this script does

`rag_answers.py` answers questions using only the documents in the `docs/`
folder, shows the passages it used, cites its source, and honestly says
"not in the documents" when the answer is not there.

| Requirement | Where it is in the script |
|---|---|
| Documents chunked and embedded | `chunk_text()` splits documents into 60-word chunks with 15-word overlap. `Embedder` converts each chunk into a TF-IDF embedding vector. |
| Retrieved passages shown with the answer | `retrieve()` finds the closest chunks by cosine similarity; every answer prints the retrieved passages with their scores. |
| An honest 'not in the documents' response | If the best match scores below the threshold (0.12), it replies "I don't know - that is not in the documents" instead of guessing. |
| Cites its source | Every answer sentence ends with a citation like `[internship_guide.txt #1]`. |

## How to run

```bash
python3 rag_answers.py                                  # demo questions
python3 rag_answers.py "When is the certificate issued?"  # your question
python3 rag_answers.py --chat                           # interactive mode
```

No API key or extra packages are needed. To use your own documents, drop
`.txt` or `.md` files into the `docs/` folder and run it again.

## Example

```
Question: When is the internship certificate issued?
Answer: The internship certificate is issued after successful completion of
all assigned tasks and a final review with the mentor. [internship_guide.txt #1]

Retrieved passages:
  [internship_guide.txt #1] (score 0.29) ...

Question: What is the capital of France?
I don't know - that is not in the documents.
```

## Using a real embedding model + LLM

The built-in TF-IDF embedding keeps the script dependency-free. Instructions
for swapping in a real embedding model (e.g. `sentence-transformers`) and an
LLM that answers only from the retrieved passages are at the bottom of
`rag_answers.py`. Chunking, retrieval, citations and the honesty check stay
exactly the same.

## Key idea

RAG does not make the model smarter — it makes it grounded. The answer comes
from retrieved text you can inspect, with a citation you can check, and the
system admits it when your documents do not contain the answer.
