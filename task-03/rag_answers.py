"""
UpStartInterns - Task 03: Retrieval-Augmented Answers (RAG)
------------------------------------------------------------
Goal: answer questions from your own documents instead of the
model's memory, and cite the source.

Pipeline:
1. CHUNK     - documents in docs/ are split into overlapping chunks.
2. EMBED     - each chunk is converted into an embedding vector.
               (A small TF-IDF embedding is built in, so the script
               runs anywhere with no API key. Swap in a real
               embedding model - example at the bottom.)
3. RETRIEVE  - the question is embedded and the closest chunks are
               found by cosine similarity.
4. ANSWER    - the answer is built only from the retrieved passages,
               and the passages are shown with citations.
5. HONESTY   - if nothing retrieved is relevant enough, it says
               "not in the documents" instead of guessing.

Run the demo:        python3 rag_answers.py
Ask your own:        python3 rag_answers.py "When is the certificate issued?"
Interactive mode:    python3 rag_answers.py --chat
Add your documents:  drop .txt or .md files into the docs/ folder.
"""

import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass

DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
CHUNK_WORDS = 60        # words per chunk
CHUNK_OVERLAP = 15      # overlapping words between chunks
TOP_K = 3               # passages to retrieve
MIN_SCORE = 0.12        # below this, answer "not in the documents"

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "when", "where",
    "who", "how", "why", "do", "does", "did", "in", "on", "of", "to",
    "for", "and", "or", "it", "this", "that", "i", "you", "we", "they",
    "me", "my", "your", "can", "should", "will", "be", "with", "as", "at",
}

# ------------------------------------------------------------------
# 1. CHUNKING
# ------------------------------------------------------------------
@dataclass
class Chunk:
    source: str       # file name, used for citations
    index: int        # chunk number inside that file
    text: str
    embedding: dict = None

def chunk_text(text: str) -> list[str]:
    words = text.split()
    if len(words) <= CHUNK_WORDS:
        return [" ".join(words)] if words else []
    chunks, step = [], CHUNK_WORDS - CHUNK_OVERLAP
    for start in range(0, len(words), step):
        piece = words[start:start + CHUNK_WORDS]
        if piece:
            chunks.append(" ".join(piece))
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks

def load_documents(docs_dir: str = DOCS_DIR) -> list[Chunk]:
    chunks = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.lower().endswith((".txt", ".md")):
            continue
        with open(os.path.join(docs_dir, name), encoding="utf-8") as f:
            text = f.read()
        for i, piece in enumerate(chunk_text(text)):
            chunks.append(Chunk(source=name, index=i, text=piece))
    return chunks

# ------------------------------------------------------------------
# 2. EMBEDDING (TF-IDF vectors - real embeddings can replace this)
# ------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in STOPWORDS and len(w) > 2]

class Embedder:
    """Turns text into a normalised TF-IDF embedding vector."""
    def __init__(self, chunks: list[Chunk]):
        doc_freq = Counter()
        for chunk in chunks:
            for word in set(tokenize(chunk.text)):
                doc_freq[word] += 1
        n = max(len(chunks), 1)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1
                    for w, c in doc_freq.items()}

    def embed(self, text: str) -> dict:
        counts = Counter(tokenize(text))
        vector = {w: (1 + math.log(c)) * self.idf.get(w, 1.0)
                  for w, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {w: v / norm for w, v in vector.items()}

def cosine(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(w, 0.0) for w, v in a.items())

# ------------------------------------------------------------------
# 3. RETRIEVAL
# ------------------------------------------------------------------
@dataclass
class Passage:
    chunk: Chunk
    score: float

def retrieve(question: str, chunks: list[Chunk],
             embedder: Embedder, top_k: int = TOP_K) -> list[Passage]:
    q_vector = embedder.embed(question)
    scored = [Passage(chunk=c, score=cosine(q_vector, c.embedding))
              for c in chunks]
    scored.sort(key=lambda p: p.score, reverse=True)
    return scored[:top_k]

# ------------------------------------------------------------------
# 4. ANSWERING - only from retrieved passages, with citations
# ------------------------------------------------------------------
def best_sentences(question: str, passages: list[Passage],
                   max_sentences: int = 2) -> list[tuple[str, Passage]]:
    """Pick the sentences from the passages that best match the question."""
    q_words = set(tokenize(question))
    candidates = []
    for passage in passages:
        for sentence in re.split(r"(?<=[.!?])\s+", passage.chunk.text):
            overlap = len(q_words & set(tokenize(sentence)))
            if overlap:
                candidates.append((overlap, sentence.strip(), passage))
    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen, seen = [], set()
    for _, sentence, passage in candidates:
        if sentence not in seen:
            chosen.append((sentence, passage))
            seen.add(sentence)
        if len(chosen) >= max_sentences:
            break
    return chosen

def answer(question: str, chunks: list[Chunk], embedder: Embedder) -> str:
    passages = retrieve(question, chunks, embedder)
    relevant = [p for p in passages if p.score >= MIN_SCORE]

    # 5. HONESTY: nothing relevant -> say so, never guess.
    if not relevant:
        return ("I don't know - that is not in the documents.\n"
                f"(Best match score was {passages[0].score:.2f}, "
                f"below the {MIN_SCORE} threshold.)")

    lines = []
    sentences = best_sentences(question, relevant)
    if sentences:
        answer_text = " ".join(
            f"{sentence} [{p.chunk.source} #{p.chunk.index}]"
            for sentence, p in sentences)
    else:
        top = relevant[0]
        answer_text = f"{top.chunk.text} [{top.chunk.source} #{top.chunk.index}]"
    lines.append(f"Answer: {answer_text}")
    lines.append("\nRetrieved passages:")
    for p in relevant:
        lines.append(f"  [{p.chunk.source} #{p.chunk.index}] "
                     f"(score {p.score:.2f}) {p.chunk.text}")
    return "\n".join(lines)

# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def build_index():
    chunks = load_documents()
    if not chunks:
        raise SystemExit(f"No .txt/.md documents found in {DOCS_DIR}")
    embedder = Embedder(chunks)
    for chunk in chunks:
        chunk.embedding = embedder.embed(chunk.text)
    sources = sorted({c.source for c in chunks})
    print(f"Indexed {len(chunks)} chunks from {len(sources)} documents: "
          f"{', '.join(sources)}\n")
    return chunks, embedder

if __name__ == "__main__":
    chunks, embedder = build_index()

    if len(sys.argv) > 1 and sys.argv[1] == "--chat":
        print("Ask questions about your documents. Type 'quit' to exit.\n")
        while True:
            question = input("Question: ").strip()
            if question.lower() in ("quit", "exit", ""):
                break
            print(answer(question, chunks, embedder), "\n")

    elif len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(f"Question: {question}")
        print(answer(question, chunks, embedder))

    else:
        demo_questions = [
            "When is the internship certificate issued?",
            "What is retrieval-augmented generation?",
            "How many leave days can an intern take?",
            "What is the capital of France?",   # not in the documents
        ]
        for question in demo_questions:
            print(f"Question: {question}")
            print(answer(question, chunks, embedder))
            print("-" * 70)

# ------------------------------------------------------------------
# Using a REAL embedding model + LLM instead:
# Replace Embedder.embed() with an API/model call, for example:
#
#   from sentence_transformers import SentenceTransformer
#   model = SentenceTransformer("all-MiniLM-L6-v2")
#   vector = model.encode(text)          # dense embedding
#
# And replace best_sentences() with an LLM prompted like:
#   "Answer using ONLY the passages below. Cite the source like
#    [file #chunk]. If the answer is not in the passages, reply:
#    'That is not in the documents.'"
#
# Chunking, retrieval, citations and the honesty check stay the same.
# ------------------------------------------------------------------
