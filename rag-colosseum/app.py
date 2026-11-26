import os
import re
import json
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastembed import TextEmbedding

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
KB_PATH = os.getenv("KNOWLEDGE_BASE_PATH", "knowledge_base.json")
ABSTAIN_THRESHOLD = float(os.getenv("ABSTAIN_THRESHOLD", "0.30"))

app = FastAPI(title="RAG Colosseum API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_model: TextEmbedding | None = None
passages: list[str] = []
passage_vectors: np.ndarray | None = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=10)


class QueryResponse(BaseModel):
    answer: str | None
    sources: list[int]
    scores: list[float]
    confidence: float


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "how", "what", "when", "where", "which", "who",
    "why", "can", "could", "would", "should", "will", "to", "of", "in",
    "on", "at", "for", "from", "by", "with", "and", "or", "as", "about",
    "it", "its", "this", "that", "these", "those", "their", "they", "them",
    "than", "into", "using", "use", "used", "explain", "describe", "tell",
    "me", "please"
}


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        return vector
    return vector / norm


def terms(text: str) -> set[str]:
    return {
        token.lower()
        for token in re.findall(r"[a-zA-Z0-9]+", text)
        if len(token) > 1 and token.lower() not in STOPWORDS
    }


def extract_answer(question: str, retrieved: list[tuple[int, float]]) -> str | None:
    """Extract source sentences; never invent facts absent from the KB."""
    q_terms = terms(question)
    candidates: list[tuple[float, str]] = []

    for passage_id, similarity in retrieved:
        sentences = re.split(r"(?<=[.!?])\s+", passages[passage_id].strip())
        for sentence in sentences:
            s_terms = terms(sentence)
            if not s_terms:
                continue
            overlap = len(q_terms & s_terms)
            if overlap == 0:
                continue
            lexical = overlap / max(1, len(q_terms))
            score = 0.65 * lexical + 0.35 * max(0.0, similarity)
            candidates.append((score, sentence.strip()))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen: list[str] = []
    for _, sentence in candidates:
        if sentence not in chosen:
            chosen.append(sentence)
        if len(chosen) == 2:
            break
    return " ".join(chosen)


@app.on_event("startup")
def load_retriever() -> None:
    global embedding_model, passages, passage_vectors

    if not os.path.exists(KB_PATH):
        raise RuntimeError(f"Knowledge base not found: {KB_PATH}")

    with open(KB_PATH, "r", encoding="utf-8") as file:
        data: Any = json.load(file)

    if not isinstance(data, list) or not data or not all(isinstance(x, str) for x in data):
        raise RuntimeError("knowledge_base.json must be a non-empty list of strings.")

    passages = data
    embedding_model = TextEmbedding(model_name=MODEL_NAME)
    vectors = list(embedding_model.embed(passages))
    passage_vectors = np.vstack([normalize(v) for v in vectors]).astype(np.float32)


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "service": "RAG Colosseum API"}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready" if embedding_model is not None and passage_vectors is not None else "loading",
        "passages": len(passages),
        "model": MODEL_NAME,
    }


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    if embedding_model is None or passage_vectors is None:
        raise HTTPException(status_code=503, detail="Retriever is still loading.")

    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    query_vector = normalize(next(embedding_model.query_embed(question)))
    similarities = passage_vectors @ query_vector
    k = min(request.top_k, len(passages))
    best_indices = np.argsort(similarities)[::-1][:k]

    retrieved = [
        (int(pid), float(similarities[pid]))
        for pid in best_indices
    ]
    sources = [pid for pid, _ in retrieved]
    scores = [round(max(0.0, min(1.0, score)), 4) for _, score in retrieved]
    top_similarity = scores[0] if scores else 0.0

    answer = extract_answer(question, retrieved)

    # Initial threshold only; calibrate using the official probe questions.
    if top_similarity < ABSTAIN_THRESHOLD or answer is None:
        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=round(max(0.0, min(1.0, top_similarity)), 4),
        )

    confidence = min(0.99, max(0.0, (top_similarity - 0.15) / 0.65))
    return QueryResponse(
        answer=answer,
        sources=sources,
        scores=scores,
        confidence=round(confidence, 4),
    )
