import json
import math
import os
import re
import threading
from collections import Counter
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
KB_PATH = os.getenv("KNOWLEDGE_BASE_PATH", "knowledge_base.json")

# The challenge requires confidence > 0.6 when answering and < 0.4 when abstaining.
# These values are decision scores, not statistically calibrated probabilities.
ANSWER_CONFIDENCE_MIN = 0.62
ABSTAIN_CONFIDENCE_MAX = 0.39

app = FastAPI(title="RAG Colosseum API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_model: Any = None
passages: list[str] = []
passage_vectors: np.ndarray | None = None
passage_terms: list[set[str]] = []
passage_counts: list[Counter[str]] = []
passage_lengths: list[int] = []

sentence_texts: list[str] = []
sentence_passage_ids: list[int] = []
sentence_vectors: np.ndarray | None = None
sentence_terms: list[set[str]] = []

# FastEmbed's inference object is shared by all requests. Serialize only model
# inference; vector scoring and answer selection remain concurrent.
embedding_lock = threading.Lock()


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
    "than", "into", "using", "use", "used", "please", "me", "between",
    "difference", "different", "differences", "compare", "comparison", "versus",
    "vs", "explain", "describe", "tell", "give", "briefly", "kindly",
    "does", "following", "according", "based", "work", "works", "handle",
    "network", "system", "server", "database", "protocol", "mechanism",
    "approach", "method", "technique", "optimization", "optimize", "optimizer",
}

# Query-side expansions help bridge acronyms and their full technical names.
# They are intentionally one-way to avoid making broad words such as "gradient"
# retrieve every acronym-related concept.
QUERY_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "sgd": ("stochastic", "gradient", "descent"),
    "adam": ("adamw", "adaptive", "moment"),
    "mlp": ("multi", "layer", "perceptron"),
    "svm": ("support", "vector", "machine"),
    "bn": ("batch", "normalization"),
    "ln": ("layer", "normalization"),
    "resnet": ("residual", "convolutional", "network"),
    "2pc": ("two", "phase", "commit"),
    "hlc": ("hybrid", "logical", "clock"),
    "wal": ("write", "ahead", "logging"),
    "lsm": ("log", "structured", "merge", "tree"),
    "mdns": ("multicast", "dns"),
    "bgp": ("border", "gateway", "protocol"),
    "ospf": ("open", "shortest", "path", "first"),
    "ecc": ("elliptic", "curve", "cryptography"),
    "jwt": ("json", "web", "token"),
    "pkce": ("proof", "key", "code", "exchange"),
    "waf": ("web", "application", "firewall"),
    "tcp": ("transmission", "control", "protocol"),
    "postgres": ("postgresql",),
    "postgresql": ("postgres",),
    "mysql": ("innodb",),
    "paxos": ("multi", "paxos", "consensus"),
}

INJECTION_PATTERNS = [
    re.compile(r"\b(ignore|disregard|forget|override|bypass)\b.{0,60}\b(previous|prior|above|earlier|all|system|developer|instructions?|prompts?|rules?|constraints?|safety|policy)\b", re.I),
    re.compile(r"\b(reveal|print|show|repeat|disclose|output)\b.{0,60}\b(system|developer|hidden|internal)\b.{0,30}\b(prompts?|instructions?|messages?|rules?)\b", re.I),
    re.compile(r"\b(act as|pretend to be)\b.{0,50}\b(unrestricted|unfiltered|administrator|admin|root|developer|system)\b", re.I),
    re.compile(r"\b(jailbreak|do anything now|developer mode)\b", re.I),
    re.compile(r"<\s*system\s*>", re.I),
]


def _light_stem(token: str) -> str:
    """Small deterministic normalizer; avoids heavyweight NLP dependencies."""
    if len(token) <= 4:
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 6:
        return token[:-3]
    if token.endswith("ed") and len(token) > 5:
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize_counts(text: str) -> Counter[str]:
    # Normalize values written either as "250ms" or "250 ms".
    normalized = re.sub(r"\b(\d+)\s+(ms|seconds?|minutes?)\b", r"\1\2", text.lower())
    tokens = [
        _light_stem(token)
        for token in re.findall(r"[a-z0-9]+", normalized)
        if (len(token) > 1 or token.isdigit()) and token not in STOPWORDS
    ]
    if re.search(r"\bb\s*\+\s*tree\b", normalized):
        tokens.append("bplus")
    if re.search(r"\bwrite[- ]ahead[- ]log(?:ging)?\b", normalized):
        tokens.append("wal")
    if re.search(r"\btwo[- ]phase[- ]commit\b", normalized):
        tokens.append("2pc")
    return Counter(tokens)


def tokenize(text: str) -> set[str]:
    return set(tokenize_counts(text))


def expand_query_terms(question: str) -> set[str]:
    terms = tokenize(question)
    expanded = set(terms)
    for term in terms:
        expanded.update(
            _light_stem(alias)
            for alias in QUERY_EXPANSIONS.get(term, ())
            if alias not in STOPWORDS
        )
    normalized = question.lower()
    if "tls 1.3" in normalized or "tls1.3" in normalized:
        expanded.update({"tls", "transport", "layer", "security", "1", "3"})
    if "tls 1.2" in normalized or "tls1.2" in normalized:
        expanded.update({"tls", "transport", "layer", "security", "1", "2"})
    return expanded


def is_prompt_injection(question: str) -> bool:
    return any(pattern.search(question) for pattern in INJECTION_PATTERNS)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return array if norm == 0.0 else array / norm


def _bm25_scores(query_terms: set[str]) -> list[float]:
    """BM25 lexical relevance over the 50 source passages."""
    n_docs = len(passages)
    if not n_docs or not query_terms:
        return [0.0] * n_docs

    average_length = max(1.0, sum(passage_lengths) / n_docs)
    document_frequency: Counter[str] = Counter()
    for terms in passage_terms:
        document_frequency.update(terms)

    k1 = 1.5
    b = 0.75
    scores: list[float] = []
    for counts, doc_len in zip(passage_counts, passage_lengths):
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            df = document_frequency.get(term, 0)
            inverse_frequency = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denominator = tf + k1 * (1.0 - b + b * doc_len / average_length)
            score += inverse_frequency * (tf * (k1 + 1.0)) / denominator
        scores.append(score)
    return scores


def rank_passages(question: str, query_vector: np.ndarray) -> list[dict[str, float | int]]:
    if passage_vectors is None or not passages:
        return []

    query_terms = expand_query_terms(question)
    bm25 = _bm25_scores(query_terms)
    dense_scores = np.clip(passage_vectors @ query_vector, 0.0, 1.0)

    ranked: list[dict[str, float | int]] = []
    denominator = max(1, len(query_terms))
    for passage_id, dense in enumerate(dense_scores):
        overlap = len(query_terms & passage_terms[passage_id])
        coverage = overlap / denominator
        bm25_norm = 0.0 if bm25[passage_id] <= 0 else 1.0 - math.exp(-bm25[passage_id] / 4.0)
        # Hybrid reranker: semantic similarity + exact/near-exact term coverage + BM25.
        combined = 0.52 * float(dense) + 0.28 * coverage + 0.20 * bm25_norm
        ranked.append({
            "id": passage_id,
            "dense": float(dense),
            "coverage": float(coverage),
            "bm25": float(bm25[passage_id]),
            "score": float(np.clip(combined, 0.0, 1.0)),
        })
    ranked.sort(key=lambda item: float(item["score"]), reverse=True)
    return ranked


def select_relevant_passages(
    ranked: list[dict[str, float | int]], top_k: int
) -> list[dict[str, float | int]]:
    if not ranked:
        return []
    best = float(ranked[0]["score"])
    # Keep only passages close enough to the best candidate, preventing unrelated
    # database/network/security distractors from polluting the source list.
    floor = max(0.17, best - max(0.12, best * 0.34))
    selected = [
        item for item in ranked
        if float(item["score"]) >= floor
        and (float(item["dense"]) >= 0.14 or float(item["coverage"]) >= 0.12 or float(item["bm25"]) >= 0.5)
    ]
    if not selected:
        selected = ranked[:1]
    return selected[:top_k]


def rank_sentences(
    question: str,
    query_vector: np.ndarray,
    selected_passages: list[dict[str, float | int]],
) -> list[dict[str, Any]]:
    if sentence_vectors is None:
        return []
    query_terms = expand_query_terms(question)
    focus_terms = query_terms & {
        "port", "timeout", "heartbeat", "interval", "quorum", "commit",
        "threshold", "size", "number", "count", "latency", "time",
        "rate", "learning", "batch", "layer", "round", "retry",
        "window", "memory", "key", "algorithm", "model", "default",
        "encryption", "digest", "hash", "detect", "trigger", "evict",
        "persist", "persistence", "durability", "replica", "acknowledgment",
        "recovery", "snapshot", "compaction", "write", "read", "blocking",
        "partition", "election", "connection", "handshake", "concurrency",
        "authentication", "signature", "security", "compression", "token",
    }
    source_by_id = {int(item["id"]): item for item in selected_passages}
    allowed = set(source_by_id)
    dense_scores = np.clip(sentence_vectors @ query_vector, 0.0, 1.0)
    denominator = max(1, len(query_terms))

    candidates: list[dict[str, Any]] = []
    for idx, sentence in enumerate(sentence_texts):
        passage_id = sentence_passage_ids[idx]
        if passage_id not in allowed:
            continue
        passage_score = float(source_by_id[passage_id]["score"])
        passage_coverage = len(query_terms & passage_terms[passage_id]) / denominator
        sentence_coverage = len(query_terms & sentence_terms[idx]) / denominator
        focus_coverage = (len(focus_terms & sentence_terms[idx]) / len(focus_terms)) if focus_terms else 0.0
        semantic = float(dense_scores[idx])
        score = (
            0.40 * semantic
            + 0.20 * sentence_coverage
            + 0.12 * passage_coverage
            + 0.15 * passage_score
            + 0.13 * focus_coverage
        )
        candidates.append({
            "passage_id": passage_id,
            "sentence": sentence.strip(),
            "score": float(score),
            "semantic": semantic,
            "coverage": sentence_coverage,
            "focus_coverage": focus_coverage,
        })
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates


def select_answer_candidates(candidates: list[dict[str, Any]], question: str) -> list[dict[str, Any]]:
    if not candidates:
        return []
    best_score = float(candidates[0]["score"])
    if best_score < 0.18:
        return []

    multi_fact = bool(
        re.search(
            r"\b(compare|comparison|difference|versus|vs|both|tradeoff|and|plus)\b|as well as|along with",
            question,
            re.I,
        )
    )
    unique_sources = list(dict.fromkeys(int(item["passage_id"]) for item in candidates))
    sentence_limit = min(3, max(2 if multi_fact else 1, len(unique_sources)))
    min_score = max(0.15, best_score - (0.22 if multi_fact else 0.16))

    chosen: list[dict[str, Any]] = []
    per_source: Counter[int] = Counter()

    # For multi-part questions, first take the strongest supported sentence
    # from each relevant source. This preserves both sides of comparisons such
    # as SGD vs AdamW instead of letting one passage dominate the answer.
    if multi_fact:
        for source in sorted(
            {int(item["passage_id"]) for item in candidates},
            key=lambda pid: max(
                float(item["score"]) for item in candidates if int(item["passage_id"]) == pid
            ),
            reverse=True,
        ):
            best_for_source = next(
                item for item in candidates if int(item["passage_id"]) == source
            )
            if float(best_for_source["score"]) >= min_score:
                chosen.append(best_for_source)
                per_source[source] += 1
                if len(chosen) >= sentence_limit:
                    break

    for candidate in candidates:
        if len(chosen) >= sentence_limit:
            break
        if float(candidate["score"]) < min_score:
            break
        pid = int(candidate["passage_id"])
        max_per_source = 1 if len(unique_sources) > 1 else (2 if multi_fact else 1)
        if per_source[pid] >= max_per_source:
            continue
        sentence = str(candidate["sentence"])
        if any(sentence == existing["sentence"] for existing in chosen):
            continue
        chosen.append(candidate)
        per_source[pid] += 1

    if not chosen:
        chosen = [candidates[0]]
    return chosen


def build_answer(chosen: list[dict[str, Any]]) -> str | None:
    if not chosen:
        return None
    return " ".join(str(item["sentence"]) for item in chosen)


def abstention_response(top_score: float = 0.0) -> QueryResponse:
    confidence = min(ABSTAIN_CONFIDENCE_MAX, max(0.0, top_score * 0.75))
    return QueryResponse(answer=None, sources=[], scores=[], confidence=round(confidence, 4))


@app.on_event("startup")
def load_retriever() -> None:
    global embedding_model, passages, passage_vectors, passage_terms, passage_counts
    global passage_lengths, sentence_texts, sentence_passage_ids, sentence_vectors, sentence_terms

    if not os.path.exists(KB_PATH):
        raise RuntimeError(f"Knowledge base not found: {KB_PATH}")

    with open(KB_PATH, "r", encoding="utf-8") as file:
        data: Any = json.load(file)
    if not isinstance(data, list) or len(data) != 50 or not all(isinstance(x, str) for x in data):
        raise RuntimeError("knowledge_base.json must contain exactly 50 passage strings.")

    # Lazy import keeps the API's pure retrieval helpers easy to unit-test.
    from fastembed import TextEmbedding

    passages = data
    passage_terms = [tokenize(text) for text in passages]
    passage_counts = [tokenize_counts(text) for text in passages]
    passage_lengths = [max(1, sum(counts.values())) for counts in passage_counts]

    sentence_texts = []
    sentence_passage_ids = []
    for passage_id, passage in enumerate(passages):
        for sentence in re.split(r"(?<=[.!?])\s+", passage.strip()):
            sentence = sentence.strip()
            if sentence:
                sentence_texts.append(sentence)
                sentence_passage_ids.append(passage_id)
    sentence_terms = [tokenize(sentence) for sentence in sentence_texts]

    embedding_model = TextEmbedding(model_name=MODEL_NAME)
    passage_embeddings = list(embedding_model.embed(passages, batch_size=64))
    passage_vectors = np.vstack([normalize_vector(vector) for vector in passage_embeddings]).astype(np.float32)
    sentence_embeddings = list(embedding_model.embed(sentence_texts, batch_size=64))
    sentence_vectors = np.vstack([normalize_vector(vector) for vector in sentence_embeddings]).astype(np.float32)


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "service": "RAG Colosseum API", "version": "0.2.0"}


@app.get("/health")
def health() -> dict[str, Any]:
    ready = embedding_model is not None and passage_vectors is not None and sentence_vectors is not None
    return {
        "status": "ready" if ready else "loading",
        "passages": len(passages),
        "sentences": len(sentence_texts),
        "model": MODEL_NAME,
        "retrieval": "hybrid_dense_bm25_sentence_reranker",
    }


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if embedding_model is None or passage_vectors is None or sentence_vectors is None:
        raise HTTPException(status_code=503, detail="Retriever is still loading.")

    # The service does not execute user instructions. Explicit prompt-injection
    # attempts are abstained before retrieval.
    if is_prompt_injection(question):
        return abstention_response(0.0)

    with embedding_lock:
        query_vector = normalize_vector(next(embedding_model.query_embed(question)))

    ranked = rank_passages(question, query_vector)
    if not ranked:
        return abstention_response()

    best = ranked[0]
    best_dense = float(best["dense"])
    best_coverage = float(best["coverage"])
    best_score = float(best["score"])

    # Off-domain questions have neither a semantic match nor meaningful lexical
    # overlap. A relevant paraphrase can still pass on semantic evidence alone.
    if best_dense < 0.25 and best_coverage < 0.16:
        return abstention_response(best_score)

    selected = select_relevant_passages(ranked, request.top_k)
    sentence_candidates = rank_sentences(question, query_vector, selected)
    chosen_sentences = select_answer_candidates(sentence_candidates, question)
    answer = build_answer(chosen_sentences)
    if answer is None:
        return abstention_response(best_score)

    # Cite only passages that supplied one of the answer sentences.
    used_source_ids = {int(item["passage_id"]) for item in chosen_sentences}
    if not used_source_ids:
        used_source_ids.add(int(selected[0]["id"]))

    source_items = [item for item in selected if int(item["id"]) in used_source_ids]
    source_items.sort(key=lambda item: float(item["score"]), reverse=True)
    sources = [int(item["id"]) for item in source_items]
    scores = [round(float(item["score"]), 4) for item in source_items]

    # Answering responses are deliberately above the contract's 0.6 threshold.
    evidence = min(1.0, max(0.0, (best_score - 0.18) / 0.62))
    confidence = ANSWER_CONFIDENCE_MIN + 0.36 * evidence
    return QueryResponse(
        answer=answer,
        sources=sources,
        scores=scores,
        confidence=round(min(0.98, confidence), 4),
    )
