# RAG Colosseum

A FastAPI retrieval service over the supplied 50-passage technical knowledge base.

## Stack

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` through FastEmbed / ONNX Runtime
- Retrieval: dense cosine similarity combined with BM25 lexical retrieval
- Reranking: sentence-level semantic and query-focus scoring
- Vector storage: in-memory NumPy matrices (the corpus contains only 50 passages)
- API: FastAPI + Uvicorn
- LLM: none; answers are extractive and grounded in source sentences

## API

`POST /query`

```json
{
  "question": "How does Raft handle network partitions?",
  "top_k": 3
}
```

Response:

```json
{
  "answer": "Network partitions cause the minority partition to stop accepting writes.",
  "sources": [0],
  "scores": [0.82],
  "confidence": 0.78
}
```

The scores above are illustrative. Runtime values are the hybrid reranker scores, ordered from most to least relevant. Sources are zero-based passage indexes. When abstaining, `answer` is `null` and `sources` and `scores` are empty arrays.

## Local run

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 10000
```

The embedding model downloads on first startup. The `/health` endpoint reports readiness and the number of indexed passages and sentences.

## Tests

Run the deterministic retrieval tests with:

```bash
pip install pytest
pytest -q
```

## Render

Create a Web Service from this repository, select the Docker runtime, and set the Root Directory to `rag-colosseum`. Leave Dockerfile Path as `Dockerfile`. Render supplies the `PORT` environment variable; the Docker command uses it automatically.
