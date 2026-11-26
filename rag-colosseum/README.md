# RAG Colosseum

FastAPI retrieval service over the supplied 50-passage technical knowledge base.

## Stack

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` through FastEmbed (ONNX Runtime)
- Vector search: normalized NumPy dot product (50 passages; no separate vector database required)
- API: FastAPI + Uvicorn
- LLM: none; answers are extracted from source sentences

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
  "answer": "The extracted factual sentence.",
  "sources": [0, 2],
  "scores": [0.8821, 0.7134],
  "confidence": 0.88
}
```

When abstaining, `answer` is `null` and `sources` and `scores` are empty arrays.

## Local run

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 10000
```

The embedding model downloads on first startup.

## Render

Create a Web Service from this repository, select the Docker runtime, and use the free instance for initial testing. Render supplies the `PORT` environment variable; the Docker command uses it automatically.
