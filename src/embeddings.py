import numpy as np
from google import genai
from google.genai import types

from src.chunker import Chunk, chunk_pages
from src.config import settings
from src.ingest import ingest_directory


def _get_client() -> genai.Client:
    """Create a Gemini API client using the unwrapped SecretStr key from settings."""
    api_key = settings.gemini_api_key.get_secret_value().strip()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is empty. Add your key to .env and re-run."
        )
    return genai.Client(api_key=api_key)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row vector to unit length (L2 norm = 1.0)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # Guard against dividing by zero if an all-zero vector ever appears
    return vectors / np.maximum(norms, np.float32(1e-12))


def embed_texts(
    texts: list[str],
    batch_size: int = 50,
    model: str | None = None,
    output_dim: int | None = None,
) -> np.ndarray:
    """Convert a list of strings into an L2-normalized (N, D) float32 array."""
    dim = settings.embedding_dimensions if output_dim is None else output_dim
    model_name = settings.embedding_model if model is None else model

    if not texts:
        return np.empty((0, dim), dtype=np.float32)

    client = _get_client()
    all_vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        # Wrap each string in its own Content so gemini-embedding-2 returns 1 vector per chunk
        contents = [
            types.Content(parts=[types.Part.from_text(text=t)])
            for t in batch
        ]
        response = client.models.embed_content(
            model=model_name,
            contents=contents,
            config=types.EmbedContentConfig(output_dimensionality=dim),
        )
        for emb in response.embeddings:
            all_vectors.append(emb.values)

    matrix = np.array(all_vectors, dtype=np.float32)
    return l2_normalize(matrix)


def embed_chunks(
    chunks: list[Chunk],
    batch_size: int = 50,
) -> np.ndarray:
    """Embed chunk texts using Gemini Embedding 2 document prompt formatting."""
    formatted = [
        f"title: {c.section_header or 'none'} | text: {c.text}"
        for c in chunks
    ]
    return embed_texts(formatted, batch_size=batch_size)


def embed_query(query: str) -> np.ndarray:
    """Embed one user question using Gemini Embedding 2 search query formatting."""
    formatted = f"task: search result | query: {query}"
    return embed_texts([formatted], batch_size=1)[0]


if __name__ == "__main__":
    pages = ingest_directory()
    chunks = chunk_pages(pages)

    if not chunks:
        print("No chunks to embed.")
        raise SystemExit(0)

    print(f"\nEmbedding {len(chunks)} chunks with '{settings.embedding_model}'...")
    doc_vectors = embed_chunks(chunks)
    norms = np.linalg.norm(doc_vectors, axis=1)
    print(f"Matrix shape: {doc_vectors.shape} | dtype: {doc_vectors.dtype}")
    print(f"Vector norms: min={norms.min():.4f}, max={norms.max():.4f}")

    # Quick smoke test: rank all chunks against one question via dot product
    question = "How does scaled dot-product attention work?"
    query_vec = embed_query(question)
    scores = doc_vectors @ query_vec
    top_indices = np.argsort(scores)[::-1][:3]

    print(f"\n--- Top 3 Matches for: '{question}' ---")
    for idx in top_indices:
        c = chunks[idx]
        print(
            f"\nScore: {scores[idx]:.4f} | [{c.chunk_id}] Page {c.page_number} "
            f"| Section: {c.section_header}"
        )
        print(c.text[:250])