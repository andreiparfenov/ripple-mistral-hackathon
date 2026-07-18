"""
search.py - Search core for Ripple's Documentation & Knowledge Consistency System.

Provides:
- embed_query: Embed a single query string
- search: Find relevant chunks with scores
- find_related_files: Group results by source file
"""

from typing import List, Dict, Any, Tuple
import os
import numpy as np
import faiss

from .embed import embed_batch_mistral, get_api_key, EmbeddingError, LOCAL_MODEL_NAME
from .index import search_index


# Threshold constants
DEFAULT_THRESHOLD = 0.8
DEFAULT_K = 10

# Minimum query length to avoid matching on very short/meaningless queries
MIN_QUERY_LENGTH = 5


def embed_query(query: str, backend: str = "mistral") -> np.ndarray:
    """
    Embed a single query string.
    
    Args:
        query: The search query text
        backend: "mistral" (API) or "local" (sentence-transformers)
    
    Returns:
        Numpy array with the embedding vector (L2-normalized)
    
    Raises:
        EmbeddingError: If embedding fails (API error, no key, etc.)
    """
    if backend == "mistral":
        api_key = get_api_key()
        embeddings = embed_batch_mistral([query], api_key)
        embedding = np.array(embeddings[0], dtype=np.float32)
    
    elif backend == "local":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(LOCAL_MODEL_NAME)
        embedding = model.encode(query, convert_to_numpy=True)
        embedding = embedding.astype(np.float32)
    
    else:
        raise EmbeddingError(f"Unknown backend: {backend}. Use 'mistral' or 'local'.")
    
    # Normalize to unit length for cosine similarity with IndexFlatIP
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding


def _distance_to_score(distance: float) -> float:
    """
    Convert FAISS distance to a similarity score in [0, 1].
    
    With IndexFlatIP and L2-normalized embeddings:
    - distance = cosine_similarity (inner product of normalized vectors)
    - cosine_similarity is in [-1, 1], where 1 = identical, 0 = orthogonal, -1 = opposite
    - Map to [0, 1] range: score = (distance + 1) / 2
    
    For safety, we clip to [0, 1] range.
    """
    # For IndexFlatIP with normalized embeddings, distance = cosine_similarity in [-1, 1]
    score = (distance + 1.0) / 2.0
    return max(0.0, min(1.0, score))


def search(
    query: str,
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
    backend: str = "mistral",
) -> List[Dict[str, Any]]:
    """
    Search for relevant chunks matching the query.
    
    Args:
        query: Search query string
        index: FAISS index to search
        chunks: List of chunk dicts with content, path, chunk_id, etc.
        k: Maximum number of results to return (before threshold filtering)
        threshold: Minimum score to include (0.0-1.0)
        backend: "mistral" or "local" for query embedding
    
    Returns:
        List of result dicts sorted by score descending, each containing:
        - content: str (chunk text)
        - path: str (source file path)
        - chunk_id: str (unique chunk identifier)
        - score: float (similarity score, 0-1)
        - line_number: int (if present in chunk, otherwise omitted)
    
    Raises:
        EmbeddingError: If query embedding fails
    """
    # Skip very short queries to avoid false positives
    if len(query.strip()) < MIN_QUERY_LENGTH:
        return []
    
    # Embed the query
    try:
        query_embedding = embed_query(query, backend=backend)
    except EmbeddingError as e:
        raise EmbeddingError(f"Failed to embed query: {e}")
    
    # Search FAISS index
    distances, indices = search_index(index, query_embedding, k)
    
    # Convert to results with scores
    results = []
    for i in range(len(indices[0])):
        idx = int(indices[0][i])
        distance = distances[0][i]
        score = _distance_to_score(distance)
        
        if score < threshold:
            continue
        
        chunk = chunks[idx].copy()
        result = {
            "content": chunk.get("content", ""),
            "path": chunk.get("path", ""),
            "chunk_id": chunk.get("chunk_id", ""),
            "score": score,
        }
        
        # Include line_number if present
        if "line_number" in chunk:
            result["line_number"] = chunk["line_number"]
        
        results.append(result)
    
    # Sort by score descending
    results.sort(key=lambda x: x["score"], reverse=True)
    
    return results


def find_related_files(
    query: str,
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    k: int = 5,
    threshold: float = DEFAULT_THRESHOLD,
    backend: str = "mistral",
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Find all files related to a query, grouped by file path.
    
    Useful for: "Show me all files mentioning X" or "Find all docs about Y"
    
    Args:
        query: Search query string
        index: FAISS index to search
        chunks: List of chunk dicts
        k: Max results per file group
        threshold: Minimum score to include
        backend: "mistral" or "local" for query embedding
    
    Returns:
        Dict mapping file paths to lists of matching chunks:
        {
            "api/embeddings.md": [
                {"chunk": "...", "score": 0.95, "line_number": 42},
                {"chunk": "...", "score": 0.87, "line_number": 105}
            ],
            "guides/functions.md": [...]
        }
    
    Raises:
        EmbeddingError: If query embedding fails
    """
    # Get all matching chunks
    results = search(
        query=query,
        index=index,
        chunks=chunks,
        k=k * len(set(c.get("path", "") for c in chunks)),  # Search more to get k per file
        threshold=threshold,
        backend=backend,
    )
    
    # Group by file path
    grouped = {}
    for result in results:
        path = result.get("path", "")
        if path not in grouped:
            grouped[path] = []
        
        entry = {
            "chunk": result["content"],
            "score": result["score"],
        }
        
        if "line_number" in result:
            entry["line_number"] = result["line_number"]
        
        grouped[path].append(entry)
    
    # Sort chunks within each file by score descending
    for path in grouped:
        grouped[path].sort(key=lambda x: x["score"], reverse=True)
    
    # Limit to k results per file
    for path in grouped:
        grouped[path] = grouped[path][:k]
    
    return grouped


if __name__ == "__main__":
    # Example usage
    import tempfile
    from .load_docs import load_all_docs
    from .chunk import chunk_all_docs
    from .embed import generate_embeddings
    from .index import create_index, save_index, load_index
    
    print("Example: building index and searching...")
    
    # Build a small test index
    docs = load_all_docs()
    chunks = chunk_all_docs(docs)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create and save index (using local backend for demo)
        embeddings = generate_embeddings(chunks[:100], backend="local")
        index = create_index(embeddings)
        save_index(index, tmpdir)
        
        # Load and search
        loaded_index = load_index(tmpdir)
        
        try:
            results = search(
                query="What is an embedding?",
                index=loaded_index,
                chunks=chunks[:100],
                backend="local"
            )
            print(f"  Found {len(results)} results")
            for r in results[:3]:
                print(f"    [{r['score']:.3f}] {r['path']}: {r['chunk_id']}")
        except EmbeddingError as e:
            print(f"  Search error: {e}")
