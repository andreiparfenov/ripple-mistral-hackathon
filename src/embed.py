"""
embed.py - Generate embeddings for document chunks.

Supports:
- Mistral API (https://api.mistral.ai/v1/embeddings, model=mistral-embed)
- Local sentence-transformers (all-MiniLM-L6-v2)
"""

import os
import time
from typing import List, Dict, Any, Literal
import numpy as np
import requests


# Mistral API settings
MISTRAL_EMBED_URL = "https://api.mistral.ai/v1/embeddings"
MISTRAL_EMBED_MODEL = "mistral-embed"

# Local embedder settings
LOCAL_MODEL_NAME = "all-MiniLM-L6-v2"
LOCAL_EMBED_DIM = 384

DEFAULT_BATCH_SIZE = 100
RATE_LIMIT_DELAY = 1.0
MAX_RETRIES = 3


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""
    pass


def get_api_key() -> str:
    """Get Mistral API key from environment variable."""
    api_key = os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        raise EmbeddingError(
            "MISTRAL_API_KEY not found in environment. "
            "Set it with: export MISTRAL_API_KEY=your_key"
        )
    return api_key

def embed_batch_mistral(texts: List[str], api_key: str) -> List[List[float]]:
    """
    Send a batch of texts to Mistral API for embedding.
    API docs: https://docs.mistral.ai/api/#tag/Embeddings
    Returns list of embedding vectors.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    # Mistral API expects "input" (not "inputs") as a list of strings
    payload = {
        "model": MISTRAL_EMBED_MODEL,
        "input": texts,
    }
    
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                MISTRAL_EMBED_URL,
                headers=headers,
                json=payload,
                timeout=60,
            )
            
            if response.status_code == 429:
                retry_after = int(response.headers.get("Retry-After", 1))
                print(f"  Rate limited. Retrying in {retry_after}s...")
                time.sleep(retry_after)
                continue
            
            response.raise_for_status()
            
            data = response.json()
            
            # Mistral API returns OpenAI-compatible format:
            # {"data": [{"embedding": [...], "index": 0}, ...], "model": "...", "usage": {...}}
            if "data" not in data:
                raise EmbeddingError(f"Unexpected response format: {data}")
            
            embeddings = [item["embedding"] for item in data["data"]]
            return embeddings
            
        except requests.exceptions.Timeout:
            print(f"  Timeout on attempt {attempt + 1}, retrying...")
            time.sleep(2 ** attempt)
            continue
        except Exception as e:
            raise EmbeddingError(f"Embedding API error: {e}")
    
    raise EmbeddingError(f"Failed after {MAX_RETRIES} retries")


def embed_batch_local(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings locally using sentence-transformers.
    First call downloads the model (~80MB).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise EmbeddingError(
            "sentence-transformers not installed. Run: pip install sentence-transformers"
        )
    
    print(f"  Loading local model: {LOCAL_MODEL_NAME}...")
    model = SentenceTransformer(LOCAL_MODEL_NAME)
    
    print(f"  Embedding {len(texts)} texts...")
    embeddings = model.encode(texts, convert_to_numpy=False)
    
    return [list(e) for e in embeddings]


def generate_embeddings(
    chunks: List[Dict[str, Any]],
    batch_size: int = DEFAULT_BATCH_SIZE,
    backend: Literal["mistral", "local"] = "mistral",
) -> List[np.ndarray]:
    """
    Generate embeddings for a list of document chunks.
    
    Args:
        chunks: List of dicts with 'content' key (the text to embed)
        batch_size: Number of texts to send per API request (Mistral only)
        backend: "mistral" (API) or "local" (sentence-transformers)
    
    Returns:
        List of numpy arrays, one per chunk, in the same order.
        Embeddings are L2-normalized (unit length) for cosine similarity.
    """
    texts = [chunk["content"] for chunk in chunks]
    
    all_embeddings = []
    
    print(f"Generating embeddings for {len(texts)} chunks using {backend} backend...")
    
    if backend == "mistral":
        api_key = get_api_key()
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            print(f"  Processing batch {i // batch_size + 1}/{(len(texts) + batch_size - 1) // batch_size}...")
            
            try:
                batch_embeddings = embed_batch_mistral(batch_texts, api_key)
                all_embeddings.extend([np.array(e) for e in batch_embeddings])
            except EmbeddingError as e:
                print(f"  Batch failed: {e}")
                raise
            
            if i + batch_size < len(texts):
                time.sleep(RATE_LIMIT_DELAY)
    
    elif backend == "local":
        batch_embeddings = embed_batch_local(texts)
        all_embeddings.extend([np.array(e) for e in batch_embeddings])
    
    else:
        raise EmbeddingError(f"Unknown backend: {backend}. Use 'mistral' or 'local'.")
    
    # Normalize embeddings to unit length for cosine similarity
    embeddings_array = np.array(all_embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
    embeddings_array = embeddings_array / np.maximum(norms, 1e-8)  # Avoid division by zero
    all_embeddings = [embeddings_array[i] for i in range(len(embeddings_array))]
    
    print(f"  Generated {len(all_embeddings)} embeddings")
    return all_embeddings


def add_embeddings_to_chunks(
    chunks: List[Dict[str, Any]],
    embeddings: List[np.ndarray],
) -> List[Dict[str, Any]]:
    """
    Add embedding vectors to chunk dictionaries.
    Each chunk gets a new 'embedding' key with the numpy array.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings"
        )
    
    for i, chunk in enumerate(chunks):
        chunk["embedding"] = embeddings[i]
    
    return chunks
