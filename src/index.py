"""
index.py - FAISS indexing for embeddings.

Creates, saves, and loads FAISS IndexFlatL2 indexes.
"""

import os
from typing import List
import numpy as np
import faiss


INDEX_FILENAME = "index.faiss"


def create_index(embeddings: List[np.ndarray]) -> faiss.Index:
    """
    Create a FAISS IndexFlatIP index from a list of embedding vectors.
    
    Uses Inner Product index with L2-normalized embeddings to compute cosine similarity.
    
    Args:
        embeddings: List of numpy arrays (embedding vectors), should be L2-normalized
    
    Returns:
        FAISS index ready for search
    """
    if not embeddings:
        raise ValueError("No embeddings provided")
    
    # Determine dimensionality from first embedding
    dimension = embeddings[0].shape[0]
    
    print(f"Creating FAISS index with {len(embeddings)} vectors of {dimension} dimensions...")
    
    # Create flat Inner Product index (for cosine similarity with normalized embeddings)
    index = faiss.IndexFlatIP(dimension)
    
    # Convert list of numpy arrays to a single numpy array
    embeddings_array = np.array(embeddings, dtype=np.float32)
    
    # Add vectors to index
    index.add(embeddings_array)
    
    print(f"  Index created with {index.ntotal} vectors")
    return index


def save_index(index: faiss.Index, path: str) -> str:
    """
    Save a FAISS index to disk.
    
    Args:
        index: FAISS index to save
        path: Directory to save the index file
    
    Returns:
        Full path to the saved index file
    """
    os.makedirs(path, exist_ok=True)
    index_path = os.path.join(path, INDEX_FILENAME)
    
    print(f"Saving index to {index_path}...")
    faiss.write_index(index, index_path)
    print(f"  Index saved")
    
    return index_path


def load_index(path: str) -> faiss.Index:
    """
    Load a FAISS index from disk.
    
    Args:
        path: Path to the index file (or directory containing index.faiss)
    
    Returns:
        Loaded FAISS index
    """
    if os.path.isdir(path):
        index_path = os.path.join(path, INDEX_FILENAME)
    else:
        index_path = path
    
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Index file not found: {index_path}")
    
    print(f"Loading index from {index_path}...")
    index = faiss.read_index(index_path)
    print(f"  Index loaded with {index.ntotal} vectors")
    
    return index


def search_index(
    index: faiss.Index,
    query_embedding: np.ndarray,
    k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Search the FAISS index for nearest neighbors.
    
    Args:
        index: FAISS index to search
        query_embedding: Query vector as numpy array
        k: Number of nearest neighbors to return
    
    Returns:
        Tuple of (distances, indices) arrays
    """
    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)
    
    distances, indices = index.search(query_embedding.astype(np.float32), k)
    return distances, indices


if __name__ == "__main__":
    # Example usage
    from embed import generate_embeddings, add_embeddings_to_chunks
    from load_docs import load_all_docs
    from chunk import chunk_all_docs
    import tempfile
    
    try:
        # Load and embed some chunks
        docs = load_all_docs()
        chunks = chunk_all_docs(docs)
        embeddings = generate_embeddings(chunks[:20])  # Small test
        chunks_with_embeddings = add_embeddings_to_chunks(chunks[:20], embeddings)
        
        # Create and save index
        index = create_index(embeddings)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_index(index, tmpdir)
            loaded_index = load_index(tmpdir)
            print(f"  Verification: loaded index has {loaded_index.ntotal} vectors")
            
    except Exception as e:
        print(f"Error: {e}")
