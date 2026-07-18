"""
pipeline.py - End-to-end indexing and search pipeline for Ripple.

Provides:
- index_docs(): Load, chunk, embed, and index all documents
- search(): Query the index for relevant chunks
"""

import os
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from urllib.parse import urlparse
import numpy as np
import faiss

from .load_docs import load_all_docs, set_repo_path
from .chunk import chunk_all_docs
from .embed import generate_embeddings, add_embeddings_to_chunks
from .index import create_index, save_index, load_index, search_index
from .search import DEFAULT_THRESHOLD
from .github_repo import parse_github_url, clone_github_repo, cleanup_repo


CHUNKS_FILENAME = "chunks.json"
METADATA_FILENAME = "metadata.json"
INDEX_FILENAME = "index.faiss"


def is_github_url(path: str) -> bool:
    """Check if the path is a GitHub URL or short form (owner/repo)."""
    path = path.strip()
    if path.startswith(('http://', 'https://')):
        parsed = urlparse(path)
        return 'github.com' in parsed.netloc
    # Check for short form: owner/repo (no protocol, contains /, no github.com)
    # But only if it doesn't look like a local path
    if '/' in path and 'github.com' not in path:
        # If it starts with ./ or ../ or /, it's likely a local path
        if path.startswith(('./', '../', '/')):
            return False
        # Otherwise, assume it's owner/repo short form
        return True
    return False


def index_docs(
    repo_path: str,
    output_dir: str = "data",
    backend: str = "local",
    cleanup: bool = False,
) -> Dict[str, Any]:
    """
    Complete pipeline: load docs, chunk, embed, index, and save everything.
    
    Args:
        repo_path: Path to the documentation repository.
                   Can be:
                   - Local path (e.g., "../platform-docs-public")
                   - GitHub URL (e.g., "https://github.com/owner/repo")
                   - Short form (e.g., "owner/repo")
        output_dir: Directory to save outputs (chunks.json, index.faiss, metadata.json)
        backend: "local" or "mistral" for embeddings
        cleanup: Whether to remove cloned GitHub repo after indexing (default: True)
    
    Returns:
        Metadata dict with counts and paths
    """
    # Strip whitespace from repo_path to avoid issues with copied URLs
    repo_path = repo_path.strip()
    
    # Track if we cloned a repo for cleanup
    cloned_path = None
    
    try:
        # Check if it's a GitHub URL
        if is_github_url(repo_path):
            print(f"Cloning GitHub repository: {repo_path}")
            # Clone the repository
            cloned_path = clone_github_repo(repo_path)
            print(f"  Cloned to: {cloned_path}")
            # Use the cloned path as the actual repo path
            actual_repo_path = str(cloned_path)
            # Set the repo path for load_docs
            set_repo_path(actual_repo_path)
        else:
            # Local path - use as is
            actual_repo_path = repo_path
            # Set the repo path for load_docs
            set_repo_path(Path(actual_repo_path).resolve())
        
        print("=" * 60)
        print("INDEXING PIPELINE")
        print("=" * 60)
        
        # Step 1: Load documents
        print(f"\n[1/4] Loading documents from: {actual_repo_path}")
        docs = load_all_docs()
        print(f"  Loaded {len(docs)} documents")
        
        # Step 2: Chunk documents
        print("\n[2/4] Chunking documents...")
        chunks = chunk_all_docs(docs)
        print(f"  Created {len(chunks)} chunks")
        
        # Step 3: Generate embeddings
        print("\n[3/4] Generating embeddings...")
        embeddings = generate_embeddings(chunks, backend=backend)
        chunks_with_embeddings = add_embeddings_to_chunks(chunks, embeddings)
        print(f"  Generated {len(embeddings)} embeddings")
        
        # Step 4: Create and save index
        print("\n[4/4] Creating FAISS index...")
        index = create_index(embeddings)
        
        # Save outputs
        os.makedirs(output_dir, exist_ok=True)
        
        # Save chunks (without embeddings for JSON serialization)
        chunks_for_json = []
        for chunk in chunks_with_embeddings:
            chunk_copy = {k: v for k, v in chunk.items() if k != "embedding"}
            chunks_for_json.append(chunk_copy)
        
        chunks_path = os.path.join(output_dir, CHUNKS_FILENAME)
        with open(chunks_path, "w") as f:
            json.dump(chunks_for_json, f, indent=2)
        print(f"  Saved chunks to {chunks_path}")
        
        # Save index
        index_path = save_index(index, output_dir)
        print(f"  Saved index to {index_path}")
        
        # Save metadata
        metadata = {
            "created_at": datetime.now().isoformat(),
            "repo_url": repo_path,
            "repo_path": str(actual_repo_path) if not is_github_url(repo_path) else str(cloned_path),
            "num_documents": len(docs),
            "num_chunks": len(chunks),
            "embedding_dimension": embeddings[0].shape[0] if embeddings else 0,
            "index_type": "IndexFlatIP",
            "output_dir": output_dir,
            "files": {
                "chunks": CHUNKS_FILENAME,
                "index": INDEX_FILENAME,
                "metadata": METADATA_FILENAME,
            },
        }
        
        metadata_path = os.path.join(output_dir, METADATA_FILENAME)
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"  Saved metadata to {metadata_path}")
        
        print("\n" + "=" * 60)
        print("INDEXING COMPLETE")
        print(f"  {len(docs)} documents → {len(chunks)} chunks → {len(embeddings)} embeddings")
        print("=" * 60)
        
        return metadata
        
    finally:
        # Clean up cloned repo if requested
        if cleanup and cloned_path is not None and cloned_path.exists():
            print(f"\nCleaning up cloned repository: {cloned_path}")
            cleanup_repo(cloned_path)


def search(
    query: str,
    index_path: str,
    chunks_path: str,
    k: int = 5,
    backend: str = "local",
    threshold: float = DEFAULT_THRESHOLD,
) -> List[Dict[str, Any]]:
    """
    Search the indexed documents for relevant chunks.
    
    Args:
        query: Search query string
        index_path: Path to the FAISS index file or directory
        chunks_path: Path to the chunks.json file
        k: Number of results to return
        backend: "mistral" or "local" for embedding
        threshold: Minimum similarity score (0.0-1.0)
    
    Returns:
        List of chunk dicts with added 'score' and 'distance' keys,
        sorted by relevance (best first)
    """
    # Load index
    index = load_index(index_path)
    
    # Load chunks
    with open(chunks_path, "r") as f:
        chunks = json.load(f)
    
    # Embed the query
    print(f"\nEmbedding query: '{query[:50]}...'")
    
    # Create a temporary chunk-like dict for embedding
    query_chunk = {"content": query, "chunk_id": "query", "path": "query"}
    
    try:
        from .embed import generate_embeddings
        query_embedding = generate_embeddings([query_chunk], backend=backend)[0]
    except Exception as e:
        print(f"  Error generating query embedding: {e}")
        raise
    
    print(f"  Query embedding shape: {query_embedding.shape}")
    
    # Search
    distances, indices = search_index(index, query_embedding, k)
    
    # Convert to list of results with scores
    results = []
    for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        chunk = chunks[idx].copy()
        # For IndexFlatIP with normalized embeddings: distance = cosine_similarity in [-1, 1]
        # Map to [0, 1] range: score = (distance + 1) / 2
        chunk["score"] = float(max(0.0, min(1.0, (dist + 1.0) / 2.0)))
        chunk["distance"] = float(dist)
        chunk["rank"] = i + 1
        
        # Apply threshold filter
        if chunk["score"] >= threshold:
            results.append(chunk)
    
    print(f"  Found {len(results)} results")
    for i, result in enumerate(results[:k]):
        print(f"    {i+1}. {result['chunk_id']} (score: {result['score']:.4f}) - {result['path']}")
    
    return results


def search_from_output_dir(
    query: str,
    output_dir: str = "data",
    k: int = 5,
    backend: str = "local",
    threshold: float = DEFAULT_THRESHOLD,
) -> List[Dict[str, Any]]:
    """
    Convenience function to search using an output directory.
    
    Args:
        query: Search query string
        output_dir: Directory containing index.faiss and chunks.json
        k: Number of results to return
        backend: "mistral" or "local" for embedding
        threshold: Minimum similarity score (0.0-1.0)
    
    Returns:
        List of result chunks with scores
    """
    index_path = os.path.join(output_dir, INDEX_FILENAME)
    chunks_path = os.path.join(output_dir, CHUNKS_FILENAME)
    
    return search(query, index_path, chunks_path, k, backend, threshold)


if __name__ == "__main__":
    # Example: run the full pipeline
    import tempfile
    
    # Use a temporary directory for testing
    with tempfile.TemporaryDirectory() as tmpdir:
        # Index some documents
        metadata = index_docs(
            repo_path="../platform-docs-public",
            output_dir=tmpdir,
            backend="local",
        )
        
        # Search
        results = search_from_output_dir(
            query="What is an embedding?",
            output_dir=tmpdir,
            k=3,
        )
        
        print("\nTop results:")
        for r in results:
            print(f"  [{r['score']:.4f}] {r['path']} - {r['chunk_id']}")
