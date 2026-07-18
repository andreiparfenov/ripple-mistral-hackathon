#!/usr/bin/env python3
"""
Test backend search without Streamlit UI.
This script tests the core search functionality directly.
"""
import os
import sys
import json

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.load_docs import load_all_docs
from src.chunk import chunk_all_docs
from src.pipeline import index_docs
from src.index import load_index, save_index, create_index, INDEX_FILENAME
from src.search import search, embed_query
from src.embed import generate_embeddings, embed_batch_mistral, get_api_key


def test_backend(use_existing_index=True):
    print("=" * 60)
    print("TESTING BACKEND ONLY")
    print("=" * 60)

    index = None
    chunks = []
    backend = "mistral"
    
    # Try to use existing index if available
    if use_existing_index:
        DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
        index_path = os.path.join(DATA_DIR, INDEX_FILENAME)
        chunks_path = os.path.join(DATA_DIR, "chunks.json")
        
        if os.path.exists(index_path) and os.path.exists(chunks_path):
            print("\n[1] Loading existing index and chunks from data/...")
            try:
                index = load_index(DATA_DIR)
                print(f"  Loaded index with {index.ntotal} vectors, dimension: {index.d}")
                
                with open(chunks_path, 'r') as f:
                    chunks = json.load(f)
                print(f"  Loaded {len(chunks)} chunks")
                
                # Detect backend from index dimension
                if index.d == 1024:
                    backend = "mistral"
                    print(f"  Detected backend: mistral (1024-dim)")
                elif index.d == 384:
                    backend = "local"
                    print(f"  Detected backend: local (384-dim)")
                else:
                    print(f"  Warning: Unknown dimension {index.d}, defaulting to mistral")
                    backend = "mistral"
            except Exception as e:
                print(f"  ERROR loading existing index: {e}")
                index = None
                chunks = []
    
    # If no existing index, build from scratch
    if index is None or len(chunks) == 0:
        print("\n[1] Building index from scratch...")
        
        # Load documents
        print("  [1a] Loading documents...")
        try:
            docs = load_all_docs()
            print(f"    Loaded {len(docs)} documents")
        except Exception as e:
            print(f"    ERROR loading docs: {e}")
            return

        # Chunk documents
        print("  [1b] Chunking documents...")
        try:
            chunks = chunk_all_docs(docs)
            print(f"    Created {len(chunks)} chunks")
        except Exception as e:
            print(f"    ERROR chunking: {e}")
            return

        # Generate embeddings
        print("  [1c] Generating embeddings...")
        try:
            embeddings = generate_embeddings(chunks, backend=backend)
            print(f"    Generated {len(embeddings)} embeddings")
        except Exception as e:
            print(f"    ERROR generating embeddings: {e}")
            return

        # Create index
        print("  [1d] Creating index...")
        try:
            index = create_index(embeddings)
            print(f"    Created index with {index.ntotal} vectors")
            print(f"    Index dimension: {index.d}")
        except Exception as e:
            print(f"    ERROR creating index: {e}")
            return

    # Test search
    print("\n[5] Testing search...")
    
    # ============================================================
    # OPTION 1: Original queries with lower threshold
    # ============================================================
    print(f"\n--- OPTION 1: Original queries with threshold=0.3 (backend={backend}) ---")
    test_queries_option1 = [
        "API keys must be 32 characters",
        "authentication",
        "embedding"
    ]

    for query in test_queries_option1:
        print(f"\n  Query: '{query}'")
        try:
            results = search(
                query=query,
                index=index,
                chunks=chunks,
                k=5,
                threshold=0.3,
                backend=backend
            )
            print(f"    Found {len(results)} results (threshold=0.3):")
            for i, r in enumerate(results[:3]):
                print(f"      {i+1}. [{r['score']:.4f}] {r.get('path', '?')}: {r.get('chunk_id', '?')}")
                print(f"         Content: {r['content'][:80]}...")
        except Exception as e:
            print(f"    ERROR: {e}")
    
    # ============================================================
    # OPTION 2: Better queries that actually exist in the docs
    # ============================================================
    print(f"\n--- OPTION 2: Queries that exist in documents (threshold=0.5, backend={backend}) ---")
    test_queries_option2 = [
        "API key",
        "text-embedding-3-small",
        "authentication_error"
    ]

    for query in test_queries_option2:
        print(f"\n  Query: '{query}'")
        try:
            results = search(
                query=query,
                index=index,
                chunks=chunks,
                k=5,
                threshold=0.5,
                backend=backend
            )
            print(f"    Found {len(results)} results (threshold=0.5):")
            for i, r in enumerate(results[:3]):
                print(f"      {i+1}. [{r['score']:.4f}] {r.get('path', '?')}: {r.get('chunk_id', '?')}")
                print(f"         Content: {r['content'][:80]}...")
        except Exception as e:
            print(f"    ERROR: {e}")
    
    # ============================================================
    # OPTION 3: Debug - show ALL top results without threshold filtering
    # ============================================================
    print(f"\n--- OPTION 3: Debug mode - ALL top-5 results (threshold=0.0, backend={backend}) ---")
    test_queries_option3 = [
        "API key",
        "authentication",
        "embedding"
    ]

    for query in test_queries_option3:
        print(f"\n  Query: '{query}'")
        try:
            results = search(
                query=query,
                index=index,
                chunks=chunks,
                k=5,
                threshold=0.0,  # No filtering - show all
                backend=backend
            )
            print(f"    Found {len(results)} results (threshold=0.0, showing all):")
            for i, r in enumerate(results[:5]):
                print(f"      {i+1}. [{r['score']:.4f}] {r.get('path', '?')}: {r.get('chunk_id', '?')}")
                print(f"         Content: {r['content'][:100]}...")
        except Exception as e:
            print(f"    ERROR: {e}")

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    # Set use_existing_index=False to force re-indexing
    test_backend(use_existing_index=True)
