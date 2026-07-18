#!/usr/bin/env python3
"""
cli.py - Command-line interface for Ripple's Documentation & Knowledge Consistency System.

Usage:
    python src/cli.py --query "embeddings" --repo ../platform-docs-public
    python src/cli.py --query "function calling" --backend mistral
    python src/cli.py --index --repo ../platform-docs-public --output data/my_index
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

from .pipeline import index_docs, search_from_output_dir
from .index import load_index
from .embed import EmbeddingError


DEFAULT_REPO = "../platform-docs-public"
DEFAULT_OUTPUT = "data"
DEFAULT_BACKEND = "local"
DEFAULT_K = 5


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ripple - Documentation & Knowledge Consistency System"
    )
    
    # Indexing mode
    parser.add_argument(
        "--index",
        action="store_true",
        help="Index documents only (don't search)"
    )
    
    # Query mode
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Search query string"
    )
    
    parser.add_argument(
        "--repo", "-r",
        type=str,
        default=DEFAULT_REPO,
        help=f"Path to documentation repository (default: {DEFAULT_REPO})"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=DEFAULT_OUTPUT,
        help=f"Output directory for index (default: {DEFAULT_OUTPUT})"
    )
    
    parser.add_argument(
        "--backend", "-b",
        type=str,
        default=DEFAULT_BACKEND,
        choices=["mistral", "local"],
        help=f"Embedding backend: 'mistral' (API) or 'local' (default: {DEFAULT_BACKEND})"
    )
    
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"Number of results to return (default: {DEFAULT_K})"
    )
    
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.7,
        help="Minimum similarity score (0.0-1.0, default: 0.7)"
    )
    
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-indexing even if index exists"
    )
    
    return parser.parse_args()


def ensure_index(repo_path: str, output_dir: str, backend: str, force: bool = False) -> bool:
    """
    Check if index exists, create if not (or if force=True).
    Returns True if index was created, False if it already existed.
    """
    index_path = os.path.join(output_dir, "index.faiss")
    chunks_path = os.path.join(output_dir, "chunks.json")
    
    if os.path.exists(index_path) and os.path.exists(chunks_path) and not force:
        print(f"  Using existing index in {output_dir}")
        return False
    
    print(f"  Indexing {repo_path}...")
    index_docs(repo_path, output_dir=output_dir, backend=backend)
    return True


def run_search(query: str, output_dir: str, backend: str, k: int, threshold: float):
    """Run a search query against the indexed data."""
    try:
        results = search_from_output_dir(
            query=query,
            output_dir=output_dir,
            k=k,
            backend=backend
        )
        
        if not results:
            print(f"  No results found for: '{query}'")
            return
        
        print(f"\n  Found {len(results)} results for: '{query}'")
        print("  " + "-" * 60)
        
        for i, result in enumerate(results, 1):
            path = result.get("path", "unknown")
            score = result.get("score", 0)
            chunk_id = result.get("chunk_id", "")
            
            # Truncate content for display
            content = result.get("content", "")[:120]
            if len(result.get("content", "")) > 120:
                content += "..."
            
            print(f"  {i}. [{score:.3f}] {path}")
            print(f"     Chunk: {chunk_id}")
            print(f"     Content: {content}")
            print()
        
    except EmbeddingError as e:
        print(f"  Error: {e}")
        sys.exit(1)


def main():
    args = parse_args()
    
    # Resolve paths
    repo_path = os.path.abspath(args.repo)
    output_dir = os.path.abspath(args.output)
    
    if not args.index and not args.query:
        print("Error: Specify either --index or --query")
        print("  --index: Create index only")
        print("  --query: Search indexed documents")
        sys.exit(1)
    
    if args.index:
        print("=" * 70)
        print("  RIPPLE - Indexing Mode")
        print("=" * 70)
        ensure_index(repo_path, output_dir, args.backend, force=args.force)
        print(f"\n  Index saved to: {output_dir}")
        print(f"  Files: index.faiss, chunks.json, metadata.json")
    
    if args.query:
        print("=" * 70)
        print("  RIPPLE - Search Mode")
        print("=" * 70)
        
        # Ensure index exists
        ensure_index(repo_path, output_dir, args.backend, force=args.force)
        
        print(f"\n  Backend: {args.backend}")
        print(f"  Top-k: {args.k}")
        print(f"  Threshold: {args.threshold}")
        
        run_search(
            query=args.query,
            output_dir=output_dir,
            backend=args.backend,
            k=args.k,
            threshold=args.threshold
        )


if __name__ == "__main__":
    main()
