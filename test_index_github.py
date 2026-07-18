#!/usr/bin/env python3
"""Test indexing from GitHub."""

import sys
import tempfile
sys.path.insert(0, '/Users/aparfenov/Documents/mistral-vibe-hackathon/ripple/src')

from pipeline import index_docs, is_github_url

print("Testing GitHub URL detection...")
print(f"  'https://github.com/owner/repo' -> {is_github_url('https://github.com/owner/repo')}")
print(f"  '../platform-docs-public' -> {is_github_url('../platform-docs-public')}")
print(f"  'owner/repo' -> {is_github_url('owner/repo')}")

print("\nTesting indexing from GitHub...")
# Use a small repo with markdown files
# Note: This will actually download and index the repo
try:
    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"  Indexing to: {tmpdir}")
        metadata = index_docs(
            repo_path="mistralai/mistral-src",  # Small repo
            output_dir=tmpdir,
            backend="local",
            cleanup=False  # Keep for inspection
        )
        print(f"  SUCCESS! Indexed {metadata.get('num_documents', 0)} docs, {metadata.get('num_chunks', 0)} chunks")
except Exception as e:
    print(f"  ERROR: {e}")
    import traceback
    traceback.print_exc()
