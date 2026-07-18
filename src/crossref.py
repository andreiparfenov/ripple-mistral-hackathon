"""
crossref.py - Cross-reference maintenance for Ripple.

Provides:
- find_references: Find all places that reference a given text
- get_context: Get surrounding lines for context preview
"""

import os
from typing import List, Dict, Any


def find_references(
    selected_text: str,
    index: "faiss.Index",
    chunks: List[Dict[str, Any]],
    k: int = 20,
    threshold: float = 0.8,
) -> List[Dict[str, Any]]:
    """
    Find all references to a selected text across the indexed documents.
    
    Use case: "I'm changing THIS text → show me everywhere else to update"
    
    Args:
        selected_text: The text you're modifying/changing
        index: FAISS index of all document chunks
        chunks: List of all chunk dicts
        k: Max results to return per file
        threshold: Minimum similarity score (0.0-1.0)
    
    Returns:
        List of dicts, one per file:
        [
            {
                "path": "docs/api/keys.md",
                "chunks": [
                    {"content": "...", "line": 42, "score": 0.95},
                    {"content": "...", "line": 105, "score": 0.87}
                ],
                "total": 2,
                "avg_score": 0.91
            },
            ...
        ]
        Sorted by avg_score descending
    """
    from .search import search
    
    # Search for the selected text
    results = search(
        query=selected_text,
        index=index,
        chunks=chunks,
        k=k,
        threshold=threshold,
        backend="mistral"  # Use mistral for consistency
    )
    
    # Group by file path
    file_groups = {}
    for result in results:
        path = result.get("path", "")
        if path not in file_groups:
            file_groups[path] = {"chunks": [], "scores": []}
        
        chunk_info = {
            "content": result.get("content", ""),
            "line_number": result.get("line_number", 0),
            "score": result.get("score", 0),
            "chunk_id": result.get("chunk_id", ""),
        }
        file_groups[path]["chunks"].append(chunk_info)
        file_groups[path]["scores"].append(result.get("score", 0))
    
    # Build output list with averages
    output = []
    for path, data in file_groups.items():
        total = len(data["chunks"])
        avg_score = sum(data["scores"]) / total if total > 0 else 0
        
        # Sort chunks by score descending
        sorted_chunks = sorted(data["chunks"], key=lambda x: x["score"], reverse=True)
        
        output.append({
            "path": path,
            "chunks": sorted_chunks,
            "total": total,
            "avg_score": avg_score,
        })
    
    # Sort by avg_score descending
    output.sort(key=lambda x: x["avg_score"], reverse=True)
    
    return output


def get_context(
    path: str,
    line: int,
    repo_path: str = "../platform-docs-public",
    context_lines: int = 3,
) -> str:
    """
    Get context around a specific line in a file.
    
    Args:
        path: Relative path to the file
        line: Line number (1-indexed)
        repo_path: Path to the documentation repository
        context_lines: Number of lines before/after to include
    
    Returns:
        String containing ±context_lines around the target line,
        with line numbers prefixed
    """
    # Resolve the full file path
    full_path = os.path.join(repo_path, path)
    
    if not os.path.exists(full_path):
        return f"File not found: {full_path}"
    
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as e:
        return f"Error reading file: {e}"
    
    # Ensure line is within bounds
    line = max(1, min(line, len(lines)))
    
    # Calculate range
    start = max(0, line - 1 - context_lines)
    end = min(len(lines), line + context_lines)
    
    # Build context string with line numbers
    context = []
    for i, text in enumerate(lines[start:end], start=start + 1):
        marker = ">>> " if i == line else "    "
        context.append(f"{marker}{i:4d} | {text.rstrip()}")
    
    return "\n".join(context)


if __name__ == "__main__":
    # Example usage
    from .pipeline import index_docs
    from .index import load_index, create_index
    from .load_docs import load_all_docs
    from .chunk import chunk_all_docs
    from .embed import generate_embeddings
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a small test index
        docs = load_all_docs()
        chunks = chunk_all_docs(docs)
        embeddings = generate_embeddings(chunks[:50], backend="local")
        index = create_index(embeddings)
        
        # Test find_references
        references = find_references(
            "API key",
            index,
            chunks[:50],
            k=10,
            threshold=0.7
        )
        
        print(f"Found {len(references)} files with references to 'API key'")
        for ref in references:
            print(f"  {ref['path']} (avg score: {ref['avg_score']:.3f}, {ref['total']} chunks)")
            for chunk in ref['chunks'][:2]:
                print(f"    [{chunk['score']:.3f}] Line {chunk['line_number']}: {chunk['content'][:60]}...")
        
        # Test get_context
        if references:
            first_ref = references[0]
            first_chunk = first_ref['chunks'][0]
            context = get_context(
                path=first_ref['path'],
                line=first_chunk['line_number'],
                repo_path="../platform-docs-public"
            )
            print(f"\nContext preview:\n{context}")
