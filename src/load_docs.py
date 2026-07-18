"""
load_docs.py - Recursively find and parse all .md files from ../platform-docs-public

Outputs a list of dicts with content, path, and chunk_id metadata.
Preserves directory hierarchy in chunk metadata.
"""

import os
from pathlib import Path
import frontmatter
from typing import List, Dict, Any, Union


# Default path, can be changed with set_repo_path()
MD_PATH = None


def set_repo_path(path: Union[str, Path]) -> None:
    """Set the repository path for loading documents."""
    global MD_PATH
    MD_PATH = Path(path)


def find_markdown_files(root: Path = None) -> List[Path]:
    """Recursively find all .md files under root."""
    if root is None:
        if MD_PATH is None:
            raise ValueError("MD_PATH not set. Call set_repo_path() first.")
        root = MD_PATH
    md_files = []
    for entry in root.rglob("*.md"):
        if entry.is_file():
            md_files.append(entry)
    return md_files


def relative_path(filepath: Path) -> str:
    """Return the path relative to the docs repo root."""
    return str(filepath.relative_to(MD_PATH))


def parse_markdown(filepath: Path) -> Dict[str, Any]:
    """
    Parse a markdown file, extracting frontmatter and content.
    Returns a dict with 'content', 'frontmatter', 'path', and 'raw_lines' for line tracking.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()
    
    raw_content = "".join(raw_lines)
    parsed = frontmatter.loads(raw_content)
    
    # Count frontmatter lines to determine content start
    content_start_line = 1
    if parsed.metadata:
        # Count lines until we find the second '---'
        frontmatter_end = 0
        for i, line in enumerate(raw_lines):
            if line.strip() == "---":
                if frontmatter_end > 0:
                    content_start_line = i + 2  # Line after the closing ---
                    break
                else:
                    frontmatter_end += 1
    
    return {
        "path": relative_path(filepath),
        "frontmatter": dict(parsed.metadata) if parsed.metadata else {},
        "content": parsed.content,
        "raw_lines": raw_lines,
        "content_start_line": content_start_line,
    }


def extract_headings(content: str) -> List[str]:
    """
    Extract all headings (lines starting with #) from markdown content.
    Returns a list of heading texts (without the # prefix).
    """
    headings = []
    for line in content.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#"):
            # Remove leading # and space
            heading = stripped.lstrip("#").strip()
            if heading:
                headings.append(heading)
    return headings


def build_chunk_id(filepath: str, heading: str = None, index: int = 0) -> str:
    """
    Build a unique chunk ID from filepath, optional heading, and index.
    Format: <relative_path>:<heading_slug>:<index>
    """
    path_part = filepath.replace("/", "_").replace(".md", "")
    
    if heading:
        # Simple slugify: lowercase, replace spaces with underscores
        heading_slug = heading.lower().replace(" ", "_")
        return f"{path_part}:{heading_slug}:{index}"
    else:
        return f"{path_part}::{index}"


def load_all_docs() -> List[Dict[str, Any]]:
    """
    Main function: walk the repo, parse all .md files, return list of doc dicts.
    Each dict has: content (raw markdown string), path (relative path), chunk_id, and line info.
    """
    md_files = find_markdown_files(MD_PATH)
    
    docs = []
    for filepath in md_files:
        doc = parse_markdown(filepath)
        
        # Extract headings for potential chunking metadata
        headings = extract_headings(doc["content"])
        
        # For now, treat the entire file as one chunk
        # chunk.py will handle splitting into ~500-token chunks
        # Store content with line information for later chunking
        chunk = {
            "content": doc["content"],
            "path": doc["path"],
            "chunk_id": build_chunk_id(doc["path"], index=0),
            "frontmatter": doc["frontmatter"],
        }
        docs.append(chunk)
    
    return docs


if __name__ == "__main__":
    docs = load_all_docs()
    print(f"Loaded {len(docs)} markdown documents")
    for doc in docs[:5]:  # Print first 5 as sample
        print(f"  - {doc['path']} (chunk_id: {doc['chunk_id']})")
