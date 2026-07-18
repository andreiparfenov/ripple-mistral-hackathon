"""
chunk.py - Split documentation into ~500-token chunks with metadata.

Each chunk retains: file path, heading context, chunk index within file.
"""

from typing import List, Dict, Any
import re

# Approximate token count: assume ~4 characters per token on average
# This is a rough estimate; for more accuracy, use a proper tokenizer
TOKENS_PER_CHAR = 0.25
TARGET_CHUNK_TOKENS = 500
TARGET_CHUNK_CHARS = int(TARGET_CHUNK_TOKENS / TOKENS_PER_CHAR)


def count_tokens(text: str) -> int:
    """
    Estimate token count for text.
    Uses a simple character-based approximation.
    For production, replace with actual tokenizer (e.g., from transformers).
    """
    return int(len(text) * TOKENS_PER_CHAR)


def split_by_headings(content: str, raw_lines: List[str] = None, start_line: int = 1) -> List[Dict[str, Any]]:
    """
    Split content into sections based on markdown headings.
    Returns list of dicts with 'content', 'heading', 'level', and 'start_line'.
    
    Args:
        content: The markdown content to split
        raw_lines: Optional original lines for accurate line tracking
        start_line: The starting line number for this content
    """
    sections = []
    current_heading = None
    current_level = 0
    current_content = []
    current_start_line = start_line
    
    lines = content.split("\n")
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        actual_line_num = start_line + i
        
        # Check if line is a heading
        heading_match = re.match(r"^(#+)\s+(.+)", stripped)
        if heading_match:
            # Save previous section if it has content
            if current_content:
                sections.append({
                    "content": "\n".join(current_content),
                    "heading": current_heading,
                    "level": current_level,
                    "start_line": current_start_line,
                })
            
            # Start new section
            current_heading = heading_match.group(2)
            current_level = len(heading_match.group(1))
            current_content = [line]  # Include the heading line itself
            current_start_line = actual_line_num
        else:
            current_content.append(line)
    
    # Don't forget the last section
    if current_content:
        sections.append({
            "content": "\n".join(current_content),
            "heading": current_heading,
            "level": current_level,
            "start_line": current_start_line,
        })
    
    return sections


def split_large_section(content: str, heading: str = None, base_chunk_id: str = "", start_line: int = 1) -> List[Dict[str, Any]]:
    """
    Split a large content section into ~500-token chunks.
    Preserves heading context and line number in metadata.
    """
    chunks = []
    remaining = content
    remaining_lines = content.split("\n")
    chunk_index = 0
    current_line = start_line
    
    while len(remaining) > 0:
        # Determine how much we can take
        if len(remaining) <= TARGET_CHUNK_CHARS:
            # Take the rest
            chunk_content = remaining
            remaining = ""
            chunk_lines = remaining_lines
            remaining_lines = []
        else:
            # Find the last sentence boundary before TARGET_CHUNK_CHARS
            cutoff = TARGET_CHUNK_CHARS
            
            # Look for a paragraph break (double newline) first
            para_break = remaining.rfind("\n\n", 0, cutoff)
            if para_break > 0:
                cutoff = para_break + 2  # Include the newline
            else:
                # Look for single newline
                single_break = remaining.rfind("\n", 0, cutoff)
                if single_break > 0:
                    cutoff = single_break + 1
                # Else: hard cutoff (mid-sentence, but rare)
            
            chunk_content = remaining[:cutoff]
            remaining = remaining[cutoff:]
            
            # Determine how many lines are in this chunk
            char_count = 0
            chunk_end_idx = 0
            for i, line in enumerate(remaining_lines):
                line_len = len(line) + 1  # +1 for newline
                if char_count + line_len <= cutoff:
                    char_count += line_len
                    chunk_end_idx = i + 1
                else:
                    break
            
            chunk_lines = remaining_lines[:chunk_end_idx]
            remaining_lines = remaining_lines[chunk_end_idx:]
        
        chunk_id = f"{base_chunk_id}:{chunk_index}" if base_chunk_id else f"chunk:{chunk_index}"
        
        chunks.append({
            "content": chunk_content.strip(),
            "heading": heading,
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "line_number": current_line,
        })
        
        # Update line number for next chunk
        current_line += len(chunk_lines)
        chunk_index += 1
    
    return chunks


def chunk_document(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Take a document dict (from load_docs.py) and split it into chunks.
    
    Strategy:
    1. Split by headings first (semantic boundaries)
    2. Split any section > 500 tokens into sub-chunks
    
    Each output chunk has: content, path, chunk_id, heading (optional), chunk_index, line_number
    """
    content = doc["content"]
    path = doc["path"]
    base_chunk_id = path.replace("/", "_").replace(".md", "")
    content_start_line = doc.get("content_start_line", 1)
    
    # First, split by headings
    sections = split_by_headings(content, start_line=content_start_line)
    
    all_chunks = []
    section_index = 0
    
    for section in sections:
        section_content = section["content"]
        heading = section["heading"]
        section_start_line = section.get("start_line", content_start_line)
        
        # Check if this section needs further splitting
        token_count = count_tokens(section_content)
        
        if token_count <= TARGET_CHUNK_TOKENS:
            # Section fits in one chunk
            heading_slug = heading.lower().replace(" ", "_").replace("#", "") if heading else "intro"
            chunk = {
                "content": section_content.strip(),
                "path": path,
                "chunk_id": f"{base_chunk_id}:{heading_slug}:{section_index}",
                "heading": heading,
                "chunk_index": section_index,
                "line_number": section_start_line,
            }
            all_chunks.append(chunk)
        else:
            # Split this large section
            heading_slug = heading.lower().replace(" ", "_").replace("#", "") if heading else "section"
            section_base_id = f"{base_chunk_id}:{heading_slug}"
            
            sub_chunks = split_large_section(
                section_content, 
                heading=heading, 
                base_chunk_id=section_base_id,
                start_line=section_start_line
            )
            
            for sub_chunk in sub_chunks:
                chunk = {
                    "content": sub_chunk["content"],
                    "path": path,
                    "chunk_id": sub_chunk["chunk_id"],
                    "heading": heading,
                    "chunk_index": sub_chunk["chunk_index"],
                    "line_number": sub_chunk.get("line_number", section_start_line),
                }
                all_chunks.append(chunk)
        
        section_index += 1
    
    return all_chunks


def chunk_all_docs(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Process a list of documents and return all chunks.
    """
    all_chunks = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
    return all_chunks


if __name__ == "__main__":
    # Example usage (would need load_docs to be imported)
    from load_docs import load_all_docs
    
    docs = load_all_docs()
    chunks = chunk_all_docs(docs)
    
    print(f"Split {len(docs)} documents into {len(chunks)} chunks")
    for chunk in chunks[:5]:
        token_count = count_tokens(chunk["content"])
        print(f"  - {chunk['chunk_id']} ({token_count} tokens) from {chunk['path']}")
