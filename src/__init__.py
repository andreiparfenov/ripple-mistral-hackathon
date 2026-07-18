"""
Ripple - Semantic cross-reference engine for documentation / learning materials.
"""

from .load_docs import load_all_docs
from .chunk import chunk_all_docs, chunk_document
from .embed import generate_embeddings, add_embeddings_to_chunks, EmbeddingError
from .index import create_index, save_index, load_index, search_index
from .pipeline import index_docs, search, search_from_output_dir

__all__ = [
    "load_all_docs",
    "chunk_all_docs",
    "chunk_document",
    "generate_embeddings",
    "add_embeddings_to_chunks",
    "EmbeddingError",
    "create_index",
    "save_index",
    "load_index",
    "search_index",
    "index_docs",
    "search",
    "search_from_output_dir",
]
