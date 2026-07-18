#!/usr/bin/env python3
"""
app.py - Streamlit UI for Ripple's Documentation & Knowledge Consistency System.

Core features:
- Cross-reference: "I'm changing THIS text → show me everywhere else to update"
- Free-form query: "Explain this concept across all docs"
- AI explanations: Why each result matches
- AI suggestions: How to improve low-scoring matches

Run with: streamlit run app.py
Requires: pip install streamlit pyperclip mistralai
"""

import os
import asyncio
import streamlit as st
import pyperclip
from typing import List, Dict, Any, Optional

# Add src to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.crossref import find_references, get_context
from src.pipeline import index_docs
from src.index import load_index
from src.load_docs import load_all_docs
from src.chunk import chunk_all_docs
from src.embed import generate_embeddings, EmbeddingError


# AI helper functions
def get_explanation(chunk_id: str, chunk_content: str, query: str, api_key: str) -> str:
    """Get AI explanation for a single chunk."""
    prompt = f"Explain in one sentence why this text matches the query '{query}'. Be concise.\n\nText: {chunk_content[:500]}"
    return asyncio.run(call_mistral_small(prompt, api_key))


def get_suggestion(chunk_id: str, chunk_content: str, query: str, api_key: str) -> Dict[str, str]:
    """Get AI suggestion for a single chunk."""
    prompt = f"""Suggest an improved markdown version of this text that better matches the query '{query}'.

Current text:
{chunk_content[:500]}

Respond in this format:
---
[Improved markdown]
---
Explanation in 2-3 sentences: [Why this is better]
"""
    raw = asyncio.run(call_mistral_small(prompt, api_key))
    parts = raw.split("---")
    return {
        "text": parts[1].strip() if len(parts) >= 3 else raw,
        "explanation": parts[2].strip() if len(parts) >= 3 else ""
    }


# Page config
st.set_page_config(
    page_title="Ripple – Documentation & Knowledge Consistency",
    page_icon="🔗",
    layout="wide"
)

# Initialize index state
if "indexed" not in st.session_state:
    st.session_state.indexed = False


def load_or_create_index(repo_url: str = None):
    """Create or load Ripple index. Returns True on success."""
    index_path = os.path.abspath(os.path.join("data", "index.faiss"))
    chunks_path = os.path.abspath(os.path.join("data", "chunks.json"))
    
    if os.path.exists(index_path) and os.path.exists(chunks_path):
        st.session_state.indexed = True
        return True
    
    if not repo_url:
        st.session_state.indexing_status = "Please enter a GitHub repository URL in the sidebar"
        return None
    
    with st.spinner(f"Indexing {repo_url}... Please wait (this may take a minute)"):
        try:
            index_docs(repo_url, backend="mistral")
            st.session_state.indexed = True
            st.session_state.repo_url = repo_url
            st.session_state.indexing_status = f"Successfully indexed {repo_url}! Ready to search."
            return True
        except Exception as e:
            st.session_state.indexed = False
            st.session_state.indexing_status = f"Failed to index: {e}"
            st.error(f"Error: {e}")
            return None


def check_index_status():
    """Check if index files exist and update session state accordingly."""
    index_path = os.path.abspath(os.path.join("data", "index.faiss"))
    chunks_path = os.path.abspath(os.path.join("data", "chunks.json"))
    st.session_state.indexed = os.path.exists(index_path) and os.path.exists(chunks_path)


def get_score_color(score: float) -> str:
    """Return empty string (color indicators removed)."""
    return ""


async def call_mistral_small(prompt: str, api_key: str) -> str:
    """Call Mistral Small model via API."""
    try:
        from mistralai import Mistral
        client = Mistral(api_key=api_key)
        response = client.chat.complete(
            model="mistral-small-latest",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=200
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"


async def batch_explain(
    query: str,
    chunks: List[Dict[str, Any]],
    api_key: str
) -> List[str]:
    """Batch process explanations for chunks."""
    tasks = []
    for chunk in chunks:
        prompt = f"Explain in one sentence why this text matches the query '{query}'. Be concise."
        prompt += f"\n\nText: {chunk['content'][:500]}"
        tasks.append(call_mistral_small(prompt, api_key))
    return await asyncio.gather(*tasks)


async def batch_suggest(
    query: str,
    chunks: List[Dict[str, Any]],
    api_key: str
) -> List[Dict[str, str]]:
    """Batch process suggestions for chunks. Returns list of dicts with 'text' and 'explanation'."""
    tasks = []
    for chunk in chunks:
        if chunk['score'] >= 0.95:
            tasks.append(asyncio.to_thread(lambda: {"text": "No change required", "explanation": ""}))
        else:
            prompt = f"""Suggest an improved version of this markdown text that better matches the query '{query}'.

Current text:
{chunk['content'][:500]}

Respond in this exact format:
---
[Your improved markdown text here]
---
Explanation in 2-3 sentences: [Your explanation here]
"""
            tasks.append(call_mistral_small(prompt, api_key))
    
    # Process all raw responses and parse them
    raw_results = await asyncio.gather(*tasks)
    
    results = []
    for raw in raw_results:
        if isinstance(raw, dict):
            results.append(raw)
        else:
            # Parse the response
            parts = raw.split("---")
            if len(parts) >= 3:
                results.append({"text": parts[1].strip(), "explanation": parts[2].strip()})
            else:
                results.append({"text": raw, "explanation": ""})
    
    return results


# State for repo URL
if "repo_url" not in st.session_state:
    st.session_state.repo_url = ""
if "indexing_status" not in st.session_state:
    st.session_state.indexing_status = None
if "needs_indexing" not in st.session_state:
    st.session_state.needs_indexing = False

# Auto-detect existing index on startup
check_index_status()


# Title
st.title("Ripple – Documentation & Knowledge Consistency")
st.markdown("Index GitHub repos to find, understand, and improve documentation references")

# Sidebar
with st.sidebar:
    st.header("Settings")
    
    # Repository input
    repo_url = st.text_input(
        "GitHub Repository URL",
        placeholder="https://github.com/owner/repo",
        value=st.session_state.get("repo_url", ""),
        key="repo_input_app"
    )
    # Strip whitespace from URL to avoid issues
    repo_url = repo_url.strip()
    st.session_state.repo_url = repo_url
    
    if st.button("Index Repository", use_container_width=True):
        if repo_url and repo_url.strip():
            st.session_state.needs_indexing = True
            st.session_state.repo_url = repo_url
        else:
            st.session_state.indexing_status = "Please enter a GitHub repository URL"
    
    st.markdown("---")
    st.markdown("### Search Options")
    
    threshold = st.slider("Minimum score", 0.0, 1.0, 0.8, 0.05)
    max_results = st.slider("Max results per file", 1, 50, 15, 1)
    
    st.markdown("---")
    
    # Mode selection
    mode = st.radio(
        "Input Mode",
        ["Paste text to find", "Free-form query"],
        horizontal=True
    )
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    **Modes:**
    - **Paste text:** Find all references to exact text
    - **Free-form:** Search for concept, get AI explanations
    
    **Features:**
    - AI explains why each result matches
    - AI suggests improvements for low-scoring matches
    - Click COPY to get file:line location
    - Supports GitHub URLs, short form (owner/repo), or local paths
    """)

# Main content - Input

# Debug: show session state
# st.write(f"Debug: indexed={st.session_state.get('indexed')}, needs_indexing={st.session_state.get('needs_indexing')}, repo_url={st.session_state.get('repo_url')}")

# Show indexing status in main area and handle indexing
if st.session_state.get("indexing_status"):
    st.info(st.session_state.indexing_status)

# Handle indexing if requested
if st.session_state.get("needs_indexing"):
    repo_url = st.session_state.get("repo_url")
    # Extra safety: strip whitespace from session state URL
    repo_url = repo_url.strip()
    st.markdown(f"### Indexing: {repo_url}")  # Always show this
    st.markdown("*Please wait, this may take a minute...*")
    
    # Reset indexed flag since we're creating a new index
    st.session_state.indexed = False
    with st.spinner(f"Indexing..."):
        try:
            index_docs(repo_url, backend="mistral")
            st.session_state.indexed = True
            st.session_state.needs_indexing = False
            st.session_state.indexing_status = f"Successfully indexed {repo_url}! Ready to search."
        except Exception as e:
            st.session_state.indexed = False
            st.session_state.needs_indexing = False
            st.session_state.indexing_status = f"Failed to index: {e}"
            st.error(f"Error: {e}")
            st.error("Please make sure MISTRAL_API_KEY is set if using Mistral backend")

if mode == "Paste text to find":
    st.markdown("### Paste the text you're changing")
    user_input = st.text_area(
        "Selected text",
        placeholder="Paste the text you're modifying...",
        height=100,
    )
else:
    st.markdown("### What are you editing?")
    user_input = st.text_area(
        "Query",
        placeholder="I want to edit the API key authentication explanation...",
        height=100,
    )

# Search button
col1, col2, col3 = st.columns([1, 1, 1])

with col2:
    search_clicked = st.button(
        "Find & Explain",
        use_container_width=True,
        type="primary"
    )

# Handle search
if search_clicked:
    if not st.session_state.indexed:
        st.warning("Please index documents first by clicking 'Index Docs' in the sidebar")
    else:
        with st.spinner("Searching and analyzing..."):
            try:
                index = load_index("data")
                # Load chunks from the saved file (must match the index)
                import json
                with open(os.path.join("data", "chunks.json"), "r") as f:
                    chunks = json.load(f)
                
                if mode == "Paste text to find":
                    references = find_references(
                        selected_text=user_input,
                        index=index,
                        chunks=chunks,
                        k=max_results,
                        threshold=threshold
                    )
                else:
                    from src.search import search
                    results = search(
                        query=user_input,
                        index=index,
                        chunks=chunks,
                        k=max_results,
                        threshold=threshold,
                        backend="mistral"
                    )
                    # Convert to references format
                    references = []
                    file_groups = {}
                    for result in results:
                        path = result.get("path", "")
                        if path not in file_groups:
                            file_groups[path] = {"chunks": [], "scores": []}
                        file_groups[path]["chunks"].append(result)
                        file_groups[path]["scores"].append(result.get("score", 0))
                    
                    for path, data in file_groups.items():
                        total = len(data["chunks"])
                        avg_score = sum(data["scores"]) / total if total > 0 else 0
                        sorted_chunks = sorted(data["chunks"], key=lambda x: x["score"], reverse=True)
                        references.append({
                            "path": path,
                            "chunks": sorted_chunks,
                            "total": total,
                            "avg_score": avg_score,
                        })
                    references.sort(key=lambda x: x["avg_score"], reverse=True)
                
                st.session_state.references = references
                st.session_state.last_query = user_input
                st.session_state.mode = mode
                
            except EmbeddingError as e:
                st.error(f"Search error: {e}")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

# Display results
if "references" in st.session_state and st.session_state.references:
    st.markdown("---")
    
    mode_label = "text" if st.session_state.mode == "Paste text to find" else "query"
    
    st.markdown(f"### Found {len(st.session_state.references)} files referencing: _'{st.session_state.last_query}'_")
    
    # Check for API key for Mistral Small
    mistral_api_key = os.environ.get("MISTRAL_API_KEY", None)
    use_ai = mistral_api_key is not None
    
    # Initialize AI storage in session state if not present
    if "ai_explanations" not in st.session_state:
        st.session_state.ai_explanations = {}
    if "ai_suggestions" not in st.session_state:
        st.session_state.ai_suggestions = {}
    
    chunk_counter = 0
    
    for ref in st.session_state.references:
        with st.expander(
            f"{ref['path']} – Avg score: {ref['avg_score']:.3f} ({ref['total']} matches)",
            expanded=True
        ):
            for chunk in ref['chunks']:
                col_a, col_b, col_c = st.columns([4, 1, 1])
                
                with col_a:
                    st.markdown(f"**Score:** `{chunk['score']:.3f}`")
                    st.markdown(f"**Chunk:** `{chunk['chunk_id']}`")
                    
                    with st.expander("Original Content"):
                        st.code(chunk['content'][:500] + ("..." if len(chunk['content']) > 500 else ""), language="markdown")
                    
                    # Create placeholder for AI results to prevent layout shift
                    ai_results_placeholder = st.empty()
                    
                    if use_ai and chunk.get('score', 0) > 0.750:
                        col_ai1, col_ai2 = st.columns(2)
                        with col_ai1:
                            if st.button(f"Explain", key=f"explain_{chunk['chunk_id']}"):
                                if chunk['chunk_id'] not in st.session_state.ai_explanations:
                                    with st.spinner("Generating explanation..."):
                                        st.session_state.ai_explanations[chunk['chunk_id']] = get_explanation(
                                            chunk['chunk_id'], chunk['content'], st.session_state.last_query, mistral_api_key
                                        )
                        with col_ai2:
                            if st.button(f"Suggest", key=f"suggest_{chunk['chunk_id']}"):
                                if chunk['chunk_id'] not in st.session_state.ai_suggestions:
                                    with st.spinner("Generating suggestion..."):
                                        st.session_state.ai_suggestions[chunk['chunk_id']] = get_suggestion(
                                            chunk['chunk_id'], chunk['content'], st.session_state.last_query, mistral_api_key
                                        )
                        
                        # Display AI results in placeholder
                        with ai_results_placeholder.container():
                            if chunk['chunk_id'] in st.session_state.ai_explanations:
                                st.markdown(f"**Why matched:** {st.session_state.ai_explanations[chunk['chunk_id']]}")
                            if chunk['chunk_id'] in st.session_state.ai_suggestions:
                                sugg = st.session_state.ai_suggestions[chunk['chunk_id']]
                                with st.expander("Suggested Edit"):
                                    st.code(sugg["text"], language="markdown")
                                    if sugg.get("explanation"):
                                        st.markdown(f"_{sugg['explanation']}_")
                    else:
                        # Clear the placeholder if AI is not available or score too low
                        ai_results_placeholder.empty()
                        

                
                with col_b:
                    line_num = chunk.get('line_number', '?')
                    st.markdown(f"**Line:** `{line_num}`")
                
                with col_c:
                    if st.button(f"COPY", key=f"copy_{ref['path']}_{chunk['chunk_id']}"):
                        location = f"{ref['path']}:{line_num}"
                        pyperclip.copy(location)
                        st.toast(f"Copied: {location}")
                        
                        if line_num != '?':
                            try:
                                context = get_context(ref['path'], line_num)
                                with st.expander("Context"):
                                    st.code(context, language="markdown")
                            except Exception as e:
                                st.warning(f"Could not load context: {e}")
                
                chunk_counter += 1
    
    st.markdown("---")
    total_matches = sum(r['total'] for r in st.session_state.references)
    st.success(f"Search complete. {total_matches} total matches across {len(st.session_state.references)} files.")
    
    if not use_ai:
        st.info("**Tip:** Set `MISTRAL_API_KEY` environment variable to enable AI explanations and suggestions.")

# Footer
st.markdown("---")
st.markdown("""
### Use cases
- **"Embeddings are vector representations of text that capture semantic meaning"** → Paste text mode
- **"I want to update the embeddings definition. Find all occurrences"** → Free-form query mode
- **"I changed the API endpoint. Find all docs that reference it"** → Free-form query mode

### AI assistance
- **Explain button:** Get explanation for a specific reference (only for confidence > 0.750)
- **Suggest button:** Get improved markdown with explanation (only for confidence > 0.750)
- LLM generates on-demand per reference. Click when you need it
- Requires `MISTRAL_API_KEY` for Mistral Small model
""")