# Ripple - Semantic Cross-Reference Engine

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)

**Ripple** is a semantic search and cross-reference engine designed for documentation repositories. It helps you:

- **Find where text appears** across your documentation (cross-reference mode)
- **Search by concept** using semantic similarity (free-form query mode)
- **Get AI explanations** for why search results match your query
- **Receive AI suggestions** to improve documentation clarity
- **Index GitHub repositories** with a single click

## Features

### Core Capabilities

| Feature | Description |
|---------|-------------|
| **Cross-Reference Search** | Paste exact text to find all occurrences across your docs |
| **Semantic Search** | Search by concept, not just keywords |
| **AI Explanations** | Mistral Small explains why each result matches |
| **AI Suggestions** | Get improved markdown versions of low-scoring matches |
| **GitHub Integration** | Index any GitHub repository directly |
| **Local & Cloud Modes** | Use local embeddings (offline) or Mistral API (faster) |

### Use Cases

- **"I renamed this function – where else is it mentioned?"** → Use Paste text mode
- **"Explain RAG to a beginner"** → Use Free-form query mode
- **"Find all tutorials that need updating"** → Use Free-form query mode
- **"Show me all references to API key authentication"** → Use Paste text or Query mode

## Quick Start

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)
- Git (for cloning repositories)

### Installation

1. **Clone this repository:**
   ```bash
   git clone https://github.com/your-org/ripple.git
   cd ripple
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   This installs:
   - `streamlit` - Web UI framework
   - `mistralai` - Mistral API client
   - `sentence-transformers` - Local embedding generation
   - `faiss-cpu` - Vector similarity search
   - `numpy` - Numerical operations
   - `python-frontmatter` - Markdown frontmatter parsing
   - `python-dotenv` - Environment variable management
   - `pyperclip` - Copy to clipboard functionality
   - `requests` - HTTP requests
   - `networkx`, `matplotlib` - Graph visualization

### Environment Setup

For **Mistral API features** (embeddings and AI explanations/suggestions):

```bash
export MISTRAL_API_KEY=your_mistral_api_key_here
```

Add this to your shell profile (`~/.bashrc`, `~/.zshrc`, or `~/.profile`) or create a `.env` file:

```bash
echo "MISTRAL_API_KEY=your_key" > .env
```

> **Note:** The local mode (sentence-transformers) works without an API key but is slower.

## Running Ripple

### Option 1: Streamlit Web UI (Recommended)

**Full-featured UI with AI explanations and suggestions:**
```bash
streamlit run app.py
```



Then open your browser to `http://localhost:8501`

### Option 2: Command Line Interface

**Index a repository:**
```bash
python src/cli.py --index --repo ../platform-docs-public --output data/my_index --backend local
```

**Search indexed documents:**
```bash
python src/cli.py --query "What is RAG?" --output data/my_index --backend local
```

**Index and search in one command:**
```bash
python src/cli.py --index --query "embedding API" --repo ../my-docs --backend mistral
```

### Option 3: Python API (Programmatic Usage)

```python
import sys
sys.path.insert(0, 'src')

from src.pipeline import index_docs, search_from_output_dir

# Index documents
index_docs(
    repo_path="../platform-docs-public",
    output_dir="data/my_index",
    backend="local"  # or "mistral"
)

# Search
results = search_from_output_dir(
    query="What is an embedding?",
    output_dir="data/my_index",
    backend="local",
    k=5,
    threshold=0.7
)

for result in results:
    print(f"Score: {result['score']:.3f}")
    print(f"Path: {result['path']}")
    print(f"Content: {result['content'][:100]}...")
    print()
```

## Configuration Options

### Backend Selection

| Backend | Model | Pros | Cons | API Key Required |
|---------|-------|------|------|-------------------|
| `local` | `all-MiniLM-L6-v2` | Offline, free | Slower, ~80MB model | No |
| `mistral` | `mistral-embed` | Faster, higher quality | Requires API key, rate limits | Yes |

### Command Line Arguments

```bash
# Index mode
python src/cli.py --index \
  --repo ../my-docs \
  --output data/index \
  --backend mistral \
  --force  # Re-index even if exists

# Search mode
python src/cli.py --query "function calling" \
  --repo ../my-docs \
  --output data/index \
  --backend mistral \
  --k 10 \
  --threshold 0.7
```

### Streamlit UI Settings

When running the Streamlit app, use the sidebar to configure:

- **Repository URL**: GitHub URL (full or `owner/repo` format) or local path
- **Embedding Backend**: `local` or `mistral`
- **Minimum Score**: Filter results by similarity (0.0 - 1.0)
- **Max Results**: Number of results to display per file
- **Input Mode**: Choose between "Paste text to find" or "Free-form query"

## Project Structure

```
ripple/
├── app.py              # Main Streamlit UI with AI features
├── requirements.txt    # Python dependencies
├── src/
│   ├── __init__.py     # Package exports
│   ├── chunk.py        # Document chunking logic
│   ├── cli.py          # Command-line interface
│   ├── crossref.py     # Cross-reference search
│   ├── embed.py        # Embedding generation (Mistral & local)
│   ├── github_repo.py  # GitHub repository cloning
│   ├── index.py        # FAISS index management
│   ├── load_docs.py    # Markdown document loading
│   ├── pipeline.py     # End-to-end indexing & search pipeline
│   └── search.py       # Semantic search implementation
├── data/               # Output directory for indexes (created at runtime)
├── test_backend.py     # Backend functionality tests
└── README.md           # This file
```

## How It Works

### Pipeline Overview

```
GitHub Repo / Local Docs
        ↓
  1. Load Documents (load_docs.py)
        ↓
  2. Chunk Documents (chunk.py)
        ↓
  3. Generate Embeddings (embed.py)
        ↓
  4. Create FAISS Index (index.py)
        ↓
  5. Save to data/ directory
        ↓
Search Query → Embed → FAISS Search → Results
```

### Embedding Flow

1. **Document Loading**: Recursively finds and parses all `.md` files
2. **Chunking**: Splits documents into ~500-token chunks for better granularity
3. **Embedding**: Converts text chunks to vector embeddings
   - Local: `all-MiniLM-L6-v2` (384-dimensional)
   - Mistral: `mistral-embed` (1024-dimensional)
4. **Indexing**: Stores embeddings in FAISS IndexFlatIP for efficient similarity search
5. **Search**: Embeds query, finds nearest neighbors, returns ranked results

### AI Features

- **Explain**: Uses Mistral Small to generate one-sentence explanations of why a chunk matches
- **Suggest**: Uses Mistral Small to suggest improved markdown for low-scoring matches
- Requires `MISTRAL_API_KEY` environment variable
- Buttons appear in UI for on-demand AI analysis (scores > 0.750)

## Models & APIs

### Embedding Models

| Model | Provider | Dimension | Usage |
|-------|----------|-----------|-------|
| `all-MiniLM-L6-v2` | Sentence Transformers | 384 | Local backend |
| `mistral-embed` | Mistral AI | 1024 | Mistral backend |

### LLM Models (for explanations & suggestions)

| Model | Provider | Usage |
|-------|----------|-------|
| `mistral-small-latest` | Mistral AI | AI explanations, suggestions |

## Data Output

Indexing creates the following files in the `data/` directory:

```
data/
├── index.faiss       # FAISS vector index
├── chunks.json       # Document chunks with metadata (no embeddings)
└── metadata.json     # Index metadata (timestamps, counts, config)
```

## Color Coding (UI)

Results are color-coded by similarity score:

- 🟢 **Green**: Score ≥ 0.9 (High confidence match)
- 🟡 **Yellow**: Score 0.7 - 0.9 (Good match)
- 🔴 **Red**: Score < 0.7 (Weak match, may need review)

## Tips & Best Practices

### For Better Results

1. **Use specific queries**: "API key authentication" > "authentication"
2. **Try both modes**: Use "Paste text" for exact matches, "Free-form" for concepts
3. **Adjust threshold**: Lower threshold (0.5-0.7) for broader results, higher (0.8+) for precision
4. **Use local mode for testing**: Doesn't require API key, good for development
5. **Use Mistral mode for production**: Faster and higher quality embeddings

### Performance Considerations

- **Local mode**: ~80MB model download on first run, slower embedding generation
- **Mistral mode**: API calls have rate limits (~1 request per second), faster overall
- **Index size**: ~1000 documents → ~1-2 minutes to index (local mode)
- **Search speed**: < 1 second for most queries regardless of index size

### Memory Requirements

- Local embeddings: ~80MB for model + memory for embeddings
- Mistral embeddings: No local model, but stores 1024-dim vectors
- FAISS index: ~4 bytes per dimension per vector
  - 10,000 docs with 384-dim embeddings: ~15MB
  - 10,000 docs with 1024-dim embeddings: ~40MB

## Troubleshooting

### Common Issues

**"MISTRAL_API_KEY not found"**
```bash
export MISTRAL_API_KEY=your_key_here
# Or create .env file:
echo "MISTRAL_API_KEY=your_key" > .env
```

**"sentence-transformers not installed"**
```bash
pip install sentence-transformers
```

**"faiss not found"**
```bash
# On macOS:
pip install faiss-cpu

# On Linux (with CUDA):
pip install faiss-gpu  # Requires NVIDIA GPU and CUDA
```

**"No results found"**
- Try lowering the threshold in the UI or CLI
- Check that documents were indexed successfully
- Verify the repository path is correct
- Try a different query

**"Rate limited" (Mistral API)**
- Wait a few seconds and retry
- The app automatically handles retries with exponential backoff
- Consider using local mode for development

### Debug Mode

For detailed logging, run with verbose output:

```bash
python src/cli.py --index --repo ../my-docs --backend local -v
```

Or check the Streamlit app's terminal output for pipeline logs.

## Development

### Running Tests

```bash
# Test backend functionality
python test_backend.py

# Test indexing
python test_index_github.py
```

### Project Layout for Contributors

```
ripple/
├── app.py              # Main UI - AI features
├── requirements.txt    # Dependencies
├── src/
│   ├── chunk.py        # Chunking algorithms
│   ├── cli.py          # CLI entry point
│   ├── crossref.py     # Cross-reference logic
│   ├── embed.py        # Embedding providers
│   ├── github_repo.py  # GitHub integration
│   ├── index.py        # FAISS index wrapper
│   ├── load_docs.py    # Document loaders
│   ├── pipeline.py     # Main orchestration
│   └── search.py       # Search algorithms
└── data/               # Runtime data
```

### Adding New Features

1. **New document types**: Add parser in `load_docs.py`
2. **New embedding models**: Add backend in `embed.py`
3. **New search algorithms**: Modify `search.py`
4. **New UI features**: Modify `app.py`

## License

MIT License - See LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

## Acknowledgments

- [Mistral AI](https://mistral.ai) - For the embedding API and LLM capabilities
- [FAISS](https://github.com/facebookresearch/faiss) - Efficient similarity search
- [Sentence Transformers](https://www.sbert.net) - Local embedding generation
- [Streamlit](https://streamlit.io) - Web UI framework

## Contact

For questions or issues, please open a GitHub issue or contact the maintainers.

---

**Ripple** - Making documentation searchable, understandable, and maintainable.

*Built with ❤️ for developers and technical writers.*
