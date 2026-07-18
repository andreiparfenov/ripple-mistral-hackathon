# Ripple - Documentation & Knowledge Consistency System

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)

**Ripple** is a Documentation & Knowledge Consistency System designed for documentation repositories. It helps you:

- **Find where text appears** across your documentation
- **Search by concept** to ensure knowledge consistency
- **Get AI explanations** for why search results match your query
- **Receive AI suggestions** to improve documentation clarity
- **Index GitHub repositories** with a single click

## Features

### Core capabilities

| Feature                    | Description                                               |
| -------------------------- | --------------------------------------------------------- |
| **Cross-reference search** | Paste exact text to find all occurrences across your docs |
| **Semantic search**        | Search by concept to ensure knowledge consistency         |
| **AI explanations**        | Mistral Small explains why each result matches            |
| **AI suggestions**         | Get improved markdown versions of low-scoring matches     |
| **GitHub integration**     | Index any GitHub repository directly                      |
| **Local & cloud modes**    | Use local embeddings (offline) or Mistral API (faster)    |

### Use cases

- **"Embeddings are vector representations of text that capture semantic meaning"** → Paste text mode
- **"I want to update the embeddings definition. Find all occurrences"** → Free-form query mode
- **"I changed the API endpoint. Find all docs that reference it"** → Free-form query mode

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

**Full-featured UI with AI explanations and suggestions:**

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

## Configuration options

### Backend selection

| Backend   | Model              | Pros                   | Cons                          | API Key Required |
| --------- | ------------------ | ---------------------- | ----------------------------- | ---------------- |
| `local`   | `all-MiniLM-L6-v2` | Offline, free          | Slower, ~80MB model           | No               |
| `mistral` | `mistral-embed`    | Faster, higher quality | Requires API key, rate limits | Yes              |

### Command line arguments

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

### Streamlit UI settings

When running the Streamlit app, use the sidebar to configure:

- **Repository URL**: GitHub URL (full or `owner/repo` format) or local path
- **Embedding backend**: `local` or `mistral`
- **Minimum score**: Filter results by similarity (0.0 - 1.0)
- **Max results**: Number of results to display per file
- **Input mode**: Choose between "Paste text to find" or "Free-form query"

## Project structure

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

1. **Document loading**: Recursively finds and parses all `.md` files
2. **Chunking**: Splits documents into ~500-token chunks for better granularity
3. **Embedding**: Converts text chunks to vector embeddings
   - Local: `all-MiniLM-L6-v2` (384-dimensional)
   - Mistral: `mistral-embed` (1024-dimensional)
4. **Indexing**: Stores embeddings in FAISS IndexFlatIP for efficient similarity search
5. **Search**: Embeds query, finds nearest neighbors, returns ranked results

### AI assistance

- **Explain**: Uses Mistral Small to generate one-sentence explanations of why a chunk matches
- **Suggest**: Uses Mistral Small to suggest improved markdown for low-scoring matches
- Requires `MISTRAL_API_KEY` environment variable
- Buttons appear in UI for on-demand AI analysis (scores > 0.750)

## Models & APIs

### Embedding models

| Model              | Provider              | Dimension | Usage           |
| ------------------ | --------------------- | --------- | --------------- |
| `all-MiniLM-L6-v2` | Sentence Transformers | 384       | Local backend   |
| `mistral-embed`    | Mistral AI            | 1024      | Mistral backend |

### LLM models (for explanations & suggestions)

| Model                  | Provider   | Usage                        |
| ---------------------- | ---------- | ---------------------------- |
| `mistral-small-latest` | Mistral AI | AI explanations, suggestions |

### Pricing (Mistral API)

| Service               | Model                  | Price (€)                                          | Notes                   |
| --------------------- | ---------------------- | -------------------------------------------------- | ----------------------- |
| Embedding             | `mistral-embed`        | €0.10 / 1M tokens                                  | Input tokens only       |
| LLM (Explain/Suggest) | `mistral-small-latest` | €0.25 / 1M tokens input + €0.25 / 1M tokens output | Pay per token processed |

#### Example Cost Calculation

**Indexing 10,000 documents (avg 500 tokens each):**

- Tokens: 10,000 × 500 = 5,000,000 tokens
- Cost: 5M × €0.10/1M = **€0.50**

**100 search queries (avg 50 tokens each):**

- Query tokens: 100 × 50 = 5,000 tokens
- Cost: 5K × €0.10/1M = **€0.0005**

**10 AI explanations (avg 200 tokens input + 50 tokens output each):**

- Input: 10 × 200 = 2,000 tokens × €0.25/1M = **€0.0005**
- Output: 10 × 50 = 500 tokens × €0.25/1M = **€0.000125**
- Total: **~€0.0006**

**Estimated monthly cost for typical usage:**

- Indexing 50,000 docs: ~**€2.50**
- 500 searches: ~**€0.025**
- 50 AI explanations: ~**€0.006**
- **Total: ~€2.53/month**

> Prices are based on Mistral AI's published rates as of July 2026. Check [Mistral Pricing](https://mistral.ai/pricing/) for current rates.

## Data output

Indexing creates the following files in the `data/` directory:

```
data/
├── index.faiss       # FAISS vector index
├── chunks.json       # Document chunks with metadata (no embeddings)
└── metadata.json     # Index metadata (timestamps, counts, config)
```

## Tips & best practices

### For better results

1. **Use specific queries**: "API key authentication" > "authentication"
2. **Try both modes**: Use "Paste text" for exact matches, "Free-form" for concepts
3. **Adjust threshold**: Lower threshold (0.5-0.7) for broader results, higher (0.8+) for precision

### Performance considerations

- **Local mode**: ~80MB model download on first run, slower embedding generation
- **Mistral mode**: API calls have rate limits (~1 request per second), faster overall
- **Index size**: ~1000 documents → ~1-2 minutes to index (local mode)
- **Search speed**: < 1 second for most queries regardless of index size

### Memory requirements

- Local embeddings: ~80MB for model + memory for embeddings
- Mistral embeddings: No local model, but stores 1024-dim vectors
- FAISS index: ~4 bytes per dimension per vector
  - 10,000 docs with 384-dim embeddings: ~15MB
  - 10,000 docs with 1024-dim embeddings: ~40MB

## Troubleshooting

### Common issues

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

### Debug mode

For detailed logging, run with verbose output:

```bash
python src/cli.py --index --repo ../my-docs --backend local -v
```

Or check the Streamlit app's terminal output for pipeline logs.

## Development

### Running tests

```bash
# Test backend functionality
python test_backend.py

# Test indexing
python test_index_github.py
```

## License

MIT License - See LICENSE file for details.

## Acknowledgments

- [Mistral AI](https://mistral.ai) - For the embedding API and LLM capabilities
- [FAISS](https://github.com/facebookresearch/faiss) - Efficient similarity search
- [Sentence Transformers](https://www.sbert.net) - Local embedding generation
- [Streamlit](https://streamlit.io) - Web UI framework

## Contact

For questions or issues, please open a GitHub issue or contact the maintainers.

---

**Ripple** - Documentation & Knowledge Consistency System.

_Built for developers and technical writers._
