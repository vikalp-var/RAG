# RAG (Retrieval Augmented Generation) Project

A Python-based Retrieval Augmented Generation system that loads documents, creates embeddings, stores them in vector databases (FAISS and ChromaDB), and performs intelligent semantic search with summarization using LangChain and Groq.

## Features

- **Document Loading**: Support for PDF and text files
- **Vector Embeddings**: Using Sentence Transformers for document embeddings
- **Vector Stores**: FAISS and ChromaDB support for efficient similarity search
- **RAG Search**: Retrieval Augmented Generation with Groq LLM integration
- **Document Summarization**: AI-powered summaries of retrieved documents

## Prerequisites

- Python 3.13 or higher
- pip or poetry
- Git

## Installation

### 1. Clone or Setup the Repository

```bash
cd c:\Users\vikal\OneDrive\Documents\GitHub\RAG
```

### 2. Create a Virtual Environment and Install Dependencies

Using `uv` (recommended):

```bash
uv sync
```

Or manually with uv:

```bash
uv venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
uv pip install -r requirement.txt
```

Using pip:

```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
pip install -r requirement.txt
```

Or using pyproject.toml:

```bash
pip install .
```

Key dependencies:

- `langchain` - LLM orchestration framework
- `langchain-groq` - Groq API integration
- `sentence-transformers` - Embedding generation
- `faiss-cpu` - Vector similarity search
- `chromadb` - Vector database
- `pymupdf` & `pypdf` - PDF processing
- `python-dotenv` - Environment variables

### 3. Environment Configuration

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get your Groq API key from [console.groq.com](https://console.groq.com)

## Project Structure

```
.
├── app.py              # Main CLI application
├── main.py             # Alternative entry point
├── books.jsonl         # Sample documents in JSONL format
├── data/               # Data directory
│   ├── pdf/            # PDF files to process
│   ├── text_files/     # Text files for processing
│   └── vector_store/   # ChromaDB vector store
├── faiss_store/        # FAISS vector database
├── notebook/           # Jupyter notebooks
│   ├── document.ipynb
│   └── pdf_loader.ipynb
└── src/                # Source code
    ├── data_loader.py  # Document loading utilities
    ├── embedding.py    # Embedding generation
    ├── search.py       # RAG search functionality
    ├── vectorstore.py  # Vector store management
    └── __init__.py
```

## Quick Start

### Option 1: Interactive Query (Recommended for First Time)

Run the main application with interactive input:

```bash
python app.py
```

This will:

1. Load the FAISS vector store
2. Prompt you to enter a question
3. Retrieve relevant documents
4. Generate and display a summary response

**Example:**

```
Enter your question: what is machine learning?
Summary Response:
[AI-generated summary based on your documents]
```

### Option 2: Using Jupyter Notebooks

Start Jupyter to explore the project:

```bash
jupyter notebook
```

Then open:

- `notebook/document.ipynb` - Main document processing notebook
- `notebook/pdf_loader.ipynb` - PDF loading examples

### Option 3: Build Vector Store from Scratch

If you want to rebuild the vector store with your own documents:

1. Add your documents to:

   - `data/pdf/` for PDF files
   - `data/text_files/` for text files

2. Run the following Python code:

```python
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.embedding import EmbeddingGenerator

# Load documents
documents = load_all_documents("data")

# Generate embeddings
chunks = EmbeddingGenerator().chunk_documents(documents)
chunkvectors = EmbeddingGenerator().embed_chunks(chunks)

# Build and save vector store
store = FaissVectorStore('faiss_store')
store.build_from_documents(documents)
```

## Usage Examples

### Basic RAG Search

```python
from src.search import RAGSearch

rag_search = RAGSearch()
query = "what is python?"
summary = rag_search.search_and_summarize(query, top_k=3)
print(summary)
```

### Load Documents

```python
from src.data_loader import load_all_documents

documents = load_all_documents("data")
print(f"Loaded {len(documents)} documents")
```

### Query Vector Store

```python
from src.vectorstore import FaissVectorStore

store = FaissVectorStore('faiss_store')
store.load()
results = store.query("your question here", top_k=5)
```

## Troubleshooting

### Import Errors

Make sure you're in the virtual environment and all dependencies are installed:

```bash
pip install -r requirement.txt
```

### GROQ_API_KEY Not Found

Ensure your `.env` file exists in the project root with a valid Groq API key.

### Vector Store Not Found

If you get "vector store not found" error, rebuild it following Option 3 above.

### CUDA/GPU Issues with FAISS

The project uses `faiss-cpu` by default. For GPU support, install `faiss-gpu`:

```bash
pip uninstall faiss-cpu
pip install faiss-gpu
```

## Development

### Running Tests (if available)

```bash
pytest
```

### Code Structure

- `src/data_loader.py` - Handles PDF and text file loading
- `src/embedding.py` - Document chunking and embedding generation
- `src/vectorstore.py` - Vector store (FAISS) operations
- `src/search.py` - RAG search and summarization logic

## API Keys & Services

This project uses:

- **Groq API** - For LLM inference (free tier available)
- **HuggingFace Models** - For embeddings (downloaded automatically)

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Support

For issues or questions, please check the notebook examples or review the source code comments.
