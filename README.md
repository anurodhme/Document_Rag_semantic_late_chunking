# Late-Chunking RAG with Gemini Re-rank

A sophisticated Retrieval-Augmented Generation (RAG) system that implements late chunking and uses Google's Gemini model for intelligent passage re-ranking and answer generation.

## 🚀 Features

- **Late Chunking**: Documents are chunked at query time based on semantic similarity rather than fixed boundaries
- **Gemini Re-ranking**: Uses Google's Gemini model to intelligently re-rank retrieved passages
- **Multi-format Support**: Handles PDF, TXT, and Markdown documents
- **Vector Storage**: Uses ChromaDB for efficient similarity search
- **Interactive CLI**: Command-line interface for easy document management and querying
- **Comprehensive Testing**: Includes test suite for validation

## 📁 Project Structure

```
Document RAG/
├── src/
│   ├── __init__.py
│   ├── main.py              # Main orchestration logic
│   ├── embeddings.py        # Sentence transformer embeddings
│   ├── chunking.py          # Late chunking implementation
│   ├── retrieval.py         # ChromaDB vector storage
│   ├── gemini_rank.py       # Gemini re-ranking and generation
│   ├── document_loader.py   # Multi-format document loading
│   └── cli.py              # Command-line interface
├── tests/
│   └── test_chunking.py    # Test cases
├── data/
│   ├── raw/                # Input documents
│   ├── processed/          # Processed documents
│   └── chroma_db/          # Vector database
├── requirements.txt        # Python dependencies
├── .env                   # Environment variables
└── project.yaml          # Project configuration
```

## 🛠️ Installation

1. **Clone and navigate to the project directory**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**:
   - Copy your Google API key to `.env`:
   ```bash
   GOOGLE_API_KEY=your_actual_gemini_api_key_here
   ```

## 🎯 Quick Start

### 1. Ingest Documents

```bash
# Ingest a PDF document
python src/cli.py ingest data/raw/document.pdf --title "My Document"

# Ingest a text file
python src/cli.py ingest data/raw/article.txt
```

### 2. Query the System

```bash
# Ask a question
python src/cli.py query "What is the main topic discussed?"

# Verbose output with metadata
python src/cli.py query "Explain the methodology" --verbose
```

### 3. Interactive Mode

```bash
# Start interactive session
python src/cli.py interactive
```

### 4. Check Collection Info

```bash
python src/cli.py info
```

## 🔧 Advanced Usage

### Direct Python API

```python
from src.main import answer, ingest_document
from src.retrieval import get_collection_info

# Ingest a document
doc_id = ingest_document("Research Paper", "path/to/paper.pdf")

# Query the system
result = answer("What are the key findings?", top_k=50, final_k=5)

print(f"Answer: {result['answer']}")
print(f"Sources: {len(result['sources'])}")
```

### Customizing Parameters

- **top_k**: Number of initial chunks to consider (default: 40)
- **final_k**: Number of passages after re-ranking (default: 3)
- **window**: Token window size for chunking (default: 128)
- **stride**: Overlap between chunks (default: 64)

## 🧠 How It Works

1. **Document Ingestion**: Documents are stored as full text with embeddings in ChromaDB
2. **Query Processing**: User queries are encoded using sentence transformers
3. **Initial Retrieval**: Similar documents are retrieved based on vector similarity
4. **Late Chunking**: Retrieved documents are chunked at query time using semantic similarity
5. **Re-ranking**: Gemini model re-ranks chunks based on relevance to the query
6. **Answer Generation**: Final answer is generated using top-ranked passages as context

## 🧪 Testing

Run the test suite:

```bash
python -m pytest tests/ -v
```

Or run individual tests:

```bash
python tests/test_chunking.py
```

## 📊 Performance Considerations

- **Embedding Model**: Uses `all-MiniLM-L6-v2` for fast, efficient embeddings
- **Chunking Strategy**: Late chunking provides better context relevance but requires more computation
- **Re-ranking**: Gemini re-ranking improves answer quality but adds latency
- **Vector Database**: ChromaDB provides persistent storage with good performance

## 🔑 Environment Variables

- `GOOGLE_API_KEY`: Your Google Gemini API key (required)
- `VDB_PATH`: Path to ChromaDB storage (default: "./chroma_db")

## 📝 Example Workflow

```bash
# 1. Set up your API key
echo "GOOGLE_API_KEY=your_key_here" > .env

# 2. Ingest some documents
python src/cli.py ingest data/raw/research_paper.pdf --title "Research Paper"
python src/cli.py ingest data/raw/manual.txt --title "User Manual"

# 3. Check what's in the database
python src/cli.py info

# 4. Ask questions
python src/cli.py query "What is the main methodology described?"
python src/cli.py query "How do I configure the system?" --verbose

# 5. Start interactive session for multiple queries
python src/cli.py interactive
```

## 🚨 Troubleshooting

- **API Key Issues**: Ensure your Google API key is correctly set in `.env`
- **Import Errors**: Make sure all dependencies are installed via `requirements.txt`
- **PDF Loading**: Install `pypdf` if you encounter PDF loading issues
- **Memory Issues**: Reduce `top_k` parameter for large document collections

## 🤝 Contributing

1. Add new document format support in `document_loader.py`
2. Implement additional chunking strategies in `chunking.py`
3. Add new embedding models in `embeddings.py`
4. Extend test coverage in `tests/`

## 📄 License

This project is part of the Document RAG system implementation.

---

**Note**: This system requires a Google API key for Gemini access. The late chunking approach provides superior context relevance but may have higher computational costs compared to traditional fixed chunking methods.
