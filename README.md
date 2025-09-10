# Academic Paper RAG System

A powerful local RAG (Retrieval-Augmented Generation) system designed specifically for academic papers in graph theory and algorithm research. This system processes PDF papers, creates semantic embeddings, and provides intelligent Q&A with citations and snippets.

## 🎯 Features

- **100% Local Processing**: No external API calls required
- **Academic Paper Optimized**: Specialized for research papers with proper citation handling
- **Intelligent Chunking**: Preserves mathematical formulas and algorithm descriptions
- **Multi-Modal Retrieval**: Combines semantic search with academic metadata
- **Citation-Rich Responses**: Provides paper snippets with exact page references
- **Scalable Architecture**: Handles 1000+ papers efficiently

## 🏗️ System Architecture

```
PDF Papers → Academic Parser → Smart Chunker → Embeddings → Vector DB → LLM Agent
     ↓              ↓              ↓             ↓           ↓          ↓
   Metadata    Section-Aware   Specter/BGE   ChromaDB    Citation   Response
  Extraction   Preservation   Embeddings               Tracking   Generation
```

## 🔧 Tech Stack

- **Embedding Models**: AllEN AI Specter, BGE-Large
- **Vector Database**: ChromaDB, FAISS
- **LLM**: Llama 3.1-8B, Mistral-7B (via Ollama)
- **PDF Processing**: PyMuPDF, PDFPlumber
- **Framework**: LangChain, Sentence-Transformers
- **Interface**: Streamlit

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- 16GB+ RAM (32GB recommended)
- NVIDIA GPU (optional but recommended)
- [Ollama](https://ollama.ai/) installed

### Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd academic-paper-rag
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Install Ollama models**
```bash
ollama pull llama3.1:8b
ollama pull mistral:7b
```

5. **Setup the project**
```bash
python setup.py develop
```

### Usage

1. **Add PDF papers to the data folder**
```bash
cp /path/to/your/papers/*.pdf data/raw_pdfs/
```

2. **Run the processing pipeline**
```bash
python src/processing/pdf_parser.py
```

3. **Launch the interface**
```bash
streamlit run src/interface/streamlit_app.py
```

4. **Open your browser** to `http://localhost:8501`

## 📁 Project Structure

```
academic-paper-rag/
├── config/                  # Configuration files
├── src/
│   ├── processing/         # PDF parsing & text processing
│   ├── retrieval/          # Vector search & retrieval
│   ├── generation/         # LLM response generation
│   ├── interface/          # Streamlit UI
│   └── utils/              # Helper functions
├── data/                   # Data storage
│   ├── raw_pdfs/          # Original PDF files (place papers here)
│   ├── processed/         # Processed text files
│   ├── embeddings/        # Vector embeddings
│   └── vector_db/         # Vector database files
├── notebooks/             # Jupyter notebooks
└── tests/                 # Unit tests
```

## 🎯 Use Cases

- **Algorithm Research**: Find similar algorithms across papers
- **Literature Review**: Identify connections between research areas
- **Concept Exploration**: Understand graph theory concepts with citations
- **Paper Discovery**: Find relevant papers based on semantic similarity
- **Research Synthesis**: Combine insights from multiple papers

## 🔬 Academic Features

- **Section-Aware Processing**: Preserves paper structure (Abstract, Methods, Results)
- **Math Formula Preservation**: Maintains LaTeX and mathematical notation
- **Citation Network**: Tracks paper relationships and references
- **Algorithm Detection**: Identifies and preserves algorithmic descriptions
- **Metadata Extraction**: Author, venue, year, keywords extraction

## 📊 Performance

- **Processing Speed**: ~2-3 papers/minute on modern hardware
- **Query Response**: <2 seconds for most queries
- **Memory Usage**: ~8GB for 1000 papers
- **Storage**: ~500MB for 1000 processed papers

## 🛠️ Configuration

Edit `config/settings.py` to customize:
- Embedding model selection
- Chunk size and overlap
- Vector database settings
- LLM parameters

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built for graph theory and algorithm research
- Inspired by the need for better academic paper analysis tools
- Uses state-of-the-art embedding models optimized for scientific text

## 📞 Support

For questions or issues, please:
1. Check the [documentation](docs/)
2. Search existing [issues](../../issues)
3. Create a new issue with detailed description

---
**Happy Research! 🔬📚**
