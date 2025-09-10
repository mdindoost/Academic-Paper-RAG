"""
Configuration settings for Academic Paper RAG System
"""

import os
from pathlib import Path
from typing import Dict, Any

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_PDFS_DIR = DATA_DIR / "raw_pdfs"
PROCESSED_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
VECTOR_DB_DIR = DATA_DIR / "vector_db"

# Create directories if they don't exist
for dir_path in [RAW_PDFS_DIR, PROCESSED_DIR, EMBEDDINGS_DIR, VECTOR_DB_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Model configurations
EMBEDDING_MODELS = {
    "specter": {
        "model_name": "allenai-specter",
        "dimensions": 768,
        "description": "Specialized for academic papers"
    },
    "bge_large": {
        "model_name": "BAAI/bge-large-en-v1.5",
        "dimensions": 1024,
        "description": "State-of-the-art general embeddings"
    },
    "all_mpnet": {
        "model_name": "sentence-transformers/all-mpnet-base-v2",
        "dimensions": 768,
        "description": "Good balance of speed and quality"
    }
}

# LLM configurations
LLM_MODELS = {
    "llama3_8b": {
        "model_name": "llama3.1:8b",
        "max_tokens": 4096,
        "temperature": 0.1,
        "description": "Balanced performance and quality"
    },
    "mistral_7b": {
        "model_name": "mistral:7b",
        "max_tokens": 4096,
        "temperature": 0.1,
        "description": "Fast and efficient"
    }
}

# Text processing settings
TEXT_PROCESSING = {
    "chunk_size": 512,
    "chunk_overlap": 50,
    "min_chunk_size": 100,
    "max_chunk_size": 1000,
    "preserve_sections": True,
    "preserve_algorithms": True,
    "extract_formulas": True
}

# Vector database settings
VECTOR_DB = {
    "provider": "chromadb",  # Options: chromadb, faiss
    "collection_name": "academic_papers",
    "distance_metric": "cosine",
    "index_type": "hnsw",
    "ef_construction": 200,
    "ef_search": 100,
    "m_connections": 16
}

# Retrieval settings
RETRIEVAL = {
    "top_k": 10,
    "similarity_threshold": 0.7,
    "rerank": True,
    "max_context_length": 4000,
    "citation_context_window": 100
}

# Academic paper specific settings
ACADEMIC_PROCESSING = {
    "sections_to_extract": [
        "abstract",
        "introduction", 
        "related work",
        "methodology",
        "methods",
        "algorithm",
        "results",
        "discussion",
        "conclusion",
        "references"
    ],
    "algorithm_keywords": [
        "algorithm",
        "procedure",
        "method",
        "approach",
        "technique",
        "framework",
        "protocol"
    ],
    "graph_theory_keywords": [
        "graph",
        "vertex",
        "edge",
        "node",
        "tree",
        "network",
        "path",
        "cycle",
        "component",
        "connectivity",
        "spanning",
        "shortest path",
        "minimum cut",
        "maximum flow",
        "bipartite",
        "planar",
        "coloring"
    ]
}

# Interface settings
INTERFACE = {
    "page_title": "Academic Paper RAG System",
    "page_icon": "📚",
    "layout": "wide",
    "max_upload_size": 200,  # MB
    "supported_formats": [".pdf"],
    "papers_per_page": 20
}

# Logging settings
LOGGING = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": PROJECT_ROOT / "logs" / "app.log"
}

# Default settings
DEFAULT_EMBEDDING_MODEL = "bge_large"
DEFAULT_LLM_MODEL = "llama3_8b"

def get_model_config(model_type: str, model_name: str) -> Dict[str, Any]:
    """Get configuration for a specific model."""
    if model_type == "embedding":
        return EMBEDDING_MODELS.get(model_name, EMBEDDING_MODELS[DEFAULT_EMBEDDING_MODEL])
    elif model_type == "llm":
        return LLM_MODELS.get(model_name, LLM_MODELS[DEFAULT_LLM_MODEL])
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def get_data_paths() -> Dict[str, Path]:
    """Get all data directory paths."""
    return {
        "raw_pdfs": RAW_PDFS_DIR,
        "processed": PROCESSED_DIR,
        "embeddings": EMBEDDINGS_DIR,
        "vector_db": VECTOR_DB_DIR
    }
