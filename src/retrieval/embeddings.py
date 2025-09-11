"""
Academic Paper Embedding System
Supports multiple embedding models optimized for academic content
"""

import numpy as np
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import json
import pickle
from dataclasses import dataclass
from loguru import logger

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    logger.warning("sentence-transformers not installed. Install with: pip install sentence-transformers")

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("PyTorch not installed. Install with: pip install torch")

@dataclass
class EmbeddingConfig:
    """Configuration for embedding models"""
    model_name: str
    dimensions: int
    max_sequence_length: int
    batch_size: int = 32
    device: str = "auto"  # auto, cpu, cuda
    normalize_embeddings: bool = True

class AcademicEmbedder:
    """
    Embedding system optimized for academic papers
    Supports multiple models with academic paper specialization
    """
    
    # Predefined model configurations
    MODELS = {
        'specter': EmbeddingConfig(
            model_name='allenai-specter',
            dimensions=768,
            max_sequence_length=512,
            batch_size=16,
            normalize_embeddings=True
        ),
        'bge_large': EmbeddingConfig(
            model_name='BAAI/bge-large-en-v1.5',
            dimensions=1024,
            max_sequence_length=512,
            batch_size=32,
            normalize_embeddings=True
        ),
        'mpnet': EmbeddingConfig(
            model_name='sentence-transformers/all-mpnet-base-v2',
            dimensions=768,
            max_sequence_length=384,
            batch_size=32,
            normalize_embeddings=True
        ),
        'minilm': EmbeddingConfig(
            model_name='sentence-transformers/all-MiniLM-L6-v2',
            dimensions=384,
            max_sequence_length=256,
            batch_size=64,
            normalize_embeddings=True
        )
    }
    
    def __init__(self, model_name: str = 'specter', device: Optional[str] = None):
        """
        Initialize the academic embedder
        
        Args:
            model_name: Name of the embedding model to use
            device: Device to run on (auto, cpu, cuda)
        """
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError("sentence-transformers required. Install with: pip install sentence-transformers")
        
        if model_name not in self.MODELS:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(self.MODELS.keys())}")
        
        self.config = self.MODELS[model_name]
        self.model_name = model_name
        
        # Set device
        if device:
            self.config.device = device
        elif self.config.device == "auto":
            self.config.device = "cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu"
        
        logger.info(f"Initializing {model_name} embedder on {self.config.device}")
        
        # Load model
        try:
            if model_name == 'specter':
                # Specter requires special handling
                self.model = SentenceTransformer('allenai-specter')
            else:
                self.model = SentenceTransformer(self.config.model_name)
            
            # Move to device
            if self.config.device != "cpu" and HAS_TORCH:
                self.model = self.model.to(self.config.device)
                
            logger.success(f"Loaded {model_name} model successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise
    
    def embed_text(self, text: Union[str, List[str]], 
                   show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for text(s)
        
        Args:
            text: Single text string or list of texts
            show_progress: Show progress bar for batch processing
            
        Returns:
            numpy array of embeddings
        """
        if isinstance(text, str):
            text = [text]
        
        # Truncate texts to max sequence length
        processed_texts = []
        for t in text:
            # Simple truncation by words (could be improved with tokenizer)
            words = t.split()
            if len(words) > self.config.max_sequence_length:
                # Keep first part and last part to preserve context
                mid_point = self.config.max_sequence_length // 2
                truncated = ' '.join(words[:mid_point] + ['...'] + words[-mid_point:])
                processed_texts.append(truncated)
            else:
                processed_texts.append(t)
        
        try:
            # Generate embeddings
            embeddings = self.model.encode(
                processed_texts,
                batch_size=self.config.batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=self.config.normalize_embeddings
            )
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise
    
    def embed_chunks(self, chunks: List[Dict[str, Any]], 
                     text_field: str = 'text',
                     include_metadata: bool = True) -> List[Dict[str, Any]]:
        """
        Generate embeddings for academic chunks with metadata
        
        Args:
            chunks: List of chunk dictionaries
            text_field: Field containing the text to embed
            include_metadata: Whether to include chunk metadata in output
            
        Returns:
            List of chunks with embeddings added
        """
        logger.info(f"Generating embeddings for {len(chunks)} chunks")
        
        # Extract texts
        texts = []
        for chunk in chunks:
            text = chunk.get(text_field, '')
            
            # Enhance text with academic context if available
            if include_metadata:
                enhanced_text = self._enhance_text_with_metadata(chunk, text)
                texts.append(enhanced_text)
            else:
                texts.append(text)
        
        # Generate embeddings
        embeddings = self.embed_text(texts, show_progress=True)
        
        # Add embeddings to chunks
        enriched_chunks = []
        for i, chunk in enumerate(chunks):
            enriched_chunk = chunk.copy() if include_metadata else {'text': chunk[text_field]}
            enriched_chunk['embedding'] = embeddings[i].tolist()  # Convert to list for JSON serialization
            enriched_chunk['embedding_model'] = self.model_name
            enriched_chunk['embedding_dim'] = self.config.dimensions
            enriched_chunks.append(enriched_chunk)
        
        logger.success(f"Generated embeddings for {len(chunks)} chunks")
        return enriched_chunks
    
    def _enhance_text_with_metadata(self, chunk: Dict[str, Any], text: str) -> str:
        """
        Enhance text with academic metadata for better embeddings
        """
        enhancements = []
        
        # Add section context
        if 'section_title' in chunk and chunk['section_title']:
            enhancements.append(f"Section: {chunk['section_title']}")
        
        if 'chunk_type' in chunk and chunk['chunk_type']:
            enhancements.append(f"Type: {chunk['chunk_type']}")
        
        # Add academic terms context
        if 'academic_terms' in chunk and chunk['academic_terms']:
            terms = chunk['academic_terms'][:5]  # Top 5 terms
            enhancements.append(f"Key terms: {', '.join(terms)}")
        
        # Add content type indicators
        content_indicators = []
        if chunk.get('contains_algorithm', False):
            content_indicators.append('algorithm')
        if chunk.get('contains_math', False):
            content_indicators.append('mathematical')
        if chunk.get('contains_citations', False):
            content_indicators.append('cited research')
        
        if content_indicators:
            enhancements.append(f"Contains: {', '.join(content_indicators)}")
        
        # Combine enhancements with original text
        if enhancements:
            enhanced_text = f"[{' | '.join(enhancements)}] {text}"
        else:
            enhanced_text = text
        
        return enhanced_text
    
    def save_embeddings(self, embedded_chunks: List[Dict[str, Any]], 
                       output_path: Path) -> None:
        """
        Save embeddings to file
        
        Args:
            embedded_chunks: Chunks with embeddings
            output_path: Path to save embeddings
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save as JSON for compatibility
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(embedded_chunks, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(embedded_chunks)} embeddings to {output_path}")
    
    def load_embeddings(self, input_path: Path) -> List[Dict[str, Any]]:
        """
        Load embeddings from file
        
        Args:
            input_path: Path to embeddings file
            
        Returns:
            List of chunks with embeddings
        """
        with open(input_path, 'r', encoding='utf-8') as f:
            embedded_chunks = json.load(f)
        
        # Convert embedding lists back to numpy arrays
        for chunk in embedded_chunks:
            if 'embedding' in chunk:
                chunk['embedding'] = np.array(chunk['embedding'])
        
        logger.info(f"Loaded {len(embedded_chunks)} embeddings from {input_path}")
        return embedded_chunks
    
    def compute_similarity(self, embedding1: np.ndarray, 
                          embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Cosine similarity score
        """
        # Ensure embeddings are normalized
        if self.config.normalize_embeddings:
            embedding1 = embedding1 / np.linalg.norm(embedding1)
            embedding2 = embedding2 / np.linalg.norm(embedding2)
        
        return np.dot(embedding1, embedding2)
    
    def find_similar_chunks(self, query_embedding: np.ndarray,
                           embedded_chunks: List[Dict[str, Any]],
                           top_k: int = 10,
                           min_similarity: float = 0.5) -> List[Dict[str, Any]]:
        """
        Find most similar chunks to a query embedding
        
        Args:
            query_embedding: Query embedding vector
            embedded_chunks: List of chunks with embeddings
            top_k: Number of top results to return
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of similar chunks with similarity scores
        """
        similarities = []
        
        for chunk in embedded_chunks:
            if 'embedding' not in chunk:
                continue
            
            chunk_embedding = np.array(chunk['embedding'])
            similarity = self.compute_similarity(query_embedding, chunk_embedding)
            
            if similarity >= min_similarity:
                chunk_with_score = chunk.copy()
                chunk_with_score['similarity_score'] = float(similarity)
                similarities.append(chunk_with_score)
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        return similarities[:top_k]

def get_available_models() -> Dict[str, EmbeddingConfig]:
    """Get list of available embedding models"""
    return AcademicEmbedder.MODELS.copy()

def test_embedding_setup() -> bool:
    """Test if embedding system is properly set up"""
    try:
        if not HAS_SENTENCE_TRANSFORMERS:
            logger.error("sentence-transformers not installed")
            return False
        
        # Test with smallest model first
        embedder = AcademicEmbedder('minilm')
        test_text = "This is a test of the academic embedding system for graph theory research."
        embedding = embedder.embed_text(test_text)
        
        logger.success(f"Embedding test successful - generated {embedding.shape} embedding")
        return True
        
    except Exception as e:
        logger.error(f"Embedding test failed: {e}")
        return False

def main():
    """Test the embedding system"""
    print("Academic Embedding System Test")
    print("=" * 50)
    
    # Test setup
    if not test_embedding_setup():
        print("Setup test failed!")
        return
    
    # Show available models
    print("\nAvailable Models:")
    for name, config in get_available_models().items():
        print(f"  {name}: {config.model_name} ({config.dimensions}D)")
    
    # Test with sample academic text
    sample_text = [
        "Graph algorithms for shortest path computation in large networks",
        "Subgraph isomorphism detection using parallel processing techniques",
        "Network analysis and community detection in social graphs"
    ]
    
    embedder = AcademicEmbedder('minilm')  # Start with small model
    embeddings = embedder.embed_text(sample_text)
    
    print(f"\nGenerated embeddings: {embeddings.shape}")
    print(f"Sample embedding (first 10 values): {embeddings[0][:10]}")
    
    # Test similarity
    sim = embedder.compute_similarity(embeddings[0], embeddings[1])
    print(f"Similarity between first two texts: {sim:.3f}")

if __name__ == "__main__":
    main()
