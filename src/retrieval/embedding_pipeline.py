"""
Embedding Generation Pipeline
Processes chunked academic papers and generates embeddings for RAG system
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from loguru import logger

from .embeddings import AcademicEmbedder, get_available_models
from .vector_store import AcademicVectorStore, create_vector_store

@dataclass
class PipelineConfig:
    """Configuration for embedding pipeline"""
    embedding_model: str = 'specter'
    vector_db_type: str = 'chromadb'
    batch_size: int = 32
    include_metadata_enhancement: bool = True
    overwrite_existing: bool = False

class EmbeddingPipeline:
    """
    Complete pipeline for generating and storing embeddings from chunked papers
    """
    
    def __init__(self, 
                 config: PipelineConfig,
                 vector_db_path: Optional[Path] = None,
                 embeddings_cache_path: Optional[Path] = None):
        """
        Initialize embedding pipeline
        
        Args:
            config: Pipeline configuration
            vector_db_path: Path to vector database directory
            embeddings_cache_path: Path to cache embeddings
        """
        self.config = config
        self.vector_db_path = vector_db_path or Path("data/vector_db")
        self.embeddings_cache_path = embeddings_cache_path or Path("data/embeddings")
        
        # Create directories
        self.vector_db_path.mkdir(parents=True, exist_ok=True)
        self.embeddings_cache_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.embedder = None
        self.vector_store = None
        
        logger.info(f"Initialized embedding pipeline with {config.embedding_model} + {config.vector_db_type}")
    
    def _init_embedder(self):
        """Initialize embedder lazily"""
        if self.embedder is None:
            logger.info(f"Loading embedding model: {self.config.embedding_model}")
            self.embedder = AcademicEmbedder(self.config.embedding_model)
    
    def _init_vector_store(self):
        """Initialize vector store lazily"""
        if self.vector_store is None:
            # Get embedding dimension from model config
            model_configs = get_available_models()
            embedding_dim = model_configs[self.config.embedding_model].dimensions
            
            logger.info(f"Initializing {self.config.vector_db_type} vector store")
            self.vector_store = create_vector_store(
                db_type=self.config.vector_db_type,
                db_path=self.vector_db_path,
                embedding_dimension=embedding_dim
            )
    
    def load_chunked_papers(self, chunked_files_dir: Path) -> List[Dict[str, Any]]:
        """
        Load all chunked papers from directory
        
        Args:
            chunked_files_dir: Directory containing chunked paper files
            
        Returns:
            List of all chunks from all papers
        """
        chunked_files = list(chunked_files_dir.glob("chunked_*.json"))
        
        if not chunked_files:
            raise ValueError(f"No chunked files found in {chunked_files_dir}")
        
        logger.info(f"Loading {len(chunked_files)} chunked paper files")
        
        all_chunks = []
        paper_count = 0
        
        for chunked_file in chunked_files:
            try:
                with open(chunked_file, 'r', encoding='utf-8') as f:
                    paper_data = json.load(f)
                
                # Extract chunks from paper
                chunks = paper_data.get('chunks', [])
                filename = paper_data.get('filename', chunked_file.stem)
                
                # Add filename to each chunk for tracking
                for chunk in chunks:
                    chunk['filename'] = filename
                    chunk['paper_title'] = paper_data.get('title', filename)
                
                all_chunks.extend(chunks)
                paper_count += 1
                
                logger.debug(f"Loaded {len(chunks)} chunks from {filename}")
                
            except Exception as e:
                logger.error(f"Failed to load {chunked_file}: {e}")
                continue
        
        logger.success(f"Loaded {len(all_chunks)} total chunks from {paper_count} papers")
        return all_chunks
    
    def generate_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate embeddings for chunks
        
        Args:
            chunks: List of chunks to embed
            
        Returns:
            List of chunks with embeddings added
        """
        if not chunks:
            logger.warning("No chunks to embed")
            return []
        
        # Initialize embedder
        self._init_embedder()
        
        logger.info(f"Generating embeddings for {len(chunks)} chunks")
        
        # Generate embeddings with academic enhancement
        embedded_chunks = self.embedder.embed_chunks(
            chunks,
            text_field='text',
            include_metadata=self.config.include_metadata_enhancement
        )
        
        return embedded_chunks
    
    def store_embeddings(self, embedded_chunks: List[Dict[str, Any]]) -> None:
        """
        Store embeddings in vector database
        
        Args:
            embedded_chunks: Chunks with embeddings
        """
        if not embedded_chunks:
            logger.warning("No embedded chunks to store")
            return
        
        # Initialize vector store
        self._init_vector_store()
        
        logger.info(f"Storing {len(embedded_chunks)} embeddings in vector database")
        
        # Add chunks to vector store
        self.vector_store.add_chunks(embedded_chunks)
        
        # Log statistics
        stats = self.vector_store.get_collection_stats()
        logger.success(f"Vector store now contains {stats['total_chunks']} chunks")
    
    def cache_embeddings(self, embedded_chunks: List[Dict[str, Any]], cache_name: str) -> Path:
        """
        Cache embeddings to disk for later use
        
        Args:
            embedded_chunks: Chunks with embeddings
            cache_name: Name for cache file
            
        Returns:
            Path to cache file
        """
        cache_file = self.embeddings_cache_path / f"{cache_name}_embeddings.json"
        
        # Prepare data for caching (convert numpy arrays to lists)
        cache_data = {
            'embedding_model': self.config.embedding_model,
            'chunk_count': len(embedded_chunks),
            'chunks': []
        }
        
        for chunk in embedded_chunks:
            cache_chunk = chunk.copy()
            if 'embedding' in cache_chunk and hasattr(cache_chunk['embedding'], 'tolist'):
                cache_chunk['embedding'] = cache_chunk['embedding'].tolist()
            cache_data['chunks'].append(cache_chunk)
        
        # Save to file
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Cached {len(embedded_chunks)} embeddings to {cache_file}")
        return cache_file
    
    def load_cached_embeddings(self, cache_name: str) -> Optional[List[Dict[str, Any]]]:
        """
        Load embeddings from cache
        
        Args:
            cache_name: Name of cache file
            
        Returns:
            List of cached embedded chunks or None if not found
        """
        cache_file = self.embeddings_cache_path / f"{cache_name}_embeddings.json"
        
        if not cache_file.exists():
            logger.warning(f"Cache file not found: {cache_file}")
            return None
        
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            chunks = cache_data.get('chunks', [])
            logger.info(f"Loaded {len(chunks)} cached embeddings from {cache_file}")
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to load cache {cache_file}: {e}")
            return None
    
    def process_papers(self, 
                      chunked_files_dir: Path,
                      use_cache: bool = True,
                      cache_name: str = "academic_papers") -> Dict[str, Any]:
        """
        Complete pipeline: load papers, generate embeddings, store in vector DB
        
        Args:
            chunked_files_dir: Directory with chunked paper files
            use_cache: Whether to use cached embeddings if available
            cache_name: Name for caching embeddings
            
        Returns:
            Processing statistics
        """
        stats = {
            'papers_processed': 0,
            'chunks_processed': 0,
            'embeddings_generated': 0,
            'vector_store_size': 0,
            'processing_time': 0
        }
        
        import time
        start_time = time.time()
        
        # Check for cached embeddings first
        embedded_chunks = None
        if use_cache and not self.config.overwrite_existing:
            embedded_chunks = self.load_cached_embeddings(cache_name)
        
        if embedded_chunks is None:
            # Load chunked papers
            chunks = self.load_chunked_papers(chunked_files_dir)
            stats['chunks_processed'] = len(chunks)
            
            # Count unique papers
            unique_papers = set(chunk.get('filename', '') for chunk in chunks)
            stats['papers_processed'] = len(unique_papers)
            
            # Generate embeddings
            embedded_chunks = self.generate_embeddings(chunks)
            stats['embeddings_generated'] = len(embedded_chunks)
            
            # Cache embeddings
            if use_cache:
                self.cache_embeddings(embedded_chunks, cache_name)
        else:
            # Using cached embeddings
            stats['chunks_processed'] = len(embedded_chunks)
            stats['embeddings_generated'] = len(embedded_chunks)
            unique_papers = set(chunk.get('filename', '') for chunk in embedded_chunks)
            stats['papers_processed'] = len(unique_papers)
            logger.info("Using cached embeddings")
        
        # Store in vector database
        if embedded_chunks:
            self.store_embeddings(embedded_chunks)
        
        # Get final vector store stats
        self._init_vector_store()
        vector_stats = self.vector_store.get_collection_stats()
        stats['vector_store_size'] = vector_stats['total_chunks']
        
        stats['processing_time'] = time.time() - start_time
        
        logger.success(f"Pipeline completed in {stats['processing_time']:.1f}s")
        return stats
    
    def search_papers(self, 
                     query: str,
                     top_k: int = 10,
                     filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search the vector database for relevant chunks
        
        Args:
            query: Search query
            top_k: Number of results to return
            filters: Search filters
            
        Returns:
            List of search results
        """
        # Initialize components
        self._init_embedder()
        self._init_vector_store()
        
        # Generate query embedding
        query_embedding = self.embedder.embed_text(query)
        if query_embedding.ndim > 1:
            query_embedding = query_embedding[0]  # Take first embedding if batch
        
        # Search vector store
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters
        )
        
        # Convert to dictionary format
        search_results = []
        for result in results:
            search_results.append({
                'text': result.text,
                'score': result.score,
                'chunk_type': result.chunk_type,
                'section_title': result.section_title,
                'academic_terms': result.academic_terms,
                'metadata': result.metadata
            })
        
        return search_results

def create_pipeline(embedding_model: str = 'specter',
                   vector_db_type: str = 'chromadb',
                   **kwargs) -> EmbeddingPipeline:
    """
    Factory function to create embedding pipeline
    
    Args:
        embedding_model: Name of embedding model to use
        vector_db_type: Type of vector database
        **kwargs: Additional configuration options
        
    Returns:
        EmbeddingPipeline instance
    """
    config = PipelineConfig(
        embedding_model=embedding_model,
        vector_db_type=vector_db_type,
        **kwargs
    )
    
    return EmbeddingPipeline(config)

def main():
    """Test the embedding pipeline"""
    print("Embedding Pipeline Test")
    print("=" * 40)
    
    # Create pipeline
    pipeline = create_pipeline(
        embedding_model='minilm',  # Start with fastest model
        vector_db_type='chromadb'
    )
    
    # Test with sample data (if no real data available)
    sample_chunks = [
        {
            'chunk_id': 'test_chunk_001',
            'text': 'Graph algorithms for shortest path computation in large networks using Dijkstra algorithm',
            'chunk_type': 'methodology',
            'section_title': 'Methods',
            'filename': 'test_paper.pdf',
            'contains_algorithm': True,
            'contains_math': True,
            'academic_terms': ['graph', 'algorithm', 'dijkstra', 'shortest path']
        },
        {
            'chunk_id': 'test_chunk_002', 
            'text': 'Experimental results show 5x speedup on large-scale networks with millions of vertices',
            'chunk_type': 'results',
            'section_title': 'Results',
            'filename': 'test_paper.pdf',
            'contains_algorithm': False,
            'contains_math': True,
            'academic_terms': ['performance', 'scalability', 'vertex']
        }
    ]
    
    print("Testing embedding generation...")
    embedded_chunks = pipeline.generate_embeddings(sample_chunks)
    
    print(f"Generated {len(embedded_chunks)} embeddings")
    print(f"First embedding shape: {len(embedded_chunks[0]['embedding'])}")
    
    print("Testing vector store...")
    pipeline.store_embeddings(embedded_chunks)
    
    stats = pipeline.vector_store.get_collection_stats()
    print(f"Vector store stats: {stats}")
    
    print("Testing search...")
    results = pipeline.search_papers("graph algorithms", top_k=5)
    print(f"Found {len(results)} results")
    
    if results:
        best_result = results[0]
        print(f"Best match (score: {best_result['score']:.3f}): {best_result['text'][:100]}...")

if __name__ == "__main__":
    main()
