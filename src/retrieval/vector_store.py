"""
Vector Database System for Academic Papers
Supports ChromaDB and FAISS for different use cases
"""

import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
import json
import uuid
from dataclasses import dataclass, asdict
from loguru import logger

try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False
    logger.warning("ChromaDB not installed. Install with: pip install chromadb")

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    logger.warning("FAISS not installed. Install with: pip install faiss-cpu")

@dataclass
class SearchResult:
    """Search result with metadata"""
    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any]
    chunk_type: str
    section_title: str
    academic_terms: List[str]

class AcademicVectorStore:
    """
    Vector database for academic paper chunks
    Supports both ChromaDB and FAISS backends
    """
    
    def __init__(self, 
                 db_type: str = "chromadb",
                 db_path: Optional[Path] = None,
                 collection_name: str = "academic_papers",
                 embedding_dimension: int = 768):
        """
        Initialize vector database
        
        Args:
            db_type: Database type ('chromadb' or 'faiss')
            db_path: Path to database directory
            collection_name: Name of the collection/index
            embedding_dimension: Dimension of embeddings
        """
        self.db_type = db_type
        self.db_path = db_path or Path("data/vector_db")
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension
        
        # Create database directory
        self.db_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        if db_type == "chromadb":
            self._init_chromadb()
        elif db_type == "faiss":
            self._init_faiss()
        else:
            raise ValueError(f"Unsupported database type: {db_type}")
    
    def _init_chromadb(self):
        """Initialize ChromaDB"""
        if not HAS_CHROMADB:
            raise ImportError("ChromaDB required. Install with: pip install chromadb")
        
        # Configure ChromaDB
        self.client = chromadb.PersistentClient(
            path=str(self.db_path),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(
                name=self.collection_name,
                embedding_function=None  # We provide embeddings manually
            )
            logger.info(f"Loaded existing ChromaDB collection: {self.collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                embedding_function=None,
                metadata={"description": "Academic paper chunks with embeddings"}
            )
            logger.info(f"Created new ChromaDB collection: {self.collection_name}")
    
    def _init_faiss(self):
        """Initialize FAISS index"""
        if not HAS_FAISS:
            raise ImportError("FAISS required. Install with: pip install faiss-cpu")
        
        self.index_path = self.db_path / f"{self.collection_name}.faiss"
        self.metadata_path = self.db_path / f"{self.collection_name}_metadata.json"
        
        # Load existing index or create new
        if self.index_path.exists():
            self.faiss_index = faiss.read_index(str(self.index_path))
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                self.faiss_metadata = json.load(f)
            logger.info(f"Loaded existing FAISS index with {self.faiss_index.ntotal} vectors")
        else:
            # Create new index (using inner product for normalized embeddings)
            self.faiss_index = faiss.IndexFlatIP(self.embedding_dimension)
            self.faiss_metadata = {}
            logger.info(f"Created new FAISS index for {self.embedding_dimension}D embeddings")
    
    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Add chunks with embeddings to the vector store
        
        Args:
            chunks: List of chunks with embeddings and metadata
        """
        if not chunks:
            logger.warning("No chunks to add")
            return
        
        logger.info(f"Adding {len(chunks)} chunks to {self.db_type} vector store")
        
        if self.db_type == "chromadb":
            self._add_chunks_chromadb(chunks)
        elif self.db_type == "faiss":
            self._add_chunks_faiss(chunks)
        
        logger.success(f"Added {len(chunks)} chunks successfully")
    
    def _add_chunks_chromadb(self, chunks: List[Dict[str, Any]]) -> None:
        """Add chunks to ChromaDB"""
        ids = []
        embeddings = []
        metadatas = []
        documents = []
        
        for chunk in chunks:
            # Generate unique ID
            chunk_id = chunk.get('chunk_id', str(uuid.uuid4()))
            ids.append(chunk_id)
            
            # Extract embedding
            if 'embedding' not in chunk:
                raise ValueError(f"Chunk {chunk_id} missing embedding")
            
            embedding = chunk['embedding']
            if isinstance(embedding, list):
                embedding = np.array(embedding)
            embeddings.append(embedding.tolist())
            
            # Prepare metadata (ChromaDB requires string values)
            metadata = {
                'chunk_type': str(chunk.get('chunk_type', 'unknown')),
                'section_title': str(chunk.get('section_title', '')),
                'filename': str(chunk.get('filename', '')),
                'word_count': int(chunk.get('word_count', 0)),
                'contains_algorithm': bool(chunk.get('contains_algorithm', False)),
                'contains_math': bool(chunk.get('contains_math', False)),
                'contains_citations': bool(chunk.get('contains_citations', False)),
                'academic_terms': ','.join(chunk.get('academic_terms', [])),
                'embedding_model': str(chunk.get('embedding_model', ''))
            }
            metadatas.append(metadata)
            
            # Document text
            documents.append(chunk.get('text', ''))
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )
    
    def _add_chunks_faiss(self, chunks: List[Dict[str, Any]]) -> None:
        """Add chunks to FAISS index"""
        embeddings = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.get('chunk_id', str(uuid.uuid4()))
            
            # Extract embedding
            if 'embedding' not in chunk:
                raise ValueError(f"Chunk {chunk_id} missing embedding")
            
            embedding = chunk['embedding']
            if isinstance(embedding, list):
                embedding = np.array(embedding)
            embeddings.append(embedding)
            
            # Store metadata
            current_index = self.faiss_index.ntotal + i
            self.faiss_metadata[str(current_index)] = {
                'chunk_id': chunk_id,
                'chunk_type': chunk.get('chunk_type', 'unknown'),
                'section_title': chunk.get('section_title', ''),
                'text': chunk.get('text', ''),
                'filename': chunk.get('filename', ''),
                'word_count': chunk.get('word_count', 0),
                'contains_algorithm': chunk.get('contains_algorithm', False),
                'contains_math': chunk.get('contains_math', False),
                'contains_citations': chunk.get('contains_citations', False),
                'academic_terms': chunk.get('academic_terms', []),
                'embedding_model': chunk.get('embedding_model', '')
            }
        
        # Add embeddings to index
        if embeddings:
            embeddings_array = np.vstack(embeddings).astype('float32')
            self.faiss_index.add(embeddings_array)
        
        # Save index and metadata
        self._save_faiss()
    
    def search(self, 
               query_embedding: np.ndarray,
               top_k: int = 10,
               filters: Optional[Dict[str, Any]] = None,
               min_score: float = 0.0) -> List[SearchResult]:
        """
        Search for similar chunks
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filters: Metadata filters to apply
            min_score: Minimum similarity score
            
        Returns:
            List of search results
        """
        if self.db_type == "chromadb":
            return self._search_chromadb(query_embedding, top_k, filters, min_score)
        elif self.db_type == "faiss":
            return self._search_faiss(query_embedding, top_k, filters, min_score)
        else:
            raise ValueError(f"Unsupported database type: {self.db_type}")
    
    def _search_chromadb(self, 
                        query_embedding: np.ndarray,
                        top_k: int,
                        filters: Optional[Dict[str, Any]],
                        min_score: float) -> List[SearchResult]:
        """Search ChromaDB"""
        # Prepare query
        query_embeddings = [query_embedding.tolist()]
        
        # Build where clause for filters
        where_clause = None
        if filters:
            where_clause = {}
            for key, value in filters.items():
                if key == 'chunk_types' and isinstance(value, list):
                    where_clause['chunk_type'] = {"$in": value}
                elif key == 'has_algorithm' and value:
                    where_clause['contains_algorithm'] = True
                elif key == 'has_math' and value:
                    where_clause['contains_math'] = True
                elif key == 'filename':
                    where_clause['filename'] = value
        
        # Perform search
        results = self.collection.query(
            query_embeddings=query_embeddings,
            n_results=top_k,
            where=where_clause
        )
        
        # Convert to SearchResult objects
        search_results = []
        if results['ids'] and results['ids'][0]:
            for i in range(len(results['ids'][0])):
                # Get data
                chunk_id = results['ids'][0][i]
                distance = results['distances'][0][i] if 'distances' in results else 0
                score = 1.0 - distance  # Convert distance to similarity score
                
                if score < min_score:
                    continue
                
                metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                text = results['documents'][0][i] if results['documents'] else ''
                
                # Parse academic terms back to list
                academic_terms = []
                if 'academic_terms' in metadata and metadata['academic_terms']:
                    academic_terms = metadata['academic_terms'].split(',')
                
                search_result = SearchResult(
                    chunk_id=chunk_id,
                    text=text,
                    score=score,
                    metadata=metadata,
                    chunk_type=metadata.get('chunk_type', 'unknown'),
                    section_title=metadata.get('section_title', ''),
                    academic_terms=academic_terms
                )
                search_results.append(search_result)
        
        return search_results
    
    def _search_faiss(self, 
                     query_embedding: np.ndarray,
                     top_k: int,
                     filters: Optional[Dict[str, Any]],
                     min_score: float) -> List[SearchResult]:
        """Search FAISS index"""
        # Ensure query embedding is correct shape and type
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype('float32')
        
        # Search index
        scores, indices = self.faiss_index.search(query_embedding, top_k)
        
        # Convert to SearchResult objects
        search_results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1 or score < min_score:  # -1 indicates no result found
                continue
            
            # Get metadata
            metadata = self.faiss_metadata.get(str(idx), {})
            
            # Apply filters
            if filters and not self._apply_filters(metadata, filters):
                continue
            
            search_result = SearchResult(
                chunk_id=metadata.get('chunk_id', f'chunk_{idx}'),
                text=metadata.get('text', ''),
                score=float(score),
                metadata=metadata,
                chunk_type=metadata.get('chunk_type', 'unknown'),
                section_title=metadata.get('section_title', ''),
                academic_terms=metadata.get('academic_terms', [])
            )
            search_results.append(search_result)
        
        return search_results
    
    def _apply_filters(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Apply filters to metadata for FAISS results"""
        for key, value in filters.items():
            if key == 'chunk_types' and isinstance(value, list):
                if metadata.get('chunk_type') not in value:
                    return False
            elif key == 'has_algorithm' and value:
                if not metadata.get('contains_algorithm', False):
                    return False
            elif key == 'has_math' and value:
                if not metadata.get('contains_math', False):
                    return False
            elif key == 'filename':
                if metadata.get('filename') != value:
                    return False
        return True
    
    def _save_faiss(self):
        """Save FAISS index and metadata"""
        faiss.write_index(self.faiss_index, str(self.index_path))
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.faiss_metadata, f, indent=2, ensure_ascii=False)
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        if self.db_type == "chromadb":
            count = self.collection.count()
            return {
                'total_chunks': count,
                'database_type': 'ChromaDB',
                'collection_name': self.collection_name
            }
        elif self.db_type == "faiss":
            return {
                'total_chunks': self.faiss_index.ntotal,
                'database_type': 'FAISS',
                'index_type': type(self.faiss_index).__name__,
                'embedding_dimension': self.embedding_dimension
            }
    
    def delete_collection(self):
        """Delete the entire collection"""
        if self.db_type == "chromadb":
            self.client.delete_collection(self.collection_name)
            logger.info(f"Deleted ChromaDB collection: {self.collection_name}")
        elif self.db_type == "faiss":
            if self.index_path.exists():
                self.index_path.unlink()
            if self.metadata_path.exists():
                self.metadata_path.unlink()
            logger.info(f"Deleted FAISS index: {self.collection_name}")

def create_vector_store(db_type: str = "chromadb",
                       db_path: Optional[Path] = None,
                       embedding_dimension: int = 768) -> AcademicVectorStore:
    """
    Factory function to create vector store
    
    Args:
        db_type: Type of database ('chromadb' or 'faiss')
        db_path: Path to database directory
        embedding_dimension: Dimension of embeddings
        
    Returns:
        AcademicVectorStore instance
    """
    return AcademicVectorStore(
        db_type=db_type,
        db_path=db_path,
        embedding_dimension=embedding_dimension
    )

def main():
    """Test the vector store system"""
    print("Vector Store Test")
    print("=" * 30)
    
    # Test ChromaDB if available
    if HAS_CHROMADB:
        print("Testing ChromaDB...")
        try:
            store = create_vector_store("chromadb")
            stats = store.get_collection_stats()
            print(f"ChromaDB stats: {stats}")
            print("ChromaDB test passed!")
        except Exception as e:
            print(f"ChromaDB test failed: {e}")
    
    # Test FAISS if available
    if HAS_FAISS:
        print("\nTesting FAISS...")
        try:
            store = create_vector_store("faiss")
            stats = store.get_collection_stats()
            print(f"FAISS stats: {stats}")
            print("FAISS test passed!")
        except Exception as e:
            print(f"FAISS test failed: {e}")

if __name__ == "__main__":
    main()
