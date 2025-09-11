#!/usr/bin/env python3
"""
Comprehensive test for the embedding system
Tests the complete pipeline from chunked papers to searchable vector database
"""

import sys
import time
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from utils.helpers import setup_logging
from config.settings import PROCESSED_DIR, EMBEDDINGS_DIR, VECTOR_DB_DIR

# Import embedding components
try:
    from retrieval.embedding_pipeline import create_pipeline, PipelineConfig
    from retrieval.embeddings import get_available_models, test_embedding_setup
    from retrieval.vector_store import create_vector_store
    EMBEDDING_IMPORTS_OK = True
except ImportError as e:
    print(f"Embedding imports failed: {e}")
    EMBEDDING_IMPORTS_OK = False

def check_dependencies():
    """Check if required dependencies are installed"""
    missing = []
    
    try:
        import sentence_transformers
        print("✓ sentence-transformers installed")
    except ImportError:
        missing.append("sentence-transformers")
    
    try:
        import chromadb
        print("✓ chromadb installed") 
    except ImportError:
        missing.append("chromadb")
    
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"✓ torch installed (device: {device})")
    except ImportError:
        missing.append("torch")
    
    if missing:
        print(f"\nMissing dependencies: {missing}")
        print("Install with:")
        print("pip install sentence-transformers chromadb torch")
        return False
    
    return True

def test_embedding_models():
    """Test available embedding models"""
    print("\nTesting Embedding Models")
    print("=" * 40)
    
    if not test_embedding_setup():
        print("Basic embedding setup failed")
        return False
    
    # Show available models
    models = get_available_models()
    print(f"Available models: {list(models.keys())}")
    
    # Test with small model first
    try:
        from retrieval.embeddings import AcademicEmbedder
        
        print("\nTesting MiniLM (fastest model)...")
        embedder = AcademicEmbedder('minilm')
        
        sample_texts = [
            "Graph algorithms for shortest path computation",
            "Subgraph isomorphism in large networks", 
            "Parallel processing for network analysis"
        ]
        
        embeddings = embedder.embed_text(sample_texts)
        print(f"Generated embeddings shape: {embeddings.shape}")
        
        # Test similarity
        sim = embedder.compute_similarity(embeddings[0], embeddings[1])
        print(f"Similarity between texts 1&2: {sim:.3f}")
        
        return True
        
    except Exception as e:
        print(f"Embedding model test failed: {e}")
        return False

def test_vector_store():
    """Test vector database functionality"""
    print("\nTesting Vector Store")
    print("=" * 30)
    
    try:
        # Test ChromaDB
        store = create_vector_store("chromadb", db_path=VECTOR_DB_DIR / "test")
        
        # Create sample embedded chunks
        sample_chunks = [
            {
                'chunk_id': 'test_001',
                'text': 'Graph algorithms for shortest path computation using Dijkstra',
                'embedding': [0.1] * 384,  # Dummy embedding for testing
                'chunk_type': 'methodology',
                'section_title': 'Methods',
                'filename': 'test_paper.pdf',
                'contains_algorithm': True,
                'academic_terms': ['graph', 'algorithm', 'dijkstra']
            },
            {
                'chunk_id': 'test_002',
                'text': 'Experimental results show significant performance improvements',
                'embedding': [0.2] * 384,
                'chunk_type': 'results', 
                'section_title': 'Results',
                'filename': 'test_paper.pdf',
                'contains_math': True,
                'academic_terms': ['performance', 'experimental']
            }
        ]
        
        # Add chunks
        store.add_chunks(sample_chunks)
        
        # Test search
        import numpy as np
        query_embedding = np.array([0.15] * 384)
        results = store.search(query_embedding, top_k=5)
        
        print(f"Added {len(sample_chunks)} test chunks")
        print(f"Search returned {len(results)} results")
        
        if results:
            best = results[0]
            print(f"Best match score: {best.score:.3f}")
        
        # Cleanup
        store.delete_collection()
        
        return True
        
    except Exception as e:
        print(f"Vector store test failed: {e}")
        return False

def test_complete_pipeline():
    """Test the complete embedding pipeline"""
    print("\nTesting Complete Pipeline")
    print("=" * 35)
    
    # Check for chunked papers
    chunked_files = list(PROCESSED_DIR.glob("chunked_*.json"))
    
    if not chunked_files:
        print("No chunked papers found. Creating sample data...")
        return test_pipeline_with_sample_data()
    
    print(f"Found {len(chunked_files)} chunked papers")
    
    try:
        # Create pipeline with small model for testing
        pipeline = create_pipeline(
            embedding_model='minilm',
            vector_db_type='chromadb'
        )
        
        print("Processing papers through pipeline...")
        stats = pipeline.process_papers(
            chunked_files_dir=PROCESSED_DIR,
            use_cache=True,
            cache_name="test_pipeline"
        )
        
        print(f"\nPipeline Statistics:")
        print(f"  Papers processed: {stats['papers_processed']}")
        print(f"  Chunks processed: {stats['chunks_processed']}")
        print(f"  Embeddings generated: {stats['embeddings_generated']}")
        print(f"  Vector store size: {stats['vector_store_size']}")
        print(f"  Processing time: {stats['processing_time']:.1f}s")
        
        # Test search
        print("\nTesting search functionality...")
        test_queries = [
            "graph algorithms",
            "shortest path",
            "subgraph isomorphism",
            "performance evaluation"
        ]
        
        for query in test_queries:
            results = pipeline.search_papers(query, top_k=3)
            print(f"\nQuery: '{query}' -> {len(results)} results")
            
            if results:
                best = results[0]
                print(f"  Best: {best['text'][:80]}... (score: {best['score']:.3f})")
        
        return True
        
    except Exception as e:
        print(f"Pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_pipeline_with_sample_data():
    """Test pipeline with generated sample data"""
    print("Testing with sample academic data...")
    
    # Create sample chunked paper data
    sample_paper = {
        'filename': 'sample_graph_paper.pdf',
        'title': 'Novel Graph Algorithms for Large-Scale Networks',
        'total_chunks': 3,
        'chunk_distribution': {'abstract': 1, 'methodology': 1, 'results': 1},
        'chunks': [
            {
                'chunk_id': 'sample_chunk_001',
                'text': 'This paper presents novel algorithms for shortest path computation in large-scale networks. We introduce HiPerPath, a parallel implementation that achieves significant speedup over traditional approaches like Dijkstra algorithm.',
                'chunk_type': 'abstract',
                'section_title': 'Abstract',
                'filename': 'sample_graph_paper.pdf',
                'word_count': 28,
                'contains_algorithm': True,
                'contains_math': False,
                'contains_citations': False,
                'academic_terms': ['algorithm', 'shortest path', 'parallel', 'dijkstra', 'network']
            },
            {
                'chunk_id': 'sample_chunk_002', 
                'text': 'Our methodology employs a hybrid approach combining edge-centric initialization with vertex-by-vertex search. The algorithm maintains frontier sets for efficient pruning and uses parallel processing for scalability on large graphs.',
                'chunk_type': 'methodology',
                'section_title': 'Methods',
                'filename': 'sample_graph_paper.pdf',
                'word_count': 32,
                'contains_algorithm': True,
                'contains_math': True,
                'contains_citations': False,
                'academic_terms': ['algorithm', 'vertex', 'edge', 'parallel', 'graph', 'scalability']
            },
            {
                'chunk_id': 'sample_chunk_003',
                'text': 'Experimental results on synthetic and real-world networks demonstrate up to 10x speedup compared to baseline algorithms. Performance scales linearly with the number of processing cores on graphs with millions of vertices.',
                'chunk_type': 'results',
                'section_title': 'Results', 
                'filename': 'sample_graph_paper.pdf',
                'word_count': 30,
                'contains_algorithm': False,
                'contains_math': True,
                'contains_citations': False,
                'academic_terms': ['performance', 'scalability', 'vertex', 'parallel', 'network']
            }
        ]
    }
    
    # Save sample paper temporarily
    sample_file = PROCESSED_DIR / "chunked_sample_graph_paper.pdf.json"
    import json
    with open(sample_file, 'w', encoding='utf-8') as f:
        json.dump(sample_paper, f, indent=2)
    
    try:
        # Test pipeline
        pipeline = create_pipeline(
            embedding_model='minilm',
            vector_db_type='chromadb'
        )
        
        stats = pipeline.process_papers(
            chunked_files_dir=PROCESSED_DIR,
            use_cache=False,  # Force fresh processing
            cache_name="sample_test"
        )
        
        print(f"Sample pipeline completed:")
        print(f"  Chunks: {stats['chunks_processed']}")
        print(f"  Time: {stats['processing_time']:.1f}s")
        
        # Test search
        results = pipeline.search_papers("graph algorithms performance", top_k=3)
        print(f"\nSearch test: {len(results)} results found")
        
        if results:
            for i, result in enumerate(results):
                print(f"  {i+1}. {result['text'][:60]}... (score: {result['score']:.3f})")
        
        return True
        
    finally:
        # Cleanup sample file
        if sample_file.exists():
            sample_file.unlink()

def benchmark_models():
    """Benchmark different embedding models"""
    print("\nBenchmarking Embedding Models")
    print("=" * 40)
    
    sample_text = "Graph algorithms for shortest path computation in large networks using parallel processing techniques"
    
    models_to_test = ['minilm', 'mpnet']  # Start with smaller models
    
    success_count = 0
    for model_name in models_to_test:
        try:
            print(f"\nTesting {model_name}...")
            start_time = time.time()
            
            from retrieval.embeddings import AcademicEmbedder
            embedder = AcademicEmbedder(model_name)
            
            load_time = time.time() - start_time
            
            # Test embedding generation
            embed_start = time.time()
            embedding = embedder.embed_text(sample_text)
            embed_time = time.time() - embed_start
            
            print(f"  Load time: {load_time:.2f}s")
            print(f"  Embed time: {embed_time:.3f}s")
            print(f"  Embedding shape: {embedding.shape}")
            success_count += 1
            
        except Exception as e:
            print(f"  Failed: {e}")
    
    return success_count > 0

def main():
    """Main test function"""
    print("Academic Paper RAG - Embedding System Test")
    print("=" * 60)
    
    setup_logging("INFO")
    
    # Check dependencies
    print("Checking Dependencies...")
    if not check_dependencies():
        print("\nPlease install missing dependencies and try again.")
        return
    
    if not EMBEDDING_IMPORTS_OK:
        print("Embedding module imports failed. Check your Python path.")
        return
    
    # Run tests
    tests = [
        ("Embedding Models", test_embedding_models),
        ("Vector Store", test_vector_store), 
        ("Complete Pipeline", test_complete_pipeline),
        ("Model Benchmark", benchmark_models)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{'='*60}")
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"Test {test_name} crashed: {e}")
            results[test_name] = False
    
    # Summary
    print(f"\n{'='*60}")
    print("Test Summary:")
    
    for test_name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {test_name:<20}: {status}")
    
    passed_tests = sum(results.values())
    total_tests = len(results)
    
    print(f"\nOverall: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\nEmbedding system is ready!")
        print("Next steps:")
        print("  1. Process your chunked papers: python -m retrieval.embedding_pipeline")
        print("  2. Build the query interface")
        print("  3. Create the final RAG system")
    else:
        print("\nSome tests failed. Check error messages above.")

if __name__ == "__main__":
    main()
