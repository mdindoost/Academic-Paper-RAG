#!/usr/bin/env python3
"""
Test the integrated academic chunker with improved PDF parser output
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from processing.integrated_chunker import IntegratedAcademicChunker
from utils.helpers import setup_logging
from config.settings import PROCESSED_DIR

def analyze_chunking_results(chunked_paper) -> Dict[str, Any]:
    """Analyze the quality of chunking results"""
    stats = {
        'total_chunks': chunked_paper.total_chunks,
        'chunk_types': chunked_paper.chunk_distribution,
        'avg_chunk_size': 0,
        'algorithm_chunks': 0,
        'math_chunks': 0,
        'citation_chunks': 0,
        'size_distribution': {'small': 0, 'medium': 0, 'large': 0}
    }
    
    if not chunked_paper.chunks:
        return stats
    
    total_chars = sum(len(chunk.text) for chunk in chunked_paper.chunks)
    stats['avg_chunk_size'] = total_chars // len(chunked_paper.chunks)
    
    for chunk in chunked_paper.chunks:
        # Count special content
        if chunk.contains_algorithm:
            stats['algorithm_chunks'] += 1
        if chunk.contains_math:
            stats['math_chunks'] += 1
        if chunk.contains_citations:
            stats['citation_chunks'] += 1
        
        # Size analysis
        chunk_size = len(chunk.text)
        if chunk_size < 400:
            stats['size_distribution']['small'] += 1
        elif chunk_size < 900:
            stats['size_distribution']['medium'] += 1
        else:
            stats['size_distribution']['large'] += 1
    
    return stats

def display_chunk_samples(chunks: list, max_samples: int = 5):
    """Display sample chunks for inspection"""
    print(f"\n📋 Chunk Samples (showing first {min(max_samples, len(chunks))} chunks):")
    print("=" * 80)
    
    for i, chunk in enumerate(chunks[:max_samples]):
        print(f"\n🔹 Chunk {i+1}: [{chunk.chunk_type.upper()}] {chunk.section_title}")
        print(f"   ID: {chunk.chunk_id}")
        print(f"   Size: {len(chunk.text)} chars, {chunk.word_count} words")
        
        # Show special content flags
        flags = []
        if chunk.contains_algorithm:
            flags.append("🔧 Algorithm")
        if chunk.contains_math:
            flags.append("🔢 Math")
        if chunk.contains_citations:
            flags.append("📚 Citations")
        if chunk.academic_terms:
            flags.append(f"🎓 Terms({len(chunk.academic_terms)})")
        
        if flags:
            print(f"   Features: {' | '.join(flags)}")
        
        # Show text preview
        preview_text = chunk.text.replace('\n', ' ')[:200]
        print(f"   Preview: {preview_text}...")
        
        if chunk.academic_terms:
            print(f"   Academic terms: {', '.join(chunk.academic_terms[:5])}")

def test_chunker_on_paper(json_file: Path):
    """Test chunker on a specific paper"""
    print(f"\n🔍 Testing Integrated Chunker on: {json_file.name}")
    print("=" * 70)
    
    # Load original processed data for comparison
    with open(json_file, 'r', encoding='utf-8') as f:
        paper_data = json.load(f)
    
    print(f"📄 Original Paper Data:")
    print(f"   Title: {paper_data['metadata'].get('title', 'N/A')}")
    print(f"   Authors: {len(paper_data['metadata'].get('authors', []))}")
    print(f"   Sections: {len(paper_data.get('sections', []))}")
    print(f"   Total pages: {paper_data.get('total_pages', 'N/A')}")
    
    # Show section breakdown
    sections = paper_data.get('sections', [])
    if sections:
        print(f"\n📚 Original Sections:")
        for i, section in enumerate(sections):
            content_length = len(section.get('content', ''))
            print(f"   {i+1:2d}. [{section.get('section_type', 'unknown'):12}] {section.get('title', 'N/A')[:50]:<50} ({content_length:4d} chars)")
    
    # Initialize chunker
    chunker = IntegratedAcademicChunker(
        target_chunk_size=800,
        max_chunk_size=1200,
        min_chunk_size=300,
        overlap_size=100
    )
    
    try:
        # Chunk the paper
        chunked_paper = chunker.chunk_academic_paper(json_file)
        
        print(f"\n✅ Chunking Results:")
        print(f"   📊 Total chunks created: {chunked_paper.total_chunks}")
        print(f"   📏 Average chunk size: {sum(len(c.text) for c in chunked_paper.chunks) // len(chunked_paper.chunks) if chunked_paper.chunks else 0} characters")
        
        # Show chunk distribution
        print(f"\n📊 Chunk Type Distribution:")
        total_chunks = chunked_paper.total_chunks
        for chunk_type, count in chunked_paper.chunk_distribution.items():
            percentage = (count / total_chunks) * 100 if total_chunks > 0 else 0
            print(f"   {chunk_type:15}: {count:3d} chunks ({percentage:5.1f}%)")
        
        # Quality analysis
        stats = analyze_chunking_results(chunked_paper)
        print(f"\n📈 Quality Analysis:")
        print(f"   🔧 Algorithm chunks: {stats['algorithm_chunks']}")
        print(f"   🔢 Math chunks: {stats['math_chunks']}")
        print(f"   📚 Citation chunks: {stats['citation_chunks']}")
        
        # Size distribution
        print(f"\n📏 Size Distribution:")
        print(f"   Small (<400 chars): {stats['size_distribution']['small']}")
        print(f"   Medium (400-900): {stats['size_distribution']['medium']}")
        print(f"   Large (>900 chars): {stats['size_distribution']['large']}")
        
        # Show sample chunks
        display_chunk_samples(chunked_paper.chunks, max_samples=5)
        
        # Save chunked version
        output_file = chunker.save_chunked_paper(chunked_paper, PROCESSED_DIR)
        print(f"\n💾 Saved chunked version to: {output_file}")
        
        return chunked_paper
        
    except Exception as e:
        print(f"❌ Failed to chunk paper: {e}")
        import traceback
        traceback.print_exc()
        return None

def compare_chunking_efficiency():
    """Compare chunking results across papers"""
    print(f"\n📊 Chunking Efficiency Comparison")
    print("=" * 60)
    
    # Find processed files
    json_files = list(PROCESSED_DIR.glob("*.json"))
    json_files = [f for f in json_files if not f.name.startswith("chunked_")]
    
    if not json_files:
        print("❌ No processed JSON files found!")
        return
    
    results = []
    
    for json_file in json_files:
        print(f"\n{'='*80}")
        chunked_paper = test_chunker_on_paper(json_file)
        
        if chunked_paper:
            # Calculate efficiency metrics
            total_chars = sum(len(chunk.text) for chunk in chunked_paper.chunks)
            avg_chunk_size = total_chars // len(chunked_paper.chunks) if chunked_paper.chunks else 0
            
            results.append({
                'filename': chunked_paper.filename,
                'title': chunked_paper.title[:50],
                'total_chunks': chunked_paper.total_chunks,
                'avg_chunk_size': avg_chunk_size,
                'chunk_distribution': chunked_paper.chunk_distribution,
                'algorithm_chunks': sum(1 for c in chunked_paper.chunks if c.contains_algorithm),
                'math_chunks': sum(1 for c in chunked_paper.chunks if c.contains_math),
                'citation_chunks': sum(1 for c in chunked_paper.chunks if c.contains_citations)
            })
    
    # Final summary
    if results:
        print(f"\n{'='*80}")
        print(f"🎉 Final Chunking Summary")
        print(f"   📊 Total papers processed: {len(results)}")
        
        # Aggregate statistics
        total_chunks = sum(r['total_chunks'] for r in results)
        avg_chunks_per_paper = total_chunks / len(results)
        avg_chunk_size = sum(r['avg_chunk_size'] for r in results) / len(results)
        total_algo_chunks = sum(r['algorithm_chunks'] for r in results)
        total_math_chunks = sum(r['math_chunks'] for r in results)
        total_citation_chunks = sum(r['citation_chunks'] for r in results)
        
        print(f"   📄 Average chunks per paper: {avg_chunks_per_paper:.1f}")
        print(f"   📏 Average chunk size: {avg_chunk_size:.0f} characters")
        print(f"   🔧 Total algorithm chunks: {total_algo_chunks}")
        print(f"   🔢 Total math chunks: {total_math_chunks}")
        print(f"   📚 Total citation chunks: {total_citation_chunks}")
        
        print(f"\n📋 Per-Paper Results:")
        print(f"{'Filename':<30} {'Chunks':>7} {'Avg Size':>9} {'Algo':>5} {'Math':>5} {'Cite':>5}")
        print("-" * 70)
        for result in results:
            print(f"{result['filename'][:29]:<30} "
                  f"{result['total_chunks']:>7} "
                  f"{result['avg_chunk_size']:>9} "
                  f"{result['algorithm_chunks']:>5} "
                  f"{result['math_chunks']:>5} "
                  f"{result['citation_chunks']:>5}")

def main():
    """Main test function"""
    print("🚀 Integrated Academic Chunker Test")
    print("Works with improved PDF parser output")
    print("=" * 70)
    
    setup_logging("INFO")
    
    compare_chunking_efficiency()
    
    print(f"\n🚀 Next Steps:")
    print(f"   1. Review chunked files in {PROCESSED_DIR}")
    print(f"   2. Verify chunk sizes are reasonable (300-1200 chars)")
    print(f"   3. Check academic content preservation")
    print(f"   4. Move to embedding generation if satisfied")

if __name__ == "__main__":
    main()