#!/usr/bin/env python3
"""
Test the improved flexible academic chunker
"""

import sys
import re
import json
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from improved_chunker import FlexibleAcademicChunker
from utils.helpers import setup_logging
from config.settings import PROCESSED_DIR

def compare_chunking_approaches(json_file: Path):
    """Compare old vs new chunking approach"""
    print(f"\n🔄 Testing Improved Chunker on: {json_file.name}")
    print("=" * 70)
    
    # Test new flexible chunker
    flexible_chunker = FlexibleAcademicChunker(
        target_chunk_size=800,    # Larger chunks
        max_chunk_size=1200,      # Even larger max
        min_chunk_size=300,       # Reasonable minimum
        overlap_size=100          # Better overlap
    )
    
    try:
        chunked_paper = flexible_chunker.chunk_academic_paper(json_file)
        
        print(f"✅ Improved Chunking Results:")
        print(f"   📄 Title: {chunked_paper.title}")
        print(f"   📊 Total chunks: {chunked_paper.total_chunks}")
        
        # Calculate average chunk size
        total_chars = sum(len(chunk.text) for chunk in chunked_paper.chunks)
        avg_chunk_size = total_chars // len(chunked_paper.chunks) if chunked_paper.chunks else 0
        print(f"   📏 Average chunk size: {avg_chunk_size} characters")
        
        # Show distribution
        print(f"\n📊 Chunk Distribution:")
        for chunk_type, count in chunked_paper.chunk_distribution.items():
            percentage = (count / chunked_paper.total_chunks) * 100
            print(f"   {chunk_type:15}: {count:3d} chunks ({percentage:5.1f}%)")
        
        # Quality metrics
        algo_chunks = sum(1 for chunk in chunked_paper.chunks if chunk.contains_algorithm)
        math_chunks = sum(1 for chunk in chunked_paper.chunks if chunk.contains_math)
        citation_chunks = sum(1 for chunk in chunked_paper.chunks if chunk.contains_citations)
        
        print(f"\n🎯 Content Analysis:")
        print(f"   🔧 Algorithm chunks: {algo_chunks}")
        print(f"   🔢 Math chunks: {math_chunks}")
        print(f"   📚 Citation chunks: {citation_chunks}")
        
        # Size distribution
        small_chunks = sum(1 for chunk in chunked_paper.chunks if len(chunk.text) < 400)
        medium_chunks = sum(1 for chunk in chunked_paper.chunks if 400 <= len(chunk.text) < 900)
        large_chunks = sum(1 for chunk in chunked_paper.chunks if len(chunk.text) >= 900)
        
        print(f"\n📏 Size Distribution:")
        print(f"   Small (<400 chars): {small_chunks}")
        print(f"   Medium (400-900): {medium_chunks}")
        print(f"   Large (>900 chars): {large_chunks}")
        
        # Show sample chunks
        print(f"\n📋 Sample Chunks:")
        for i, chunk in enumerate(chunked_paper.chunks[:3]):
            print(f"\n🔹 Chunk {i+1}: [{chunk.chunk_type.upper()}] {chunk.section_title}")
            print(f"   Size: {len(chunk.text)} chars | Words: {chunk.word_count}")
            
            # Features
            features = []
            if chunk.contains_algorithm:
                features.append("🔧 Algorithm")
            if chunk.contains_math:
                features.append("🔢 Math")
            if chunk.contains_citations:
                features.append("📚 Citations")
            if chunk.academic_terms:
                features.append(f"🎓 Terms({len(chunk.academic_terms)})")
            
            if features:
                print(f"   Features: {' | '.join(features)}")
            
            # Preview
            preview = chunk.text.replace('\n', ' ')[:150]
            print(f"   Preview: {preview}...")
            
            if chunk.academic_terms:
                terms_preview = ', '.join(chunk.academic_terms[:5])
                print(f"   Terms: {terms_preview}")
        
        # Save results
        output_file = flexible_chunker.save_chunked_paper(chunked_paper, PROCESSED_DIR)
        print(f"\n💾 Saved to: {output_file}")
        
        return chunked_paper
        
    except Exception as e:
        print(f"❌ Error with improved chunker: {e}")
        import traceback
        traceback.print_exc()
        return None

def analyze_paper_structure(json_file: Path):
    """Analyze the structure of the original paper"""
    print(f"\n🔍 Analyzing Paper Structure: {json_file.name}")
    print("=" * 50)
    
    import json
    with open(json_file, 'r', encoding='utf-8') as f:
        paper_data = json.load(f)
    
    full_text = paper_data['full_text']
    
    # Look for section headers
    lines = full_text.split('\n')
    potential_sections = []
    
    for i, line in enumerate(lines[:50]):  # Check first 50 lines
        line_clean = line.strip()
        if not line_clean:
            continue
            
        # Check for section patterns
        if (re.match(r'^\s*(?:[IVX]+\.?|\d+\.?)\s+[A-Z]', line_clean) or
            line_clean.isupper() and len(line_clean.split()) <= 5 or
            (re.match(r'^[A-Z][a-z].*[A-Za-z]$', line_clean) and len(line_clean.split()) <= 6)):
            potential_sections.append(f"Line {i+1}: {line_clean}")
    
    print("📋 Detected Section Headers:")
    for section in potential_sections[:10]:  # Show first 10
        print(f"   {section}")
    
    # Check for abstract
    abstract_match = re.search(r'Abstract[:\—\-\s]*\n(.*?)(?=\n\s*(?:I\.?\s*|1\.?\s*)?(?:INTRODUCTION|Introduction)\b)', 
                              full_text, re.IGNORECASE | re.DOTALL)
    
    if abstract_match:
        abstract_content = abstract_match.group(1).strip()
        abstract_length = len(abstract_content)
        print(f"\n📄 Abstract Found: {abstract_length} characters")
        if abstract_length < 50:
            print(f"   ⚠️  Abstract seems too short: '{abstract_content[:100]}...'")
    else:
        print(f"\n❌ No clear abstract found")

def main():
    """Main test function"""
    print("🚀 Improved Academic Chunker Test")
    print("=" * 60)
    
    setup_logging("INFO")
    
    # Find processed files
    json_files = list(PROCESSED_DIR.glob("*.json"))
    json_files = [f for f in json_files if not f.name.startswith("chunked_")]
    
    if not json_files:
        print("❌ No processed JSON files found!")
        return
    
    print(f"📁 Found {len(json_files)} papers to test:")
    for i, json_file in enumerate(json_files, 1):
        print(f"   {i}. {json_file.name}")
    
    # Test each paper
    results = []
    for json_file in json_files:
        # Analyze original structure
        analyze_paper_structure(json_file)
        
        # Test improved chunker
        result = compare_chunking_approaches(json_file)
        if result:
            results.append({
                'filename': result.filename,
                'title': result.title,
                'total_chunks': result.total_chunks,
                'avg_chunk_size': sum(len(c.text) for c in result.chunks) // len(result.chunks)
            })
        
        print("\n" + "="*80 + "\n")
    
    # Final summary
    if results:
        print("🎉 Final Summary:")
        print(f"   Successfully processed: {len(results)} papers")
        
        total_chunks = sum(r['total_chunks'] for r in results)
        avg_chunks_per_paper = total_chunks / len(results)
        avg_chunk_size = sum(r['avg_chunk_size'] for r in results) / len(results)
        
        print(f"   Average chunks per paper: {avg_chunks_per_paper:.1f}")
        print(f"   Average chunk size: {avg_chunk_size:.0f} characters")
        print(f"   Total chunks created: {total_chunks}")
        
        print(f"\n📊 Per-Paper Results:")
        for result in results:
            print(f"   📄 {result['filename'][:30]:<30} | {result['total_chunks']:2d} chunks | {result['avg_chunk_size']:3d} chars avg")

if __name__ == "__main__":
    main()
