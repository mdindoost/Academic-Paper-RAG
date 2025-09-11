"""
Integrated Academic Chunker - Works with improved PDF parser output
Creates properly-sized chunks from academic papers with section awareness
"""

import re
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
from loguru import logger

@dataclass
class AcademicChunk:
    """Represents a chunk of academic text with metadata"""
    text: str
    chunk_id: str
    chunk_type: str
    section_title: str
    page_numbers: List[int]
    start_char: int
    end_char: int
    word_count: int
    contains_algorithm: bool = False
    contains_math: bool = False
    contains_citations: bool = False
    academic_terms: List[str] = None
    
    def __post_init__(self):
        if self.academic_terms is None:
            self.academic_terms = []

@dataclass
class ChunkedPaper:
    """Complete chunked paper with metadata"""
    filename: str
    title: str
    chunks: List[AcademicChunk]
    total_chunks: int
    chunk_distribution: Dict[str, int]

class IntegratedAcademicChunker:
    """
    Chunker that works with improved PDF parser output
    Handles both well-segmented and under-segmented sections
    """
    
    def __init__(self, 
                 target_chunk_size: int = 400,
                 max_chunk_size: int = 600,
                 min_chunk_size: int = 200,
                 overlap_size: int = 50):
        """Initialize with reasonable chunk sizes for academic content"""
        self.target_chunk_size = target_chunk_size
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_size = overlap_size
        
        # Academic content patterns
        self.section_patterns = {
            'introduction': [r'\b(?:i\.?\s*)?introduction\b', r'\b1\.?\s*introduction\b'],
            'background': [r'\b(?:ii\.?\s*)?(?:background|preliminaries|related\s+work)\b'],
            'methods': [r'\b(?:iii\.?\s*)?(?:methods?|methodology|approach|algorithm)\b'],
            'results': [r'\b(?:iv\.?\s*)?(?:results?|experiments?|evaluation|performance)\b'],
            'discussion': [r'\b(?:v\.?\s*)?(?:discussion|analysis)\b'],
            'conclusion': [r'\b(?:vi\.?\s*)?(?:conclusion|summary|future\s+work)\b']
        }
        
        self.algorithm_patterns = [
            r'Algorithm\s+\d+[:\.].*?(?=\n\s*\n|\n\s*[A-Z]|\Z)',
            r'Procedure\s+\d+[:\.].*?(?=\n\s*\n|\n\s*[A-Z]|\Z)',
            r'Input:\s*.*?Output:\s*.*?(?=\n\s*\n|\Z)',
            r'begin\s*\n.*?\nend(?:\s|$)',
            r'for\s+.*?\s+do\s*\n.*?(?=\n\s*(?:end|done)|\n\s*\n)',
            r'while\s+.*?\s+do\s*\n.*?(?=\n\s*(?:end|done)|\n\s*\n)'
        ]
        
        self.math_patterns = [
            r'\$[^$]+\$',
            r'\\[a-zA-Z]+\{[^}]*\}',
            r'O\([^)]+\)', r'Θ\([^)]+\)', r'Ω\([^)]+\)',
            r'equation\s*\(\d+\)', r'formula\s*\(\d+\)'
        ]
        
        self.citation_patterns = [
            r'\[[0-9,\s\-]+\]',
            r'\([^)]*(?:19|20)\d{2}[^)]*\)',
            r'et\s+al\.',
            r'\w+\s+et\s+al\.\s*\([^)]*\d{4}[^)]*\)'
        ]
        
        # Comprehensive academic terms
        self.academic_terms = [
            # Graph theory core
            'graph', 'vertex', 'edge', 'node', 'tree', 'network', 'path', 'cycle',
            'subgraph', 'isomorphism', 'matching', 'connectivity', 'component',
            'directed', 'undirected', 'weighted', 'bipartite', 'planar',
            
            # Algorithms
            'algorithm', 'dijkstra', 'bellman-ford', 'floyd-warshall', 'kruskal', 'prim',
            'dfs', 'bfs', 'search', 'traversal', 'backtracking', 'pruning',
            
            # Complexity
            'complexity', 'polynomial', 'exponential', 'np-hard', 'np-complete',
            'time complexity', 'space complexity', 'worst-case', 'best-case',
            
            # Performance
            'performance', 'scalability', 'parallel', 'optimization', 'efficiency',
            'speedup', 'throughput', 'latency', 'memory', 'cpu'
        ]
    def _force_split_by_size(self, text: str, section_title: str, section_type: str) -> List[Dict[str, Any]]:
        """Force split large text by size, ignoring content boundaries"""
        chunks = []
        words = text.split()
        current_chunk_words = []
        current_size = 0
        
        for word in words:
            word_size = len(word) + 1  # +1 for space
            
            if current_size + word_size > self.max_chunk_size and current_chunk_words:
                # Finalize current chunk
                chunk_text = ' '.join(current_chunk_words)
                features = self.detect_content_features(chunk_text)
                chunks.append({
                    'text': chunk_text,
                    'section_title': section_title,
                    'section_type': section_type,
                    'start_char': 0,
                    'end_char': len(chunk_text),
                    'features': features
                })
                
                # Start new chunk
                current_chunk_words = [word]
                current_size = word_size
            else:
                current_chunk_words.append(word)
                current_size += word_size
        
        # Add final chunk
        if current_chunk_words:
            chunk_text = ' '.join(current_chunk_words)
            features = self.detect_content_features(chunk_text)
            chunks.append({
                'text': chunk_text,
                'section_title': section_title,
                'section_type': section_type,
                'start_char': 0,
                'end_char': len(chunk_text),
                'features': features
            })
        
        return chunks
    def clean_text(self, text: str) -> str:
        """Clean text while preserving academic structure"""
        # Fix common PDF artifacts
        text = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', text)  # dehyphenate
        text = re.sub(r'([.!?])\s*\n\s*([A-Z])', r'\1 \2', text)  # fix sentence breaks
        text = re.sub(r'[ \t]+', ' ', text)  # normalize spaces
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # normalize paragraphs
        return text.strip()
    
    def detect_subsections_in_large_section(self, text: str) -> List[Tuple[str, str, int, int]]:
        """
        Detect subsections within a large section
        Returns list of (subsection_title, subsection_type, start_pos, end_pos)
        """
        subsections = []
        
        # Look for numbered subsections (A., B., 1., 2., etc.)
        patterns = [
            r'\n\s*([A-Z]\.)\s+([A-Z][^.!?]*?)(?=\n)',
            r'\n\s*(\d+\.)\s+([A-Z][^.!?]*?)(?=\n)',
            r'\n\s*([IVX]+\.)\s+([A-Z][^.!?]*?)(?=\n)'
        ]
        
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.MULTILINE):
                start = match.start()
                title = f"{match.group(1)} {match.group(2)}"
                
                # Classify subsection type
                title_lower = title.lower()
                section_type = 'subsection'
                for stype, patterns in self.section_patterns.items():
                    if any(re.search(p, title_lower) for p in patterns):
                        section_type = stype
                        break
                
                subsections.append((title, section_type, start, match.end()))
        
        # Sort by position and add end positions
        subsections.sort(key=lambda x: x[2])
        
        # Calculate end positions
        final_subsections = []
        for i, (title, stype, start, _) in enumerate(subsections):
            if i + 1 < len(subsections):
                end = subsections[i + 1][2]
            else:
                end = len(text)
            final_subsections.append((title, stype, start, end))
        
        return final_subsections
    
    def detect_content_features(self, text: str) -> Dict[str, Any]:
        """Detect features in text chunk"""
        features = {
            'contains_algorithm': False,
            'contains_math': False,
            'contains_citations': False,
            'academic_terms': [],
            'algorithm_count': 0,
            'citation_count': 0,
            'math_expression_count': 0
        }
        
        # Algorithm detection
        for pattern in self.algorithm_patterns:
            if re.search(pattern, text, re.IGNORECASE | re.DOTALL):
                features['contains_algorithm'] = True
                features['algorithm_count'] += len(re.findall(pattern, text, re.IGNORECASE | re.DOTALL))
        
        # Math detection
        for pattern in self.math_patterns:
            matches = re.findall(pattern, text)
            if matches:
                features['contains_math'] = True
                features['math_expression_count'] += len(matches)
        
        # Citation detection
        for pattern in self.citation_patterns:
            matches = re.findall(pattern, text)
            if matches:
                features['contains_citations'] = True
                features['citation_count'] += len(matches)
        
        # Academic terms
        text_lower = text.lower()
        found_terms = []
        for term in self.academic_terms:
            if term.lower() in text_lower:
                found_terms.append(term)
        
        features['academic_terms'] = found_terms[:15]  # Limit to 15 terms
        return features
    
    def create_intelligent_chunks(self, content: str, section_title: str, section_type: str) -> List[Dict[str, Any]]:
        """Create intelligent chunks from section content"""
        if len(content) > 2000:
            return self._force_split_by_size(content, section_title, section_type)

        # If content is small enough, keep as single chunk
        if len(content) <= self.max_chunk_size:
            features = self.detect_content_features(content)
            return [{
                'text': content,
                'section_title': section_title,
                'section_type': section_type,
                'start_char': 0,
                'end_char': len(content),
                'features': features
            }]
        
        chunks = []
        
        # First, check if this large section has detectable subsections
        subsections = self.detect_subsections_in_large_section(content)
        
        if subsections:
            # Process each subsection
            last_end = 0
            
            for title, stype, start, end in subsections:
                # Add any content before this subsection
                if start > last_end:
                    pre_content = content[last_end:start].strip()
                    if pre_content and len(pre_content) >= self.min_chunk_size:
                        pre_chunks = self._split_text_intelligently(pre_content, section_title, section_type)
                        chunks.extend(pre_chunks)
                
                # Process the subsection content
                subsection_content = content[start:end].strip()
                if subsection_content:
                    sub_chunks = self._split_text_intelligently(subsection_content, title, stype)
                    chunks.extend(sub_chunks)
                
                last_end = end
            
            # Add any remaining content
            if last_end < len(content):
                remaining = content[last_end:].strip()
                if remaining and len(remaining) >= self.min_chunk_size:
                    remaining_chunks = self._split_text_intelligently(remaining, section_title, section_type)
                    chunks.extend(remaining_chunks)
        
        else:
            # No clear subsections, split intelligently by content
            chunks = self._split_text_intelligently(content, section_title, section_type)
        
        return chunks
    
    def _split_text_intelligently(self, text: str, section_title: str, section_type: str) -> List[Dict[str, Any]]:
        """Split text into chunks at natural boundaries"""
        
        if len(text) <= self.target_chunk_size:
            features = self.detect_content_features(text)
            return [{
                'text': text,
                'section_title': section_title,
                'section_type': section_type,
                'start_char': 0,
                'end_char': len(text),
                'features': features
            }]
        
        # Split by paragraphs, then by sentences if needed
        paragraphs = re.split(r'\n\s*\n', text)
        
        chunks = []
        current_chunk = ""
        current_start = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # Check if adding this paragraph would exceed max size
            if current_chunk and len(current_chunk) + len(paragraph) + 2 > self.max_chunk_size:
                # Finalize current chunk
                if len(current_chunk.strip()) >= self.min_chunk_size:
                    features = self.detect_content_features(current_chunk)
                    chunks.append({
                        'text': current_chunk.strip(),
                        'section_title': section_title,
                        'section_type': section_type,
                        'start_char': current_start,
                        'end_char': current_start + len(current_chunk),
                        'features': features
                    })
                    current_start += len(current_chunk)
                
                current_chunk = paragraph + "\n\n"
            else:
                current_chunk += paragraph + "\n\n"
        
        # Add final chunk
        if current_chunk.strip():
            features = self.detect_content_features(current_chunk)
            chunks.append({
                'text': current_chunk.strip(),
                'section_title': section_title,
                'section_type': section_type,
                'start_char': current_start,
                'end_char': current_start + len(current_chunk),
                'features': features
            })
        
        return chunks
    
    def chunk_academic_paper(self, processed_paper_path: Path) -> ChunkedPaper:
        """Main chunking function for improved parser output"""
        logger.info(f"Chunking academic paper: {processed_paper_path.name}")
        
        # Load processed paper
        with open(processed_paper_path, 'r', encoding='utf-8') as f:
            paper_data = json.load(f)
        
        filename = paper_data['filename']
        title = paper_data['metadata'].get('title', filename.replace('.pdf', ''))
        sections = paper_data.get('sections', [])
        
        all_chunks = []
        chunk_id = 0
        
        # Process each section
        for section in sections:
            section_title = section['title']
            section_type = section['section_type']
            content = section['content']
            
            # Clean content
            clean_content = self.clean_text(content)
            
            if len(clean_content) < self.min_chunk_size:
                logger.debug(f"Skipping short section: {section_title} ({len(clean_content)} chars)")
                continue
            
            # Create chunks for this section
            section_chunks = self.create_intelligent_chunks(clean_content, section_title, section_type)
            
            # Convert to AcademicChunk objects
            for chunk_data in section_chunks:
                chunk = AcademicChunk(
                    text=chunk_data['text'],
                    chunk_id=f"{filename}_chunk_{chunk_id:04d}",
                    chunk_type=chunk_data['section_type'],
                    section_title=chunk_data['section_title'],
                    page_numbers=[section.get('page_start', 1)],
                    start_char=chunk_data['start_char'],
                    end_char=chunk_data['end_char'],
                    word_count=len(chunk_data['text'].split()),
                    contains_algorithm=chunk_data['features']['contains_algorithm'],
                    contains_math=chunk_data['features']['contains_math'],
                    contains_citations=chunk_data['features']['contains_citations'],
                    academic_terms=chunk_data['features']['academic_terms']
                )
                all_chunks.append(chunk)
                chunk_id += 1
        
        # Calculate distribution
        chunk_distribution = {}
        for chunk in all_chunks:
            chunk_type = chunk.chunk_type
            chunk_distribution[chunk_type] = chunk_distribution.get(chunk_type, 0) + 1
        
        chunked_paper = ChunkedPaper(
            filename=filename,
            title=title,
            chunks=all_chunks,
            total_chunks=len(all_chunks),
            chunk_distribution=chunk_distribution
        )
        
        avg_size = sum(len(c.text) for c in all_chunks) // len(all_chunks) if all_chunks else 0
        logger.success(f"Successfully chunked {filename}: {len(all_chunks)} chunks (avg {avg_size} chars)")
        return chunked_paper
    
    def save_chunked_paper(self, chunked_paper: ChunkedPaper, output_dir: Path) -> Path:
        """Save chunked paper to JSON file"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        safe_filename = re.sub(r'[^\w\-_\.]', '_', chunked_paper.filename)
        output_file = output_dir / f"chunked_{safe_filename}.json"
        
        chunked_data = {
            'filename': chunked_paper.filename,
            'title': chunked_paper.title,
            'total_chunks': chunked_paper.total_chunks,
            'chunk_distribution': chunked_paper.chunk_distribution,
            'chunks': [asdict(chunk) for chunk in chunked_paper.chunks]
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunked_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved chunked paper to {output_file}")
        return output_file

def main():
    """Test the integrated chunker"""
    from config.settings import PROCESSED_DIR
    
    chunker = IntegratedAcademicChunker(
        target_chunk_size=800,
        max_chunk_size=1200,
        min_chunk_size=300,
        overlap_size=100
    )
    
    # Find processed JSON files
    json_files = list(PROCESSED_DIR.glob("*.json"))
    json_files = [f for f in json_files if not f.name.startswith("chunked_")]
    
    if not json_files:
        print(f"No processed JSON files found in {PROCESSED_DIR}")
        return
    
    for json_file in json_files:
        try:
            chunked_paper = chunker.chunk_academic_paper(json_file)
            output_file = chunker.save_chunked_paper(chunked_paper, PROCESSED_DIR)
            
            print(f"\n📄 Chunked: {chunked_paper.filename}")
            print(f"   Title: {chunked_paper.title}")
            print(f"   Total chunks: {chunked_paper.total_chunks}")
            print(f"   Distribution: {chunked_paper.chunk_distribution}")
            
        except Exception as e:
            print(f"❌ Failed to chunk {json_file.name}: {e}")

if __name__ == "__main__":
    main()
