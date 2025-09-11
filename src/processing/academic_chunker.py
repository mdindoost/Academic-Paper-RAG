"""
Academic Paper Chunker - Specialized text chunking for research papers
Handles academic paper structure, preserves algorithms, and maintains context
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
    chunk_type: str  # 'abstract', 'introduction', 'method', 'algorithm', 'result', 'conclusion', 'reference', 'general'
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

class AcademicChunker:
    """
    Advanced chunker specifically designed for academic papers
    Preserves paper structure and important academic content
    """
    
    def __init__(self, 
                 target_chunk_size: int = 512,
                 max_chunk_size: int = 800,
                 min_chunk_size: int = 100,
                 overlap_size: int = 50):
        """
        Initialize the academic chunker
        
        Args:
            target_chunk_size: Target size for chunks (in characters)
            max_chunk_size: Maximum allowed chunk size
            min_chunk_size: Minimum chunk size before merging
            overlap_size: Overlap between adjacent chunks
        """
        self.target_chunk_size = target_chunk_size
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_size = overlap_size
        
        # Academic section patterns (improved)
        self.section_patterns = {
            'abstract': [
                r'\bAbstract\b[\s\—\-]*\n',
                r'\bABSTRACT\b[\s\—\-]*\n',
                r'^\s*Abstract[\s\—\-]*$'
            ],
            'introduction': [
                r'\b(?:I\.?\s*)?Introduction\b',
                r'\b1\.?\s*Introduction\b',
                r'^\s*(?:I\.?\s*)?INTRODUCTION\s*$'
            ],
            'related_work': [
                r'\b(?:II\.?\s*)?(?:Related\s+Work|Literature\s+Review|Background)\b',
                r'\b2\.?\s*(?:Related\s+Work|Literature\s+Review|Background)\b'
            ],
            'methodology': [
                r'\b(?:III\.?\s*)?(?:Methodology|Methods?|Approach|Algorithm)\b',
                r'\b3\.?\s*(?:Methodology|Methods?|Approach)\b'
            ],
            'results': [
                r'\b(?:IV\.?\s*)?(?:Results?|Experiments?|Evaluation|Performance)\b',
                r'\b4\.?\s*(?:Results?|Experiments?|Evaluation)\b'
            ],
            'discussion': [
                r'\b(?:V\.?\s*)?(?:Discussion|Analysis)\b',
                r'\b5\.?\s*(?:Discussion|Analysis)\b'
            ],
            'conclusion': [
                r'\b(?:VI\.?\s*)?(?:Conclusion|Summary|Future\s+Work)\b',
                r'\b6\.?\s*(?:Conclusion|Summary)\b'
            ],
            'references': [
                r'\b(?:VII\.?\s*)?(?:References|Bibliography)\b',
                r'\bREFERENCES\b'
            ]
        }
        
        # Algorithm detection patterns
        self.algorithm_patterns = [
            r'Algorithm\s+\d+:',
            r'Procedure\s+\d+:',
            r'Input:\s*.*\nOutput:',
            r'begin\s*\n.*\nend',
            r'for\s+.*\s+do\s*\n',
            r'while\s+.*\s+do\s*\n',
            r'if\s+.*\s+then\s*\n'
        ]
        
        # Mathematical content patterns
        self.math_patterns = [
            r'\$[^$]+\$',
            r'\\[a-zA-Z]+\{[^}]*\}',
            r'\\begin\{[^}]+\}.*?\\end\{[^}]+\}',
            r'O\([^)]+\)',
            r'Θ\([^)]+\)',
            r'Ω\([^)]+\)'
        ]
        
        # Citation patterns
        self.citation_patterns = [
            r'\[[0-9,\s\-]+\]',
            r'\([^)]*(?:19|20)\d{2}[^)]*\)',
            r'et\s+al\.',
            r'\(\w+\s+et\s+al\.\s*,\s*\d{4}\)'
        ]
        
        # Graph theory terms for academic categorization
        self.graph_theory_terms = [
            'graph', 'vertex', 'edge', 'node', 'tree', 'network', 'path', 'cycle',
            'component', 'subgraph', 'isomorphism', 'algorithm', 'complexity',
            'shortest path', 'spanning tree', 'connectivity', 'matching', 'flow',
            'bipartite', 'planar', 'directed', 'undirected', 'weighted'
        ]

	# Complexity and performance terms
        self.complexity_terms = [
            'O(', 'Θ(', 'Ω(', 'o(', 'ω(',  # Big O notation
            'polynomial', 'exponential', 'logarithmic', 'linear', 'quadratic', 'cubic',
            'np-hard', 'np-complete', 'p-time', 'exp-time', 'pspace',
            'approximation ratio', 'competitive ratio', 'time complexity', 'space complexity',
            'worst-case', 'best-case', 'average-case', 'amortized',
            'running time', 'execution time', 'computational complexity',
            'tractable', 'intractable', 'decidable', 'undecidable'
        ]    
    def clean_and_normalize_text(self, text: str) -> str:
        """Clean and normalize text while preserving academic structure"""
        
        # Remove page headers/footers (common patterns)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)  # Page numbers
        text = re.sub(r'\n\s*--- Page \d+ ---\s*\n', '\n', text)  # Our page markers
        
        # Fix hyphenation across lines
        text = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', text)
        
        # Fix sentence breaks
        text = re.sub(r'([.!?])\s*\n\s*([A-Z])', r'\1 \2', text)
        
        # Normalize whitespace but preserve paragraphs
        text = re.sub(r'[ \t]+', ' ', text)  # Multiple spaces to single
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # Multiple newlines to double
        
        # Preserve math formulas
        text = re.sub(r'(\$[^$]+\$)', r' \1 ', text)
        
        # Fix common PDF artifacts
        text = re.sub(r'ﬁ', 'fi', text)
        text = re.sub(r'ﬂ', 'fl', text)
        text = re.sub(r'ﬀ', 'ff', text)
        
        return text.strip()
    
    def extract_abstract(self, text: str) -> Tuple[Optional[str], str]:
        """
        Extract abstract from paper text and return (abstract, remaining_text)
        """
        # Try multiple abstract patterns
        for pattern in self.section_patterns['abstract']:
            # Look for abstract section
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                start_pos = match.end()
                
                # Find where abstract ends (next section or specific patterns)
                end_patterns = [
                    r'\n\s*(?:I\.?\s*)?(?:INTRODUCTION|Introduction)\b',
                    r'\n\s*(?:1\.?\s*)?(?:INTRODUCTION|Introduction)\b',
                    r'\n\s*(?:Keywords?|Index\s+Terms?):',
                    r'\n\s*\d+\.\s*[A-Z]',  # Numbered section
                    r'\n\s*[IVX]+\.\s*[A-Z]'  # Roman numeral section
                ]
                
                end_pos = len(text)
                for end_pattern in end_patterns:
                    end_match = re.search(end_pattern, text[start_pos:], re.IGNORECASE | re.MULTILINE)
                    if end_match:
                        end_pos = start_pos + end_match.start()
                        break
                
                abstract_text = text[start_pos:end_pos].strip()
                
                # Clean abstract
                abstract_text = re.sub(r'\n+', ' ', abstract_text)
                abstract_text = re.sub(r'\s+', ' ', abstract_text)
                
                # Validate abstract length
                if 50 <= len(abstract_text) <= 2000:
                    remaining_text = text[:match.start()] + text[end_pos:]
                    return abstract_text, remaining_text
        
        return None, text
    
    def identify_sections(self, text: str) -> List[Dict[str, Any]]:
        """
        Identify major sections in the academic paper
        """
        sections = []
        
        # Find all section headers
        for section_type, patterns in self.section_patterns.items():
            for pattern in patterns:
                matches = list(re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
                for match in matches:
                    sections.append({
                        'type': section_type,
                        'start': match.start(),
                        'end': match.end(),
                        'title': match.group().strip(),
                        'full_match': match
                    })
        
        # Sort sections by position
        sections.sort(key=lambda x: x['start'])
        
        # Add content between sections
        processed_sections = []
        for i, section in enumerate(sections):
            # Content starts after the header
            content_start = section['end']
            
            # Content ends at next section or end of text
            if i + 1 < len(sections):
                content_end = sections[i + 1]['start']
            else:
                content_end = len(text)
            
            content = text[content_start:content_end].strip()
            
            if content:  # Only add sections with content
                processed_sections.append({
                    'type': section['type'],
                    'title': section['title'],
                    'content': content,
                    'start': content_start,
                    'end': content_end
                })
        
        return processed_sections
    
    def detect_content_features(self, text: str) -> Dict[str, Any]:
        """
        Detect important features in text chunk
        """
        features = {
            'contains_algorithm': False,
            'contains_math': False,
            'contains_citations': False,
            'academic_terms': [],
            'algorithm_count': 0,
            'citation_count': 0,
            'math_expression_count': 0
        }
        
        # Check for algorithms
        for pattern in self.algorithm_patterns:
            if re.search(pattern, text, re.IGNORECASE | re.DOTALL):
                features['contains_algorithm'] = True
                features['algorithm_count'] += len(re.findall(pattern, text, re.IGNORECASE | re.DOTALL))
        
        # Check for mathematical content
        for pattern in self.math_patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            if matches:
                features['contains_math'] = True
                features['math_expression_count'] += len(matches)
        
        # Check for citations
        for pattern in self.citation_patterns:
            matches = re.findall(pattern, text)
            if matches:
                features['contains_citations'] = True
                features['citation_count'] += len(matches)
        
        # Extract academic terms with weighted scoring
        text_lower = text.lower()
        found_terms = set()
        
        # Graph theory terms (high priority)
        for term in self.graph_theory_terms:
            if term.lower() in text_lower:
                found_terms.add(term.lower())
        
        # Complexity terms (medium priority)
        for term in self.complexity_terms:
            if term.lower() in text_lower:
                found_terms.add(f"complexity:{term.lower()}")
        
        # Algorithm names and concepts (high priority)
        algorithm_names = [
            'dijkstra', 'bellman-ford', 'floyd-warshall', 'kruskal', 'prim',
            'ford-fulkerson', 'edmonds-karp', 'dinic', 'tarjan', 'kosaraju',
            'dfs', 'bfs', 'a-star', 'pagerank', 'hits'
        ]
        
        for algo in algorithm_names:
            if algo.lower() in text_lower:
                found_terms.add(f"algorithm:{algo.lower()}")
        
        features['academic_terms'] = list(found_terms)[:20]  # Limit to top 20 terms
        
        return features
    
    def create_smart_chunks(self, text: str, section_type: str, section_title: str) -> List[Dict[str, Any]]:
        """
        Create chunks with academic content awareness
        """
        chunks = []
        
        # For algorithms, try to keep them intact
        if section_type == 'methodology' or 'algorithm' in text.lower():
            # Look for algorithm blocks
            algorithm_blocks = []
            for pattern in self.algorithm_patterns:
                for match in re.finditer(pattern, text, re.IGNORECASE | re.DOTALL):
                    # Try to capture the full algorithm
                    start = match.start()
                    # Look for end of algorithm (next paragraph or section)
                    end_search = text[match.end():]
                    end_patterns = [r'\n\s*\n', r'\n\s*[A-Z][^.]*:', r'\n\s*\d+\.']
                    end = len(text)
                    for end_pattern in end_patterns:
                        end_match = re.search(end_pattern, end_search)
                        if end_match:
                            end = match.end() + end_match.start()
                            break
                    
                    algorithm_blocks.append((start, end))
            
            # Sort and merge overlapping blocks
            algorithm_blocks.sort()
            merged_blocks = []
            for start, end in algorithm_blocks:
                if merged_blocks and start <= merged_blocks[-1][1] + 50:
                    merged_blocks[-1] = (merged_blocks[-1][0], max(end, merged_blocks[-1][1]))
                else:
                    merged_blocks.append((start, end))
            
            # Create chunks considering algorithm blocks
            if merged_blocks:
                return self._chunk_with_algorithm_preservation(text, merged_blocks, section_type, section_title)
        
        # Standard chunking for other content
        return self._standard_chunking(text, section_type, section_title)
    
    def _chunk_with_algorithm_preservation(self, text: str, algorithm_blocks: List[Tuple[int, int]], 
                                         section_type: str, section_title: str) -> List[Dict[str, Any]]:
        """
        Chunk text while preserving algorithm blocks intact
        """
        chunks = []
        current_pos = 0
        
        for algo_start, algo_end in algorithm_blocks:
            # Chunk text before algorithm
            if current_pos < algo_start:
                pre_algo_text = text[current_pos:algo_start].strip()
                if pre_algo_text:
                    pre_chunks = self._standard_chunking(pre_algo_text, section_type, section_title)
                    chunks.extend(pre_chunks)
            
            # Add algorithm as a single chunk (even if large)
            algo_text = text[algo_start:algo_end].strip()
            if algo_text:
                features = self.detect_content_features(algo_text)
                chunks.append({
                    'text': algo_text,
                    'section_type': section_type,
                    'section_title': section_title,
                    'start_char': algo_start,
                    'end_char': algo_end,
                    'is_algorithm': True,
                    **features
                })
            
            current_pos = algo_end
        
        # Chunk remaining text
        if current_pos < len(text):
            remaining_text = text[current_pos:].strip()
            if remaining_text:
                remaining_chunks = self._standard_chunking(remaining_text, section_type, section_title)
                chunks.extend(remaining_chunks)
        
        return chunks
    
    def _standard_chunking(self, text: str, section_type: str, section_title: str) -> List[Dict[str, Any]]:
        """
        Standard text chunking with sentence boundary awareness
        """
        chunks = []
        
        if len(text) <= self.target_chunk_size:
            features = self.detect_content_features(text)
            return [{
                'text': text,
                'section_type': section_type,
                'section_title': section_title,
                'start_char': 0,
                'end_char': len(text),
                'is_algorithm': False,
                **features
            }]
        
        # Split into sentences for better chunking
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        current_chunk = ""
        chunks_data = []
        start_char = 0
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= self.target_chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk.strip():
                    features = self.detect_content_features(current_chunk)
                    chunks_data.append({
                        'text': current_chunk.strip(),
                        'section_type': section_type,
                        'section_title': section_title,
                        'start_char': start_char,
                        'end_char': start_char + len(current_chunk),
                        'is_algorithm': False,
                        **features
                    })
                    start_char += len(current_chunk)
                
                current_chunk = sentence + " "
        
        # Add final chunk
        if current_chunk.strip():
            features = self.detect_content_features(current_chunk)
            chunks_data.append({
                'text': current_chunk.strip(),
                'section_type': section_type,
                'section_title': section_title,
                'start_char': start_char,
                'end_char': start_char + len(current_chunk),
                'is_algorithm': False,
                **features
            })
        
        return chunks_data
    
    def chunk_academic_paper(self, processed_paper_path: Path) -> ChunkedPaper:
        """
        Chunk an academic paper from processed JSON file
        """
        logger.info(f"Chunking academic paper: {processed_paper_path.name}")
        
        # Load processed paper
        with open(processed_paper_path, 'r', encoding='utf-8') as f:
            paper_data = json.load(f)
        
        full_text = paper_data['full_text']
        filename = paper_data['filename']
        title = paper_data['metadata']['title'] or filename
        
        # Clean and normalize text
        clean_text = self.clean_and_normalize_text(full_text)
        
        # Extract abstract separately
        abstract_text, remaining_text = self.extract_abstract(clean_text)
        
        all_chunks = []
        chunk_id = 0
        
        # Add abstract as separate chunk if found
        if abstract_text:
            features = self.detect_content_features(abstract_text)
            abstract_chunk = AcademicChunk(
                text=abstract_text,
                chunk_id=f"{filename}_chunk_{chunk_id:04d}",
                chunk_type='abstract',
                section_title='Abstract',
                page_numbers=[1],  # Usually on first page
                start_char=0,
                end_char=len(abstract_text),
                word_count=len(abstract_text.split()),
                contains_algorithm=features['contains_algorithm'],
                contains_math=features['contains_math'],
                contains_citations=features['contains_citations'],
                academic_terms=features['academic_terms']
            )
            all_chunks.append(abstract_chunk)
            chunk_id += 1
        
        # Identify sections in remaining text
        sections = self.identify_sections(remaining_text)
        
        if not sections:
            # Fallback: treat entire text as one section
            sections = [{
                'type': 'general',
                'title': 'Paper Content',
                'content': remaining_text,
                'start': 0,
                'end': len(remaining_text)
            }]
        
        # Process each section
        for section in sections:
            section_chunks = self.create_smart_chunks(
                section['content'], 
                section['type'], 
                section['title']
            )
            
            for chunk_data in section_chunks:
                chunk = AcademicChunk(
                    text=chunk_data['text'],
                    chunk_id=f"{filename}_chunk_{chunk_id:04d}",
                    chunk_type=chunk_data['section_type'],
                    section_title=chunk_data['section_title'],
                    page_numbers=[1],  # Could be improved with page tracking
                    start_char=chunk_data['start_char'],
                    end_char=chunk_data['end_char'],
                    word_count=len(chunk_data['text'].split()),
                    contains_algorithm=chunk_data['contains_algorithm'],
                    contains_math=chunk_data['contains_math'],
                    contains_citations=chunk_data['contains_citations'],
                    academic_terms=chunk_data['academic_terms']
                )
                all_chunks.append(chunk)
                chunk_id += 1
        
        # Calculate chunk distribution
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
        
        logger.success(f"Successfully chunked {filename}: {len(all_chunks)} chunks")
        return chunked_paper
    
    def save_chunked_paper(self, chunked_paper: ChunkedPaper, output_dir: Path) -> Path:
        """Save chunked paper to JSON file"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create filename
        safe_filename = re.sub(r'[^\w\-_\.]', '_', chunked_paper.filename)
        output_file = output_dir / f"chunked_{safe_filename}.json"
        
        # Convert to dictionary for JSON serialization
        chunked_data = {
            'filename': chunked_paper.filename,
            'title': chunked_paper.title,
            'total_chunks': chunked_paper.total_chunks,
            'chunk_distribution': chunked_paper.chunk_distribution,
            'chunks': [asdict(chunk) for chunk in chunked_paper.chunks]
        }
        
        # Save to JSON
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunked_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved chunked paper to {output_file}")
        return output_file

def main():
    """Test the academic chunker"""
    from config.settings import PROCESSED_DIR
    
    chunker = AcademicChunker(
        target_chunk_size=512,
        max_chunk_size=800,
        min_chunk_size=100,
        overlap_size=50
    )
    
    # Process all JSON files in processed directory
    json_files = list(PROCESSED_DIR.glob("*.json"))
    
    if not json_files:
        print(f"No processed JSON files found in {PROCESSED_DIR}")
        print("Please run the PDF parser first!")
        return
    
    for json_file in json_files:
        try:
            chunked_paper = chunker.chunk_academic_paper(json_file)
            output_file = chunker.save_chunked_paper(chunked_paper, PROCESSED_DIR)
            
            # Print summary
            print(f"\n📄 Chunked: {chunked_paper.filename}")
            print(f"   Title: {chunked_paper.title}")
            print(f"   Total chunks: {chunked_paper.total_chunks}")
            print(f"   Distribution: {chunked_paper.chunk_distribution}")
            
            # Show sample chunks
            print(f"   Sample chunks:")
            for i, chunk in enumerate(chunked_paper.chunks[:3]):
                print(f"     {i+1}. [{chunk.chunk_type}] {chunk.text[:60]}...")
                if chunk.contains_algorithm:
                    print(f"        🔧 Contains algorithm")
                if chunk.contains_math:
                    print(f"        🔢 Contains math")
                
        except Exception as e:
            print(f"❌ Failed to chunk {json_file.name}: {e}")

if __name__ == "__main__":
    main()
