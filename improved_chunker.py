"""
Improved Flexible Academic Chunker
- Larger, more reasonable chunk sizes
- Adaptive section detection (no hardcoding)
- Better abstract handling
- Keeps related content together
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

class FlexibleAcademicChunker:
    """
    Flexible chunker that adapts to different paper formats
    No hardcoded assumptions about paper structure
    """
    
    def __init__(self, 
                 target_chunk_size: int = 800,  # Increased from 512
                 max_chunk_size: int = 1200,   # Increased from 800
                 min_chunk_size: int = 300,    # Increased from 100
                 overlap_size: int = 100):     # Increased overlap
        """
        Initialize with larger, more reasonable chunk sizes
        """
        self.target_chunk_size = target_chunk_size
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_size = overlap_size
        
        # Flexible section patterns - no assumptions about numbering
        self.section_indicators = [
            # Common section headers (flexible patterns)
            r'\b(?:abstract|summary)\b.*?(?:\n|$)',
            r'\b(?:introduction|intro)\b.*?(?:\n|$)',
            r'\b(?:related\s+work|literature\s+review|background|preliminaries)\b.*?(?:\n|$)',
            r'\b(?:methodology|methods?|approach|algorithm|implementation)\b.*?(?:\n|$)',
            r'\b(?:results?|experiments?|evaluation|performance|analysis)\b.*?(?:\n|$)',
            r'\b(?:discussion|findings)\b.*?(?:\n|$)',
            r'\b(?:conclusion|summary|future\s+work|conclusions)\b.*?(?:\n|$)',
            r'\b(?:references|bibliography|citations)\b.*?(?:\n|$)',
            
            # Numbered sections (flexible)
            r'^\s*(?:[IVX]+\.?|\d+\.?)\s+[A-Z][^.!?]*(?:\n|$)',
            
            # Lettered sections
            r'^\s*[A-Z]\.?\s+[A-Z][^.!?]*(?:\n|$)'
        ]
        
        # Algorithm detection (more flexible)
        self.algorithm_patterns = [
            r'Algorithm\s+\d+[:\.].*?(?=\n\s*\n|\n\s*[A-Z]|\Z)',
            r'Procedure\s+\d+[:\.].*?(?=\n\s*\n|\n\s*[A-Z]|\Z)',
            r'Input:\s*.*?Output:\s*.*?(?=\n\s*\n|\Z)',
            r'begin\s*\n.*?\nend',
            r'for\s+each\s+.*?(?=\n\s*\n|\Z)',
            r'while\s+.*?\s+do\s*\n.*?(?=\n\s*\n|\Z)'
        ]
        
        # Math patterns
        self.math_patterns = [
            r'\$[^$]+\$',
            r'\\[a-zA-Z]+\{[^}]*\}',
            r'O\([^)]+\)',
            r'Θ\([^)]+\)',
            r'equation\s*\(\d+\)',
            r'formula\s*\(\d+\)'
        ]
        
        # Citation patterns
        self.citation_patterns = [
            r'\[[0-9,\s\-]+\]',
            r'\([^)]*(?:19|20)\d{2}[^)]*\)',
            r'et\s+al\.',
            r'\w+\s+et\s+al\.\s*\([^)]*\d{4}[^)]*\)'
        ]
        
        # Academic terms (comprehensive but flexible)
        self.academic_terms = [
            # Core graph theory
            'graph', 'vertex', 'edge', 'node', 'tree', 'network', 'path', 'cycle',
            'subgraph', 'isomorphism', 'algorithm', 'complexity', 'matching',
            # Algorithms  
            'dijkstra', 'bellman-ford', 'floyd-warshall', 'kruskal', 'prim',
            'dfs', 'bfs', 'search', 'traversal',
            # Complexity
            'polynomial', 'exponential', 'np-hard', 'np-complete', 'time complexity',
            # Analysis
            'performance', 'evaluation', 'benchmark', 'dataset', 'experiment'
        ]
    
    def clean_text(self, text: str) -> str:
        """Clean text while preserving structure"""
        # Remove page markers
        text = re.sub(r'\n\s*--- Page \d+ ---\s*\n', '\n\n', text)
        
        # Fix hyphenation
        text = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', text)
        
        # Fix sentence breaks
        text = re.sub(r'([.!?])\s*\n\s*([A-Z])', r'\1 \2', text)
        
        # Normalize whitespace but preserve paragraphs
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        return text.strip()
    
    def detect_abstract(self, text: str) -> Tuple[Optional[str], str]:
        """
        Flexibly detect abstract - handle cases where abstract is missing or malformed
        """
        # Look for abstract section with actual content
        patterns = [
            r'Abstract[:\—\-\s]*\n(.*?)(?=\n\s*(?:I\.?\s*|1\.?\s*)?(?:INTRODUCTION|Introduction)\b)',
            r'ABSTRACT[:\—\-\s]*\n(.*?)(?=\n\s*(?:I\.?\s*|1\.?\s*)?(?:INTRODUCTION|Introduction)\b)',
            r'Summary[:\—\-\s]*\n(.*?)(?=\n\s*(?:I\.?\s*|1\.?\s*)?(?:INTRODUCTION|Introduction)\b)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                abstract_content = match.group(1).strip()
                
                # Clean abstract
                abstract_content = re.sub(r'\n+', ' ', abstract_content)
                abstract_content = re.sub(r'\s+', ' ', abstract_content)
                
                # Validate: must have substantial content
                if len(abstract_content) >= 100 and len(abstract_content.split()) >= 20:
                    # Remove abstract from main text
                    remaining_text = text[:match.start()] + text[match.end():]
                    return abstract_content, remaining_text
        
        # No valid abstract found
        return None, text
    
    def detect_sections_flexibly(self, text: str) -> List[Dict[str, Any]]:
        """
        Flexibly detect sections without hardcoded assumptions
        """
        sections = []
        
        # Find potential section headers
        lines = text.split('\n')
        potential_headers = []
        
        for i, line in enumerate(lines):
            line_clean = line.strip()
            if not line_clean:
                continue
                
            # Check if line looks like a section header
            is_header = False
            header_type = 'unknown'
            
            # Numbered sections (I., II., 1., 2., etc.)
            if re.match(r'^\s*(?:[IVX]+\.?|\d+\.?)\s+[A-Z]', line_clean):
                is_header = True
                # Try to classify the section type
                line_lower = line_clean.lower()
                if 'introduction' in line_lower:
                    header_type = 'introduction'
                elif any(word in line_lower for word in ['method', 'approach', 'algorithm']):
                    header_type = 'methodology'
                elif any(word in line_lower for word in ['result', 'experiment', 'evaluation']):
                    header_type = 'results'
                elif 'conclusion' in line_lower:
                    header_type = 'conclusion'
                elif any(word in line_lower for word in ['related', 'background', 'preliminary']):
                    header_type = 'related_work'
                elif 'reference' in line_lower:
                    header_type = 'references'
                else:
                    header_type = 'section'
            
            # All caps headers
            elif line_clean.isupper() and len(line_clean.split()) <= 5:
                is_header = True
                if 'ABSTRACT' in line_clean:
                    header_type = 'abstract'
                elif 'INTRODUCTION' in line_clean:
                    header_type = 'introduction'
                elif 'CONCLUSION' in line_clean:
                    header_type = 'conclusion'
                else:
                    header_type = 'section'
            
            # Title case potential headers (be more selective)
            elif (re.match(r'^[A-Z][a-z].*[A-Za-z]$', line_clean) and 
                  len(line_clean.split()) <= 6 and 
                  not re.search(r'[.!?]$', line_clean)):
                # Additional validation - check if next lines have content
                if i + 1 < len(lines) and lines[i + 1].strip():
                    is_header = True
                    header_type = 'section'
            
            if is_header:
                potential_headers.append({
                    'line_num': i,
                    'title': line_clean,
                    'type': header_type,
                    'start_char': sum(len(lines[j]) + 1 for j in range(i))
                })
        
        # Convert to sections with content
        for i, header in enumerate(potential_headers):
            start_line = header['line_num'] + 1
            
            # Find end (next header or end of text)
            if i + 1 < len(potential_headers):
                end_line = potential_headers[i + 1]['line_num']
            else:
                end_line = len(lines)
            
            # Extract content
            content_lines = lines[start_line:end_line]
            content = '\n'.join(content_lines).strip()
            
            if content:  # Only add sections with content
                sections.append({
                    'type': header['type'],
                    'title': header['title'],
                    'content': content,
                    'start_char': header['start_char'],
                    'end_char': header['start_char'] + len(content)
                })
        
        return sections
    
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
    
    def create_intelligent_chunks(self, text: str, section_type: str, section_title: str) -> List[Dict[str, Any]]:
        """
        Create chunks intelligently - prioritize keeping related content together
        """
        # For short sections, keep as single chunk
        if len(text) <= self.max_chunk_size:
            features = self.detect_content_features(text)
            return [{
                'text': text,
                'section_type': section_type,
                'section_title': section_title,
                'start_char': 0,
                'end_char': len(text),
                'features': features
            }]
        
        # For longer sections, split intelligently
        chunks = []
        
        # First, try to identify and preserve algorithm blocks
        algorithm_blocks = []
        for pattern in self.algorithm_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE | re.DOTALL):
                algorithm_blocks.append((match.start(), match.end()))
        
        # Merge overlapping algorithm blocks
        algorithm_blocks.sort()
        merged_algo_blocks = []
        for start, end in algorithm_blocks:
            if merged_algo_blocks and start <= merged_algo_blocks[-1][1] + 50:
                merged_algo_blocks[-1] = (merged_algo_blocks[-1][0], max(end, merged_algo_blocks[-1][1]))
            else:
                merged_algo_blocks.append((start, end))
        
        # Split text considering algorithm blocks
        current_pos = 0
        
        for algo_start, algo_end in merged_algo_blocks:
            # Chunk text before algorithm
            if current_pos < algo_start:
                pre_algo_text = text[current_pos:algo_start].strip()
                if pre_algo_text:
                    pre_chunks = self._split_text_intelligently(pre_algo_text, section_type, section_title)
                    chunks.extend(pre_chunks)
            
            # Add algorithm as single chunk
            algo_text = text[algo_start:algo_end].strip()
            if algo_text:
                features = self.detect_content_features(algo_text)
                chunks.append({
                    'text': algo_text,
                    'section_type': section_type,
                    'section_title': section_title,
                    'start_char': algo_start,
                    'end_char': algo_end,
                    'features': features,
                    'is_algorithm': True
                })
            
            current_pos = algo_end
        
        # Chunk remaining text
        if current_pos < len(text):
            remaining_text = text[current_pos:].strip()
            if remaining_text:
                remaining_chunks = self._split_text_intelligently(remaining_text, section_type, section_title)
                chunks.extend(remaining_chunks)
        
        # If no algorithm blocks, just split normally
        if not merged_algo_blocks:
            chunks = self._split_text_intelligently(text, section_type, section_title)
        
        return chunks
    
    def _split_text_intelligently(self, text: str, section_type: str, section_title: str) -> List[Dict[str, Any]]:
        """Split text into chunks at natural boundaries"""
        if len(text) <= self.target_chunk_size:
            features = self.detect_content_features(text)
            return [{
                'text': text,
                'section_type': section_type,
                'section_title': section_title,
                'start_char': 0,
                'end_char': len(text),
                'features': features
            }]
        
        # Split by paragraphs first
        paragraphs = re.split(r'\n\s*\n', text)
        chunks = []
        current_chunk = ""
        current_start = 0
        
        for paragraph in paragraphs:
            # If adding this paragraph would exceed max size, finalize current chunk
            if current_chunk and len(current_chunk) + len(paragraph) + 2 > self.max_chunk_size:
                if len(current_chunk.strip()) >= self.min_chunk_size:
                    features = self.detect_content_features(current_chunk)
                    chunks.append({
                        'text': current_chunk.strip(),
                        'section_type': section_type,
                        'section_title': section_title,
                        'start_char': current_start,
                        'end_char': current_start + len(current_chunk),
                        'features': features
                    })
                    current_start += len(current_chunk)
                    current_chunk = ""
            
            current_chunk += paragraph + "\n\n"
        
        # Add final chunk
        if current_chunk.strip():
            features = self.detect_content_features(current_chunk)
            chunks.append({
                'text': current_chunk.strip(),
                'section_type': section_type,
                'section_title': section_title,
                'start_char': current_start,
                'end_char': current_start + len(current_chunk),
                'features': features
            })
        
        return chunks
    
    def chunk_academic_paper(self, processed_paper_path: Path) -> ChunkedPaper:
        """Main chunking function"""
        logger.info(f"Chunking paper with flexible approach: {processed_paper_path.name}")
        
        # Load processed paper
        with open(processed_paper_path, 'r', encoding='utf-8') as f:
            paper_data = json.load(f)
        
        full_text = paper_data['full_text']
        filename = paper_data['filename']
        
        # Extract title more intelligently
        title = paper_data['metadata'].get('title')
        if not title or title.startswith('--- Page'):
            # Try to extract title from first few lines
            first_lines = full_text.split('\n')[:10]
            for line in first_lines:
                clean_line = line.strip()
                if (len(clean_line) > 10 and 
                    not clean_line.startswith('---') and
                    not re.match(r'^\w+@\w+', clean_line) and  # Skip emails
                    len(clean_line.split()) > 2):
                    title = clean_line
                    break
            if not title:
                title = filename.replace('.pdf', '')
        
        # Clean text
        clean_text = self.clean_text(full_text)
        
        # Extract abstract
        abstract_text, remaining_text = self.detect_abstract(clean_text)
        
        all_chunks = []
        chunk_id = 0
        
        # Add abstract chunk if found
        if abstract_text:
            features = self.detect_content_features(abstract_text)
            abstract_chunk = AcademicChunk(
                text=abstract_text,
                chunk_id=f"{filename}_chunk_{chunk_id:04d}",
                chunk_type='abstract',
                section_title='Abstract',
                page_numbers=[1],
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
        
        # Detect sections flexibly
        sections = self.detect_sections_flexibly(remaining_text)
        
        if not sections:
            # No clear sections found - chunk the entire text
            logger.warning(f"No clear sections found in {filename}, chunking entire text")
            chunks_data = self.create_intelligent_chunks(remaining_text, 'content', 'Paper Content')
        else:
            chunks_data = []
            for section in sections:
                section_chunks = self.create_intelligent_chunks(
                    section['content'],
                    section['type'],
                    section['title']
                )
                chunks_data.extend(section_chunks)
        
        # Convert to AcademicChunk objects
        for chunk_data in chunks_data:
            chunk = AcademicChunk(
                text=chunk_data['text'],
                chunk_id=f"{filename}_chunk_{chunk_id:04d}",
                chunk_type=chunk_data['section_type'],
                section_title=chunk_data['section_title'],
                page_numbers=[1],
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
        
        logger.success(f"Flexibly chunked {filename}: {len(all_chunks)} chunks (avg {sum(len(c.text) for c in all_chunks) // len(all_chunks)} chars)")
        return chunked_paper

    def save_chunked_paper(self, chunked_paper: ChunkedPaper, output_dir: Path) -> Path:
        """Save chunked paper"""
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
        
        logger.info(f"Saved improved chunks to {output_file}")
        return output_file
