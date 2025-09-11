"""
Academic PDF Parser - Specialized for research papers
Handles text extraction, metadata extraction, and section identification
"""

import fitz  # PyMuPDF
import re
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from loguru import logger

@dataclass
class PaperMetadata:
    """Metadata extracted from academic papers"""
    title: Optional[str] = None
    authors: List[str] = None
    abstract: Optional[str] = None
    keywords: List[str] = None
    year: Optional[int] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    pages: int = 0
    
    def __post_init__(self):
        if self.authors is None:
            self.authors = []
        if self.keywords is None:
            self.keywords = []

@dataclass
class PaperSection:
    """Represents a section of an academic paper"""
    title: str
    content: str
    page_start: int
    page_end: int
    section_type: str  # e.g., 'abstract', 'introduction', 'methods', etc.

@dataclass
class ProcessedPaper:
    """Complete processed paper with metadata and content"""
    filename: str
    metadata: PaperMetadata
    sections: List[PaperSection]
    full_text: str
    total_pages: int

class AcademicPDFParser:
    """
    Specialized PDF parser for academic papers with enhanced text extraction
    and academic-specific preprocessing
    """
    
    def __init__(self):
        # Academic section patterns
        self.section_patterns = {
            'abstract': r'\b(?:abstract|summary)\b',
            'introduction': r'\b(?:introduction|intro)\b',
            'related_work': r'\b(?:related\s+work|literature\s+review|background)\b',
            'methodology': r'\b(?:methodology|methods?|approach)\b',
            'algorithm': r'\b(?:algorithm|procedure|implementation)\b',
            'results': r'\b(?:results?|experiments?|evaluation)\b',
            'discussion': r'\b(?:discussion|analysis)\b',
            'conclusion': r'\b(?:conclusion|summary|future\s+work)\b',
            'references': r'\b(?:references|bibliography)\b'
        }
        
        # Common academic patterns
        self.citation_pattern = r'\[[\d,\s-]+\]|\([^)]*\d{4}[^)]*\)'
        self.equation_pattern = r'\$[^$]+\$|\\begin\{equation\}.*?\\end\{equation\}'
        self.algorithm_pattern = r'Algorithm\s+\d+|Procedure\s+\d+'
        
        # Metadata extraction patterns
        self.title_patterns = [
            r'^(.{10,100})\n',  # First line, reasonable length
            r'Title:\s*(.+)',
            r'^([A-Z][^.!?]*(?:[.!?](?!\s*$))?)\s*$'
        ]
        
        self.author_patterns = [
            r'Author[s]?:\s*(.+)',
            r'By\s+(.+)',
            r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:,\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)*)\s*$'
        ]
        
        self.year_pattern = r'\b(19|20)\d{2}\b'
        self.doi_pattern = r'(?:doi:|DOI:)\s*(10\.\d+/[^\s]+)'
        
    def extract_text_from_pdf(self, pdf_path: Path) -> Tuple[str, List[Dict]]:
        """
        Extract text and page information from PDF
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Tuple of (full_text, page_info_list)
        """
        try:
            doc = fitz.open(pdf_path)
            full_text = ""
            page_info = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                
                # Extract text with layout preservation
                text = page.get_text("text")
                
                # Clean up text
                text = self._clean_text(text)
                
                page_info.append({
                    'page_num': page_num + 1,
                    'text': text,
                    'char_count': len(text),
                    'word_count': len(text.split())
                })
                
                full_text += f"\n\n--- Page {page_num + 1} ---\n\n{text}"
            
            doc.close()
            logger.info(f"Extracted text from {len(page_info)} pages in {pdf_path.name}")
            return full_text, page_info
            
        except Exception as e:
            logger.error(f"Failed to extract text from {pdf_path}: {e}")
            raise
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        
        # Fix common PDF extraction issues
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)  # Remove hyphenation
        text = re.sub(r'([.!?])\n([A-Z])', r'\1 \2', text)  # Fix sentence breaks
        
        # Preserve equations and algorithms
        text = re.sub(r'(\$[^$]+\$)', r' \1 ', text)  # Space around equations
        
        return text.strip()
    
    def extract_metadata(self, text: str, filename: str) -> PaperMetadata:
        """Extract metadata from paper text"""
        metadata = PaperMetadata()
        
        # Extract title (from first few lines)
        first_lines = '\n'.join(text.split('\n')[:10])
        metadata.title = self._extract_title(first_lines, filename)
        
        # Extract authors
        metadata.authors = self._extract_authors(first_lines)
        
        # Extract abstract
        metadata.abstract = self._extract_abstract(text)
        
        # Extract year
        year_match = re.search(self.year_pattern, text)
        if year_match:
            metadata.year = int(year_match.group(1))
        
        # Extract DOI
        doi_match = re.search(self.doi_pattern, text)
        if doi_match:
            metadata.doi = doi_match.group(1)
        
        # Extract keywords from abstract and content
        metadata.keywords = self._extract_keywords(text)
        
        return metadata
    
    def _extract_title(self, first_lines: str, filename: str) -> Optional[str]:
        """Extract paper title"""
        lines = [line.strip() for line in first_lines.split('\n') if line.strip()]
        
        # Try pattern matching
        for pattern in self.title_patterns:
            match = re.search(pattern, first_lines, re.IGNORECASE | re.MULTILINE)
            if match:
                title = match.group(1).strip()
                if 10 <= len(title) <= 200:  # Reasonable title length
                    return title
        
        # Fallback: use longest line from first few lines
        if lines:
            longest_line = max(lines[:5], key=len, default="")
            if 10 <= len(longest_line) <= 200:
                return longest_line
        
        # Final fallback: use filename
        return filename.replace('.pdf', '').replace('_', ' ').title()
    
    def _extract_authors(self, first_lines: str) -> List[str]:
        """Extract author names"""
        for pattern in self.author_patterns:
            match = re.search(pattern, first_lines, re.IGNORECASE)
            if match:
                authors_str = match.group(1)
                # Split by common separators
                authors = re.split(r'[,;&]|\band\b', authors_str)
                return [author.strip() for author in authors if author.strip()]
        
        return []
    
    def _extract_abstract(self, text: str) -> Optional[str]:
        """Extract abstract section"""
        # Look for abstract section
        abstract_pattern = r'(?i)abstract[:\s]*\n?(.+?)(?=\n\s*(?:1\.?\s*introduction|keywords|1\s|introduction))'
        match = re.search(abstract_pattern, text, re.DOTALL)
        
        if match:
            abstract = match.group(1).strip()
            # Clean up abstract
            abstract = re.sub(r'\n+', ' ', abstract)
            abstract = re.sub(r'\s+', ' ', abstract)
            
            if 50 <= len(abstract) <= 2000:  # Reasonable abstract length
                return abstract
        
        return None
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text"""
        keywords = set()
        
        # Look for explicit keywords section
        keywords_pattern = r'(?i)keywords?[:\s]*(.+?)(?=\n\s*(?:1\.|introduction))'
        match = re.search(keywords_pattern, text)
        if match:
            keyword_text = match.group(1)
            extracted = re.split(r'[,;]', keyword_text)
            keywords.update(kw.strip().lower() for kw in extracted if kw.strip())
        
        # Add domain-specific keywords if found
        from config.settings import ACADEMIC_PROCESSING
        graph_keywords = ACADEMIC_PROCESSING['graph_theory_keywords']
        
        for keyword in graph_keywords:
            if keyword.lower() in text.lower():
                keywords.add(keyword.lower())
        
        return list(keywords)[:20]  # Limit to 20 keywords
    
    def identify_sections(self, text: str, page_info: List[Dict]) -> List[PaperSection]:
        """Identify and extract paper sections"""
        sections = []
        
        # Split text into potential sections
        lines = text.split('\n')
        current_section = None
        current_content = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Check if this line is a section header
            section_type = self._identify_section_type(line)
            
            if section_type:
                # Save previous section
                if current_section and current_content:
                    sections.append(PaperSection(
                        title=current_section,
                        content='\n'.join(current_content),
                        page_start=1,  # Will be refined later
                        page_end=1,
                        section_type=section_type
                    ))
                
                # Start new section
                current_section = line
                current_content = []
            else:
                if current_section:
                    current_content.append(line)
        
        # Add final section
        if current_section and current_content:
            sections.append(PaperSection(
                title=current_section,
                content='\n'.join(current_content),
                page_start=1,
                page_end=1,
                section_type='other'
            ))
        
        return sections
    
    def _identify_section_type(self, line: str) -> Optional[str]:
        """Identify if a line is a section header and return its type"""
        line_lower = line.lower()
        
        # Check for numbered sections (1. Introduction, 2. Methods, etc.)
        if re.match(r'^\d+\.?\s+', line) and len(line.split()) <= 5:
            for section_type, pattern in self.section_patterns.items():
                if re.search(pattern, line_lower):
                    return section_type
        
        # Check for unnumbered sections
        for section_type, pattern in self.section_patterns.items():
            if re.match(pattern, line_lower) and len(line.split()) <= 3:
                return section_type
        
        return None
    
    def process_pdf(self, pdf_path: Path) -> ProcessedPaper:
        """
        Process a single PDF file and extract all information
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            ProcessedPaper object with all extracted information
        """
        logger.info(f"Processing PDF: {pdf_path.name}")
        
        # Extract text
        full_text, page_info = self.extract_text_from_pdf(pdf_path)
        
        # Extract metadata
        metadata = self.extract_metadata(full_text, pdf_path.name)
        metadata.pages = len(page_info)
        
        # Identify sections
        sections = self.identify_sections(full_text, page_info)
        
        # Create processed paper object
        processed_paper = ProcessedPaper(
            filename=pdf_path.name,
            metadata=metadata,
            sections=sections,
            full_text=full_text,
            total_pages=len(page_info)
        )
        
        logger.success(f"Successfully processed {pdf_path.name}: {len(sections)} sections, {len(page_info)} pages")
        return processed_paper
    
    def save_processed_paper(self, processed_paper: ProcessedPaper, output_dir: Path) -> Path:
        """Save processed paper data to JSON file"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create filename
        safe_filename = re.sub(r'[^\w\-_\.]', '_', processed_paper.filename)
        output_file = output_dir / f"{safe_filename}.json"
        
        # Convert to dictionary for JSON serialization
        paper_dict = {
            'filename': processed_paper.filename,
            'metadata': asdict(processed_paper.metadata),
            'sections': [asdict(section) for section in processed_paper.sections],
            'full_text': processed_paper.full_text,
            'total_pages': processed_paper.total_pages,
            'processed_at': str(Path().cwd())  # Timestamp would be better
        }
        
        # Save to JSON
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(paper_dict, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved processed paper to {output_file}")
        return output_file

def main():
    """Test the PDF parser with a sample file"""
    from config.settings import RAW_PDFS_DIR, PROCESSED_DIR
    
    parser = AcademicPDFParser()
    
    # Process all PDFs in the raw_pdfs directory
    pdf_files = list(RAW_PDFS_DIR.glob("*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in {RAW_PDFS_DIR}")
        print("Please add some PDF files to test the parser!")
        return
    
    for pdf_file in pdf_files:
        try:
            processed_paper = parser.process_pdf(pdf_file)
            parser.save_processed_paper(processed_paper, PROCESSED_DIR)
            
            # Print summary
            print(f"\n📄 Processed: {processed_paper.filename}")
            print(f"   Title: {processed_paper.metadata.title}")
            print(f"   Authors: {', '.join(processed_paper.metadata.authors[:3])}")
            print(f"   Pages: {processed_paper.total_pages}")
            print(f"   Sections: {len(processed_paper.sections)}")
            print(f"   Keywords: {', '.join(processed_paper.metadata.keywords[:5])}")
            
        except Exception as e:
            print(f"❌ Failed to process {pdf_file.name}: {e}")

if __name__ == "__main__":
    main()
