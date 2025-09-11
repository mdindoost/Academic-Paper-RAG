"""
Utility functions for the Academic Paper RAG System
"""

import os
import json
import time
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from loguru import logger

def setup_logging(log_level: str = "INFO", log_file: Optional[Path] = None):
    """Setup logging configuration"""
    logger.remove()  # Remove default handler
    
    # Console logging
    logger.add(
        lambda msg: print(msg, end=""),
        level=log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True
    )
    
    # File logging (if specified)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_file,
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="1 month"
        )

def get_file_hash(file_path: Path) -> str:
    """Generate MD5 hash of a file for change detection"""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def load_json(file_path: Path) -> Dict[str, Any]:
    """Load JSON file safely"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load JSON from {file_path}: {e}")
        return {}

def save_json(data: Dict[str, Any], file_path: Path) -> bool:
    """Save data to JSON file safely"""
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        logger.error(f"Failed to save JSON to {file_path}: {e}")
        return False

def clean_filename(filename: str) -> str:
    """Clean filename for safe file system operations"""
    import re
    # Remove or replace problematic characters
    cleaned = re.sub(r'[^\w\-_\.]', '_', filename)
    # Remove multiple underscores
    cleaned = re.sub(r'_+', '_', cleaned)
    # Remove leading/trailing underscores
    cleaned = cleaned.strip('_')
    return cleaned

def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format"""
    if size_bytes == 0:
        return "0B"
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    return f"{size_bytes:.1f}{size_names[i]}"

def get_directory_info(directory: Path) -> Dict[str, Any]:
    """Get information about a directory (file count, total size, etc.)"""
    if not directory.exists() or not directory.is_dir():
        return {"error": "Directory does not exist"}
    
    total_size = 0
    file_count = 0
    file_types = {}
    
    for file_path in directory.rglob("*"):
        if file_path.is_file():
            file_count += 1
            size = file_path.stat().st_size
            total_size += size
            
            # Track file types
            ext = file_path.suffix.lower()
            if ext in file_types:
                file_types[ext]["count"] += 1
                file_types[ext]["size"] += size
            else:
                file_types[ext] = {"count": 1, "size": size}
    
    return {
        "total_files": file_count,
        "total_size": total_size,
        "total_size_formatted": format_file_size(total_size),
        "file_types": file_types
    }

def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> List[Dict[str, Any]]:
    """
    Split text into overlapping chunks for processing
    
    Args:
        text: Input text to chunk
        chunk_size: Target size of each chunk (in characters)
        overlap: Number of characters to overlap between chunks
        
    Returns:
        List of dictionaries with chunk information
    """
    if len(text) <= chunk_size:
        return [{
            "text": text,
            "start_idx": 0,
            "end_idx": len(text),
            "chunk_id": 0
        }]
    
    chunks = []
    start = 0
    chunk_id = 0
    
    while start < len(text):
        # Calculate end position
        end = min(start + chunk_size, len(text))
        
        # Try to break at sentence boundaries near the end
        if end < len(text):
            # Look for sentence endings near the target end
            sentence_endings = ['. ', '! ', '? ', '\n\n']
            best_break = end
            
            # Search backwards from end for a good break point
            for i in range(end, max(start + chunk_size // 2, end - 100), -1):
                for ending in sentence_endings:
                    if text[i:i+len(ending)] == ending:
                        best_break = i + len(ending)
                        break
                if best_break != end:
                    break
            
            end = best_break
        
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "start_idx": start,
                "end_idx": end,
                "chunk_id": chunk_id,
                "char_count": len(chunk_text),
                "word_count": len(chunk_text.split())
            })
            chunk_id += 1
        
        # Move start position (with overlap)
        start = max(start + 1, end - overlap)
        
        # Prevent infinite loop
        if start >= len(text):
            break
    
    return chunks

def extract_academic_terms(text: str) -> Dict[str, List[str]]:
    """Extract academic terms and concepts from text"""
    import re
    
    terms = {
        "algorithms": [],
        "graph_concepts": [],
        "complexity_terms": [],
        "mathematical_terms": []
    }
    
    # Algorithm patterns
    algorithm_patterns = [
        r'\b(\w+(?:\s+\w+){0,2})\s+algorithm\b',
        r'\bAlgorithm\s+\d+[:\s]+([^.]+)',
        r'\b(DFS|BFS|Dijkstra|Floyd|Bellman|Ford|Kruskal|Prim)\b'
    ]
    
    # Graph theory patterns
    graph_patterns = [
        r'\b(graph|tree|network|vertex|edge|node|path|cycle|component)\b',
        r'\b(spanning\s+tree|shortest\s+path|minimum\s+cut|maximum\s+flow)\b',
        r'\b(bipartite|planar|connected|directed|undirected)\b'
    ]
    
    # Complexity patterns
    complexity_patterns = [
        r'\bO\([^)]+\)',
        r'\b(polynomial|exponential|logarithmic|linear|quadratic|cubic)\b',
        r'\b(NP-hard|NP-complete|P|NP)\b'
    ]
    
    # Extract terms using patterns
    for pattern in algorithm_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        terms["algorithms"].extend(matches)
    
    for pattern in graph_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        terms["graph_concepts"].extend(matches)
    
    for pattern in complexity_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        terms["complexity_terms"].extend(matches)
    
    # Clean and deduplicate
    for category in terms:
        terms[category] = list(set([term.strip().lower() for term in terms[category] if term.strip()]))
    
    return terms

def estimate_processing_time(file_count: int, avg_pages: int = 20) -> str:
    """Estimate processing time for multiple PDFs"""
    # Rough estimates based on typical performance
    seconds_per_page = 2  # Conservative estimate
    total_seconds = file_count * avg_pages * seconds_per_page
    
    if total_seconds < 60:
        return f"{total_seconds:.0f} seconds"
    elif total_seconds < 3600:
        return f"{total_seconds/60:.1f} minutes"
    else:
        return f"{total_seconds/3600:.1f} hours"

def create_progress_tracker():
    """Create a simple progress tracker for long operations"""
    class ProgressTracker:
        def __init__(self):
            self.start_time = time.time()
            self.current = 0
            self.total = 0
        
        def start(self, total: int):
            self.total = total
            self.current = 0
            self.start_time = time.time()
            logger.info(f"Starting processing of {total} items...")
        
        def update(self, increment: int = 1):
            self.current += increment
            elapsed = time.time() - self.start_time
            
            if self.total > 0:
                progress = (self.current / self.total) * 100
                if self.current > 0:
                    eta = (elapsed / self.current) * (self.total - self.current)
                    logger.info(f"Progress: {self.current}/{self.total} ({progress:.1f}%) - ETA: {eta:.0f}s")
                else:
                    logger.info(f"Progress: {self.current}/{self.total} ({progress:.1f}%)")
        
        def complete(self):
            elapsed = time.time() - self.start_time
            logger.success(f"Completed processing {self.total} items in {elapsed:.1f}s")
    
    return ProgressTracker()

def validate_paper_quality(text: str) -> Dict[str, Any]:
    """Validate if extracted text looks like a quality academic paper"""
    quality_score = 0
    issues = []
    
    # Check text length
    if len(text) < 1000:
        issues.append("Text too short for academic paper")
    else:
        quality_score += 10
    
    # Check for academic sections
    academic_sections = ['abstract', 'introduction', 'method', 'result', 'conclusion', 'reference']
    found_sections = sum(1 for section in academic_sections if section in text.lower())
    quality_score += found_sections * 5
    
    # Check for citations
    import re
    citations = len(re.findall(r'\[[0-9,\s-]+\]|\([^)]*19|20\d{2}[^)]*\)', text))
    if citations > 5:
        quality_score += 15
    elif citations > 0:
        quality_score += 5
    else:
        issues.append("No citations found")
    
    # Check for mathematical content
    math_patterns = [r'\$[^$]+\$', r'\\[a-zA-Z]+', r'O\([^)]+\)', r'Theorem\s+\d+', r'Lemma\s+\d+']
    math_content = sum(len(re.findall(pattern, text)) for pattern in math_patterns)
    if math_content > 0:
        quality_score += 10
    
    # Check word diversity
    words = text.lower().split()
    unique_words = len(set(words))
    if len(words) > 0:
        diversity = unique_words / len(words)
        if diversity > 0.3:
            quality_score += 10
        elif diversity < 0.1:
            issues.append("Low word diversity - possible OCR issues")
    
    return {
        "quality_score": min(quality_score, 100),
        "issues": issues,
        "is_quality_paper": quality_score >= 50 and len(issues) <= 2
    }
