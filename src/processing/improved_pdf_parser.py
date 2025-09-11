#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Improved Academic PDF Parser (layout-first, column-aware v3)

Key fixes in this version:
- Span indices are computed and sliced against a stable list: `boundary_lines`.
  We never reflow or join across newlines before span slicing.
- `full_text` is produced separately (may de-hyphenate / reflow) and is NOT
  used for span math.
- Layout-first abstract extraction:
  * finds 'Abstract' as a heading OR 'Abstract—' content on the SAME line
  * collects lines until the next layout heading or canonical anchor
- Section slicing now uses `boundary_lines` and logs start/end + short previews.
- Citation fragment filtering to prevent broken references from becoming sections.

You can control logging verbosity in your test harness.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Optional, Tuple, Dict
from collections import Counter
from difflib import SequenceMatcher

import fitz  # PyMuPDF
from loguru import logger


# =========================
# Dataclasses (public API)
# =========================

@dataclass
class PaperMetadata:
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
    title: str
    content: str
    page_start: int
    page_end: int
    section_type: str


@dataclass
class ProcessedPaper:
    filename: str
    metadata: PaperMetadata
    sections: List[PaperSection]
    full_text: str  # human-friendly text (can be reflowed)
    total_pages: int


# =========================
# Internal helpers
# =========================

_ROMAN = r"(?:[IVXLCDM]+)"
_ALPHA = r"(?:[A-Za-z])"
_NUMSEQ = r"(?:\d+(?:\.\d+)*)"
_WORDS = re.compile(r"[A-Za-z]+")

_LIGATURE_FIXES = (
    ("ﬁ", "fi"),
    ("ﬂ", "fl"),
    ("ﬀ", "ff"),
    ("ﬃ", "ffi"),
    ("ﬄ", "ffl"),
)

CANONICAL = {
    "abstract": ["abstract", "extended abstract", "summary"],
    "keywords": ["keywords", "index terms", "key words", "subject terms"],
    "introduction": ["introduction", "overview", "motivation"],
    "related_work": ["related work", "background", "literature review", "prior work", "state of the art"],
    "preliminaries": ["preliminaries", "notation", "definitions", "assumptions", "problem formulation", "problem statement"],
    "methods": ["methods", "methodology", "materials and methods", "approach", "proposed method", "algorithm", "study design"],
    "implementation": ["implementation", "experimental setup", "setup", "architecture", "training details", "system design"],
    "results": ["results", "experimental results", "findings"],
    "evaluation": ["evaluation", "performance evaluation", "experiments", "benchmarking", "case study", "user study"],
    "analysis_metrics": ["statistical analysis", "evaluation metrics", "ablation study", "analysis"],
    "discussion": ["discussion", "results and discussion", "implications"],
    "limitations": ["limitations", "threats to validity"],
    "conclusion": ["conclusion", "conclusions", "concluding remarks"],
    "future_work": ["future work", "outlook", "open problems", "perspectives"],
    "acknowledgments": ["acknowledgments", "acknowledgements", "thanks"],
    "funding": ["funding", "funding information", "financial support"],
    "conflicts": ["conflict of interest", "competing interests"],
    "availability": ["data availability", "code availability", "software availability", "reproducibility statement"],
    "author_contributions": ["author contributions", "contribution statement"],
    "appendix": ["appendix", "appendices", "supplementary material", "supplementary information"],
    "proofs": ["proofs", "proof of theorem", "lemmas and proofs"],
    "references": ["references", "bibliography", "works cited"],
}


def _tokenize(s: str) -> List[str]:
    return [w.lower() for w in _WORDS.findall(s)]


def _jaccard(a_tokens: List[str], b_tokens: List[str]) -> float:
    A, B = set(a_tokens), set(b_tokens)
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _is_titleish_or_upper(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    words = [w for w in s.split() if w]
    titleish = sum(w[:1].isupper() for w in words) >= max(1, int(0.6 * len(words)))
    upperish = sum(c.isupper() for c in letters) >= int(0.8 * len(letters))
    return titleish or upperish


def _ends_like_heading(s: str) -> bool:
    return not re.search(r"[\.?!]\s*$", s)


def _looks_numbered_prefix(s: str) -> bool:
    return bool(re.match(rf"^\s*(?:{_NUMSEQ}|{_ROMAN}|{_ALPHA})(?:[\.\)]|\s+-)\s+", s))


def _norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def _fix_ligatures(text: str) -> str:
    for bad, good in _LIGATURE_FIXES:
        text = text.replace(bad, good)
    return text


def _safe_dehyphenate_for_fulltext(text: str) -> str:
    """
    Dehyphenate *for display only*. This can change line counts.
    Never use the result for span indexing.
    """
    # Keep ALLCAPS acronyms like "VF2-PS"
    pattern = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([A-Za-z]{2,})")

    def repl(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if left.isupper() and right.isupper():
            return f"{left}-{right}"
        return left + right

    text = pattern.sub(repl, text)
    # paragraph wrap smoothing
    text = re.sub(r"([^\.\?!:])\n([a-z])", r"\1 \2", text)
    return text


def _estimate_body_font(sizes: Iterable[float]) -> Optional[float]:
    sizes = [sz for sz in sizes if sz and sz > 0]
    if not sizes:
        return None
    bucket = Counter(int(round(s)) for s in sizes)
    most = max(bucket.items(), key=lambda kv: kv[1])[0]
    return float(most)


# =========================
# Layout Line
# =========================

class Line:
    __slots__ = ("text", "page", "y", "x0", "x1", "font_size", "bold", "centered")
    def __init__(self, text: str, page: int, y: float = 0.0, x0: float = 0.0, x1: float = 0.0,
                 font_size: Optional[float] = None, bold: Optional[bool] = None,
                 centered: Optional[bool] = None):
        self.text = text
        self.page = page
        self.y = y
        self.x0 = x0
        self.x1 = x1
        self.font_size = font_size
        self.bold = bold
        self.centered = centered


# =========================
# Heading detector
# =========================

def _looks_affiliation_or_location(s: str) -> bool:
    s0 = s.strip()
    if re.match(r"^[A-Z][a-zA-Z]+,\s*[A-Z]{2}(?:,\s*(USA|United States))?$", s0):
        return True
    if re.search(r"@|doi:|10\.\d{4,9}/", s0, re.IGNORECASE):
        return True
    if re.search(r"\b(university|institute|department|school|college|laboratory|centre|center)\b", s0, re.IGNORECASE):
        return True
    if s0.startswith("{") and s0.endswith("}"):
        return True
    return False


def _looks_citation_fragment(s: str) -> bool:
    """
    Detect if text looks like a citation fragment that shouldn't be a section header
    """
    s0 = s.strip()
    
    # Author name patterns: "J. Smith," or "Smith, J."
    if re.match(r'^[A-Z]\.\s+[A-Z][a-z]+,', s0):
        return True
    if re.match(r'^[A-Z][a-z]+,\s+[A-Z]\.', s0):
        return True
    
    # Citation indicators
    if re.search(r'\bet\s+al\.|pp\.\s+\d+|vol\.\s+\d+|no\.\s+\d+', s0, re.IGNORECASE):
        return True
    
    # Multiple author names (3+ commas, short text)
    if s0.count(',') >= 3 and len(s0.split()) <= 12:
        return True
    
    # Journal/venue patterns
    if re.search(r'\bJournal\s+of\b|\bProceedings\s+of\b|\bIEEE\b|\bACM\b', s0):
        return True
    
    # Year patterns common in citations
    if re.search(r'\b(19|20)\d{2}[a-z]?\b.*[,.]', s0):
        return True
    
    # DOI or URL patterns
    if re.search(r'doi:|http:|www\.|\.com|\.org', s0, re.IGNORECASE):
        return True
    
    # Specific problematic patterns from your output
    if re.search(r'\bUgurbil\b|\bBlakely\b|\bMilkie\b|\bKazimiers\b|\bSchalek\b', s0):
        return True
    
    # Very short fragments (likely broken citations)
    if len(s0) < 60 and s0.count(',') >= 2:
        return True
    
    # Publication-like patterns
    if re.search(r'\b(Cell|Nature|Science|Nat\.|Proc\.|Int\.)\b', s0):
        return True
    
    return False


class HeadingHit:
    __slots__ = ("original", "normalized", "page", "index", "score", "label")
    def __init__(self, original: str, normalized: str, page: int, index: int, score: float, label: str = "unknown"):
        self.original = original
        self.normalized = normalized
        self.page = page
        self.index = index
        self.score = score
        self.label = label


class SectionSpan:
    __slots__ = ("label", "heading", "start_index", "end_index")
    def __init__(self, label: str, heading: HeadingHit, start_index: int, end_index: int):
        self.label = label
        self.heading = heading
        self.start_index = start_index
        self.end_index = end_index


class AcademicSectionExtractor:
    def __init__(
        self,
        min_heading_conf: int = 4,  # Fixed to integer
        max_heading_words: int = 18,
        anchor_weight: float = 0.55,
        prefer_layout: bool = True,
        masked_indices: Optional[set] = None,
    ):
        self.min_heading_conf = min_heading_conf
        self.max_heading_words = max_heading_words
        self.anchor_weight = anchor_weight
        self.prefer_layout = prefer_layout
        self.masked_indices = masked_indices or set()
        self._canon_tokens = {k: [_tokenize(v) for v in vs] for k, vs in CANONICAL.items()}

    def extract_from_lines(self, lines: List[Line]) -> Tuple[List[HeadingHit], List[SectionSpan]]:
        discovered = self._discover_headings(lines)
        self._label_headings(discovered)
        spans = self._spans(discovered, len(lines))
        return discovered, spans
    
    def _heading_conf(self, ln: Line, prev_blank: bool, next_blank: bool, body_fs: Optional[float]) -> int:
        s = _norm_space(ln.text)
        if not s or len(s.split()) > self.max_heading_words:
            return -999
        
        # Hard rejections to prevent junk headings
        if _looks_affiliation_or_location(s):
            return -999
        
        # NEW: Add citation fragment check
        if _looks_citation_fragment(s):
            return -999

        score = 0
        if prev_blank or next_blank:
            score += 2
        else:
            score -= 2

        if _looks_numbered_prefix(s):
            score += 1

        if _is_titleish_or_upper(s):
            score += 1

        if _ends_like_heading(s):
            score += 1

        stop = {"the","of","and","to","in","a","an","on","for","with","from","by","as","at","or","vs","via","is","are","be","this","that"}
        toks = [w.lower() for w in _WORDS.findall(s)]
        if toks:
            ratio_stop = sum(t in stop for t in toks) / len(toks)
            if ratio_stop <= 0.6:
                score += 1

        if self.prefer_layout and body_fs and ln.font_size:
            if ln.font_size >= body_fs + 1.5:
                score += 2
        if self.prefer_layout and ln.bold:
            score += 1
        if self.prefer_layout and ln.centered:
            score += 1

        if not _looks_numbered_prefix(s):
            strong_layout = (body_fs and ln.font_size and ln.font_size >= body_fs + 1.5)
            if not (strong_layout and (ln.bold or ln.centered or s.isupper())):
                score -= 3

        return score

    def _discover_headings(self, lines: List[Line]) -> List[HeadingHit]:
        body_fs = _estimate_body_font(ln.font_size for ln in lines if ln.font_size)
        N = len(lines)
        hits: List[HeadingHit] = []

        # Compute per-page header cut for suppressing spurious title fragments
        page_to_y = {}
        for ln in lines:
            page_to_y.setdefault(ln.page, []).append(ln.y)
        header_cut: Dict[int, float] = {}
        for p, ys in page_to_y.items():
            ymin, ymax = min(ys), max(ys)
            header_cut[p] = ymin + 0.30 * max(ymax - ymin, 1.0)

        for i, ln in enumerate(lines):
            if i in self.masked_indices:
                continue
            s = _norm_space(ln.text)
            if not s:
                continue
            prev_blank = (i == 0) or (not _norm_space(lines[i-1].text))
            next_blank = (i == N - 1) or (not _norm_space(lines[i+1].text))

            conf = self._heading_conf(ln, prev_blank, next_blank, body_fs)
            norm = self._normalize_heading_text(s)

            # Whitelist canonical anchors even with weak layout
            norm_low = norm.lower()
            if norm_low in {"references", "bibliography", "appendix", "appendices", "acknowledgments", "acknowledgements", "abstract", "keywords"}:
                conf = max(conf, self.min_heading_conf)

            # Suppress stray title fragments in the header zone of page-1 unless canonical
            if ln.page == 1 and ln.y <= header_cut.get(1, float("inf")):
                if norm_low not in {"abstract", "keywords"} and not _looks_numbered_prefix(s):
                    # Keep only if it's strongly layout-y (big/bold/center)
                    strong_layout = (body_fs and ln.font_size and ln.font_size >= body_fs + 2.0) and (ln.bold or ln.centered)
                    if not strong_layout:
                        conf = -999

            if conf < self.min_heading_conf:
                continue

            hits.append(HeadingHit(
                original=ln.text.strip(),
                normalized=norm,
                page=ln.page,
                index=i,
                score=float(conf),
            ))

        # dedupe by normalized text, keep best score then earliest index
        best_by_text: Dict[str, HeadingHit] = {}
        for h in hits:
            key = h.normalized
            keep = best_by_text.get(key)
            if keep is None or (h.score > keep.score) or (h.score == keep.score and h.index < keep.index):
                best_by_text[key] = h

        deduped = sorted(best_by_text.values(), key=lambda hh: hh.index)
        return deduped

    def _normalize_heading_text(self, s: str) -> str:
        s = s.strip()
        s = re.sub(rf"^\s*(?:{_NUMSEQ}|{_ROMAN}|[A-Za-z])(?:[\.\)]|\s+-)?\s+", "", s)
        s = re.sub(r"\s*[:\-–—]\s*$", "", s)
        s = _norm_space(s)
        return s

    def _label_headings(self, headings: List[HeadingHit]) -> None:
        for h in headings:
            htoks = _tokenize(h.normalized)
            best_label, best_score = "unknown", 0.0
            for lab, vlist in CANONICAL.items():
                for v in vlist:
                    vtok = _tokenize(v)
                    sc = 0.6 * _jaccard(htoks, vtok) + 0.4 * _ratio(h.normalized, " ".join(vtok))
                    if lab == "discussion" and {"results", "discussion"} <= set(htoks):
                        sc += 0.05
                    if lab == "evaluation" and ("evaluation" in htoks or "experiments" in htoks):
                        sc += 0.05
                    if sc > best_score:
                        best_score, best_label = sc, lab
            h.label = best_label if best_score >= self.anchor_weight else "unknown"

    def _spans(self, headings: List[HeadingHit], total_lines: int) -> List[SectionSpan]:
        if not headings:
            return []
        spans: List[SectionSpan] = []
        for i, h in enumerate(headings):
            start = h.index
            end = headings[i+1].index - 1 if i + 1 < len(headings) else total_lines - 1
            spans.append(SectionSpan(h.label, h, start, end))
        return spans


# =========================
# Parser class (public API)
# =========================

class ImprovedAcademicPDFParser:
    def __init__(
        self,
        keep_abstract_in_full_text: bool = True,
        add_abstract_as_section: bool = True,
    ):
        self.keep_abstract_in_full_text = keep_abstract_in_full_text
        self.add_abstract_as_section = add_abstract_as_section

        self.metadata_patterns = [
            r'^.*?@.*?\.(edu|com|org|net).*?$',
            r'^(department|faculty|school|college|laboratory|centre|center)\b.*$',
            r'^.*(university|institute|laboratory|lab|dept\.)\b.*$',
            r'^\{.*\}$',
            r'^\(?[A-Z][a-z]+, [A-Z]{2}\)?(?: (USA|United States))?$',
        ]

        self.domain_keywords = [
            "graph", "vertex", "edge", "node", "network", "subgraph",
            "isomorphism", "algorithm", "complexity", "matching", "motif",
            "parallel", "scalable", "performance"
        ]

        self.extractor: Optional[AcademicSectionExtractor] = None

    # ---------- public pipeline ----------
    def process_pdf(self, pdf_path: Path) -> ProcessedPaper:
        logger.info(f"Processing PDF: {pdf_path.name}")
        lines, page_map, page_count, first_page_lines, first_page_global_idx = self._extract_lines_with_layout(pdf_path)

        # boundary_lines: never reflow or dehyphenate across newlines
        boundary_lines = self._build_boundary_lines(lines)              # preserves 1:1 with `lines`
        boundary_text = "\n".join(boundary_lines)

        # full_text: nice to read; OK to reflow
        full_text = self._build_full_text(lines)

        # Title + authors from page 1 layout
        title, title_idx_glob = self._title_from_layout(first_page_lines, first_page_global_idx)
        authors = self._authors_from_layout(first_page_lines, title, first_page_global_idx, title_idx_glob)

        # Initialize extractor with masked indices (title lines must not become headings)
        masked = set(title_idx_glob)
        self.extractor = AcademicSectionExtractor(
            min_heading_conf=4,  # Fixed to integer
            anchor_weight=0.55,
            prefer_layout=True,
            masked_indices=masked
        )

        # discover headings & spans (indices refer to `lines`/`boundary_lines`)
        headings, spans = self.extractor.extract_from_lines(lines)

        metadata = self._extract_metadata(full_text)
        if title:
            metadata.title = title
        if authors:
            metadata.authors = authors
        metadata.pages = page_count

        # abstract (prefer layout-based; then fallback to regex on boundary_text)
        abstract_text, abstract_span = self._extract_abstract_layout(lines, boundary_lines, headings, spans)
        if not abstract_text:
            abstract_text, _ = self._extract_abstract_regex(boundary_text)

        abstract_section = None
        if abstract_text:
            metadata.abstract = abstract_text
            if self.add_abstract_as_section:
                page_start = page_end = 1
                if abstract_span is not None:
                    s, e = abstract_span
                    pages = page_map[s:e + 1] if 0 <= s < len(page_map) else []
                    if pages:
                        page_start, page_end = pages[0], pages[-1]
                abstract_section = PaperSection(
                    title="Abstract",
                    content=abstract_text,
                    page_start=page_start,
                    page_end=page_end,
                    section_type="abstract",
                )
        else:
            logger.warning("No valid abstract found.")

        # sections from spans using boundary_lines (stable indices)
        sections = self._sections_from_spans(spans, boundary_lines, page_map)
        if abstract_section and (not sections or sections[0].section_type != "abstract"):
            sections.insert(0, abstract_section)

        processed_paper = ProcessedPaper(
            filename=pdf_path.name,
            metadata=metadata,
            sections=sections,
            full_text=full_text,
            total_pages=page_count
        )

        logger.success(f"Processing complete: {pdf_path.name}  "
                       f"(title={metadata.title!r}, authors={len(metadata.authors)}, "
                       f"sections={len(sections)}, pages={page_count})")
        return processed_paper

    def save_processed_paper(self, processed_paper: ProcessedPaper, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_filename = re.sub(r"[^\w\-_\.]", "_", processed_paper.filename)
        out = output_dir / f"{safe_filename}.json"
        payload = {
            "filename": processed_paper.filename,
            "metadata": asdict(processed_paper.metadata),
            "sections": [asdict(s) for s in processed_paper.sections],
            "full_text": processed_paper.full_text,
            "total_pages": processed_paper.total_pages,
            "processed_with": "ImprovedAcademicPDFParser",
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"Saved: {out}")
        return out

    # ---------- stage 1: extract layout (column-aware order that preserves wide lines) ----------
    def _extract_lines_with_layout(self, pdf_path: Path) -> Tuple[List[Line], List[int], int, List[Line], List[int]]:
        doc = fitz.open(pdf_path)
        lines: List[Line] = []
        page_map: List[int] = []
        first_page_lines: List[Line] = []
        first_page_global_idx: List[int] = []

        for pno in range(len(doc)):
            page = doc[pno]
            info = page.get_text("dict")
            page_width = page.rect.width
            page_height = page.rect.height

            # collect raw per-page lines with bbox
            page_lines: List[Line] = []
            for blk in info.get("blocks", []):
                if "lines" not in blk:
                    continue
                for ln in blk["lines"]:
                    spans = ln.get("spans", [])
                    text = "".join(s.get("text", "") for s in spans).strip()
                    x0, y0, x1, y1 = ln.get("bbox", [0, 0, 0, 0])

                    if not text:
                        page_lines.append(Line(text="", page=pno + 1, y=y0, x0=x0, x1=x1))
                        continue

                    sizes = [s.get("size") for s in spans if s.get("size")]
                    font_size = (sum(sizes) / len(sizes)) if sizes else None
                    bold = any(("Bold" in (s.get("font", "") or "")) or (s.get("flags", 0) & 2)
                               for s in spans)
                    centered = abs((page_width / 2) - ((x0 + x1) / 2)) < page_width * 0.1

                    text = _fix_ligatures(text)
                    page_lines.append(Line(text=text, page=pno + 1, y=y0, x0=x0, x1=x1,
                                           font_size=font_size, bold=bold, centered=centered))

            page_lines_sorted = self._column_order(page_lines, page_width, page_height)

            base_idx = len(lines)
            lines.extend(page_lines_sorted)
            page_map.extend([pno + 1] * len(page_lines_sorted))

            if pno == 0:
                first_page_lines = page_lines_sorted
                first_page_global_idx = list(range(base_idx, base_idx + len(page_lines_sorted)))

        page_count = len(doc)
        doc.close()
        return lines, page_map, page_count, first_page_lines, first_page_global_idx

    def _column_order(self, page_lines: List[Line], page_width: float, page_height: float) -> List[Line]:
        """Preserve full-width lines; only apply 2-col below a cutoff; merge wide+left by y."""
        if not page_lines:
            return page_lines

        # Sort raw by y,x0 as a baseline
        page_lines = sorted(page_lines, key=lambda l: (l.y, l.x0))

        # Simple cutoff: header zone = top 30% of page height (title/authors/abstract often live here)
        min_y = min((ln.y for ln in page_lines), default=0.0)
        max_y = max((ln.y for ln in page_lines), default=0.0)
        spread = max(max_y - min_y, 1.0)
        header_cut = min_y + 0.30 * spread

        # Identify wide vs left/right by center and width
        mid = page_width / 2.0
        def is_wide(ln: Line) -> bool:
            return (ln.x1 - ln.x0) >= 0.60 * page_width

        # Split header/body
        header = [ln for ln in page_lines if ln.y < header_cut]
        body = [ln for ln in page_lines if ln.y >= header_cut]

        # Header: keep natural reading order
        header_sorted = sorted(header, key=lambda l: (l.y, l.x0))

        # Body: detect two columns
        centers = [(ln, (ln.x0 + ln.x1) / 2.0) for ln in body if ln.text.strip()]
        left = [ln for ln, cx in centers if cx < mid * 0.98]
        right = [ln for ln, cx in centers if cx >= mid * 1.02]
        wide = [ln for ln in body if is_wide(ln)]

        two_col = len(left) >= 0.25 * len(centers) and len(right) >= 0.25 * len(centers)

        if not two_col:
            body_sorted = sorted(body, key=lambda l: (l.y, l.x0))
            return header_sorted + body_sorted

        # two columns: sort each group
        left_sorted = sorted([ln for ln in left if ln not in wide], key=lambda l: l.y)
        right_sorted = sorted([ln for ln in right if ln not in wide], key=lambda l: l.y)
        wide_sorted = sorted(wide, key=lambda l: l.y)

        # Merge wide into left by y so headings precede left-column paragraphs below them
        merged_left: List[Line] = []
        i = j = 0
        while i < len(left_sorted) and j < len(wide_sorted):
            if wide_sorted[j].y <= left_sorted[i].y:
                merged_left.append(wide_sorted[j]); j += 1
            else:
                merged_left.append(left_sorted[i]); i += 1
        while i < len(left_sorted):
            merged_left.append(left_sorted[i]); i += 1
        while j < len(wide_sorted):
            merged_left.append(wide_sorted[j]); j += 1

        # Append right column after left+wide (standard reading order)
        ordered = header_sorted + merged_left + right_sorted

        # Reinsert blank lines
        blanks = [ln for ln in page_lines if not ln.text.strip()]
        ordered += blanks
        # Stable uniqueness
        seen = set()
        out: List[Line] = []
        for ln in ordered:
            key = (ln.y, ln.x0, ln.x1, id(ln))
            if key in seen:
                continue
            seen.add(key)
            out.append(ln)
        return out

    # ---------- stage 2: build boundary + full_text ----------
    def _build_boundary_lines(self, lines: List[Line]) -> List[str]:
        """
        Build a newline-preserving, line-by-line text list that matches `lines` 1:1.
        Don't do cross-line dehyphenation or paragraph wrap fixing here.
        """
        out: List[str] = []
        for ln in lines:
            s = ln.text.replace("\t", " ")
            s = s.replace("\u00A0", " ")
            s = re.sub(r"[ ]+", " ", s).rstrip()
            out.append(s)
        return out

    def _build_full_text(self, lines: List[Line]) -> str:
        """
        A nicer full_text for reading/metadata. Safe to dehyphenate/reflow here.
        """
        raw = "\n".join(self._build_boundary_lines(lines))
        raw = _safe_dehyphenate_for_fulltext(raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw

    # ---------- title/authors from layout ----------
    def _title_from_layout(self, first_page: List[Line], first_page_idx: List[int]) -> Tuple[Optional[str], List[int]]:
        if not first_page:
            return None, []

        ys = [ln.y for ln in first_page]
        min_y, max_y = (min(ys), max(ys)) if ys else (0.0, 1.0)
        cut = min_y + 0.30 * max(max_y - min_y, 1.0)

        region = [(ln, gi) for ln, gi in zip(first_page, first_page_idx) if ln.y <= cut and ln.text.strip()]
        if not region:
            region = list(zip(first_page[:40], first_page_idx[:40]))

        sizes = [ln.font_size for ln, _ in region if ln.font_size]
        if not sizes:
            return None, []
        max_size = max(sizes)

        title_lines: List[str] = []
        title_idxs: List[int] = []
        for (ln, gi) in region:
            if (ln.font_size and abs(ln.font_size - max_size) <= 1.0 and
                not _looks_affiliation_or_location(ln.text) and
                not re.search(r"\b(Abstract|ABSTRACT)\b", ln.text) and
                len(ln.text.strip()) >= 6):
                if self._looks_author_line(ln.text):
                    continue
                title_lines.append(_norm_space(ln.text))
                title_idxs.append(gi)
            elif title_lines:
                break

        title = _norm_space(" ".join(title_lines)) if title_lines else None
        if title and self._looks_author_line(title):
            return None, []
        if title and 8 < len(title) < 260:
            return title, title_idxs
        return None, []

    def _looks_author_line(self, s: str) -> bool:
        if '+' in s:
            return True
        if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z]\.)*\s+[A-Z][a-z]+(?:,| and )", s):
            return True
        if s.count(",") >= 2 and sum(w[0:1].isupper() for w in s.split()) >= 3:
            return True
        return False

    def _authors_from_layout(self, first_page: List[Line], title: Optional[str],
                             first_page_idx: List[int], title_idx_glob: List[int]) -> List[str]:
        if not first_page:
            return []

        start_local = 0
        if title_idx_glob:
            last_title_global = max(title_idx_glob)
            try:
                start_local = first_page_idx.index(last_title_global) + 1
            except ValueError:
                start_local = 0

        buf_lines: List[str] = []
        for ln in first_page[start_local:start_local + 80]:
            t = ln.text.strip()
            if not t:
                if buf_lines:
                    break
                continue
            if re.search(r"\b(Abstract|ABSTRACT|Introduction|INTRODUCTION)\b", t):
                break
            if _looks_affiliation_or_location(t):
                break
            buf_lines.append(t)

        joined = " ".join(buf_lines)
        joined = re.sub(r"\{[^}]+\}", " ", joined)           # remove {email list}
        joined = re.sub(r"\+\s*\S.*?(?=(,| and |$))", " ", joined)  # footnote markers

        name_pat = re.compile(
            r"\b([A-Z][a-z]+(?:\s+[A-Z]\.)*(?:\s+[A-Z][a-z]+(?:[-'][A-Za-z]+)?)|\b[A-Z]\.[A-Z][a-z]+)\b"
        )
        split_parts = re.split(r";|, and | and |,|\u2020|\u2021|\band\b", joined)

        authors: List[str] = []
        for p in split_parts:
            p = p.strip()
            if not p or _looks_affiliation_or_location(p):
                continue
            for m in name_pat.finditer(p):
                cand = m.group(0).strip()
                if len(cand.split()) >= 2 and not _looks_affiliation_or_location(cand):
                    if cand not in authors:
                        authors.append(cand)

        if not authors:
            window_text = " ".join(
                ln.text for ln in first_page[:start_local + 80]
                if ln.text and not _looks_affiliation_or_location(ln.text)
                and not re.search(r"\b(Abstract|ABSTRACT)\b", ln.text)
            )
            for m in name_pat.finditer(window_text):
                cand = m.group(0).strip()
                if len(cand.split()) >= 2 and cand not in authors:
                    authors.append(cand)

        if not authors:
            dense = [ln.text for ln in first_page if ln.text and ln.text.count(",") >= 2 and not _looks_affiliation_or_location(ln.text)]
            if dense:
                for m in name_pat.finditer(" ".join(dense[:3])):
                    cand = m.group(0).strip()
                    if len(cand.split()) >= 2 and cand not in authors:
                        authors.append(cand)

        return authors

    # ---------- metadata ----------
    def _extract_metadata(self, full_text: str) -> PaperMetadata:
        meta = PaperMetadata()

        m_year = re.search(r"\b(19|20)\d{2}\b", full_text)
        if m_year:
            try:
                meta.year = int(m_year.group(0))
            except Exception:
                pass

        m_doi = re.search(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)\b", full_text, re.IGNORECASE)
        if m_doi:
            meta.doi = m_doi.group(1).rstrip(").,;")

        m_venue = re.search(r"(Proceedings of the .+?|IEEE .+? Conference|ACM .+? Conference)[\s,]", full_text)
        if m_venue:
            meta.venue = _norm_space(m_venue.group(1))

        txt_low = full_text.lower()
        meta.keywords = [kw for kw in self.domain_keywords if kw in txt_low][:10]
        return meta

    # ---------- abstract (layout-first, then regex fallback) ----------
    def _extract_abstract_layout(
        self,
        lines: List[Line],
        boundary_lines: List[str],
        headings: List[HeadingHit],
        spans: List[SectionSpan],
    ) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
        # First: look for a heading labeled "abstract"
        for sp in spans:
            if sp.label == "abstract":
                s = sp.start_index + 1
                e = sp.end_index
                if e >= s:
                    chunk = "\n".join(boundary_lines[s:e + 1]).strip()
                    chunk = self._clean_paragraph(chunk)
                    if self._is_reasonable_abstract(chunk):
                        logger.info("Abstract extracted via span labeling (layout).")
                        return chunk, (s, e)

        # Second: scan the first page lines for "Abstract" variants
        # Find first index on page 1 with "Abstract" heading or "Abstract—" inline
        candidates: List[int] = []
        for idx, ln in enumerate(lines):
            if ln.page != 1:
                continue
            t = boundary_lines[idx]
            if re.match(r"^\s*(ABSTRACT|Abstract)\s*[\-–—:]?\s*$", t):
                candidates.append(idx)
            elif re.match(r"^\s*(ABSTRACT|Abstract)\s*[\-–—:]\s*\S+", t):
                # Abstract content begins on the same line
                candidates.append(idx)

        if not candidates:
            return None, None

        start_idx = min(candidates)
        # If content starts same line, seed with tail after the label
        first_line = boundary_lines[start_idx]
        m_inline = re.match(r"^\s*(ABSTRACT|Abstract)\s*[\-–—:]\s*(.+)$", first_line)
        collected: List[str] = []
        if m_inline:
            collected.append(m_inline.group(2).strip())

        # Collect subsequent lines until a canonical next heading or keywords block
        stop_at = {"introduction", "keywords", "index terms"}
        stop_patterns = [
            re.compile(r"^\s*(I\.?|1\.?)\s*(INTRODUCTION|Introduction)\b"),
            re.compile(r"^\s*(KEYWORDS|Keywords|Index Terms)\b"),
        ]

        i = start_idx + 1
        while i < len(boundary_lines):
            ln = lines[i]
            if ln.page != 1 and collected:
                break  # abstract rarely spans beyond page-1 in these venues

            txt = boundary_lines[i].strip()
            if not txt:
                i += 1
                continue

            # Stop conditions
            low = txt.lower()
            if any(pat.match(txt) for pat in stop_patterns):
                break

            # Also stop if this line is a detected heading from our heading list
            # (excluding the Abstract line itself)
            is_heading_here = any(h.index == i for h in headings)
            if is_heading_here:
                break

            collected.append(txt)
            i += 1

        abstract = self._clean_paragraph(" ".join(collected))
        if self._is_reasonable_abstract(abstract):
            logger.info("Abstract extracted via first-page layout scan.")
            return abstract, (start_idx, i - 1)

        return None, None

    def _extract_abstract_regex(self, boundary_text: str) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
        # Regex fallback on the newline-preserving text
        pat = (
            r"(?:^|\n)\s*ABSTRACT\s*[\-–—:]?\s*(.*?)(?=\n\s*(?:I\.?|1\.?)\s*(?:INTRODUCTION|Introduction)\b)"
            r"|"
            r"(?:^|\n)\s*Abstract\s*[\-–—:]?\s*(.*?)(?=\n\s*(?:I\.?|1\.?)\s*(?:INTRODUCTION|Introduction)\b)"
        )
        m = re.search(pat, boundary_text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            abstract = (m.group(1) or m.group(2) or "").strip()
            abstract = self._clean_paragraph(abstract)
            if self._is_reasonable_abstract(abstract):
                logger.info("Abstract extracted via regex fallback.")
                return abstract, None
        return None, None

    def _is_reasonable_abstract(self, s: str) -> bool:
        return len(s) >= 50 and len(s.split()) >= 10

    def _clean_paragraph(self, s: str) -> str:
        s = s.replace("\u00a0", " ")
        s = re.sub(r"\s+", " ", s).strip()
        return s

    # ---------- sections ----------
    def _sections_from_spans(self, spans: List[SectionSpan], boundary_lines: List[str], page_map: List[int]) -> List[PaperSection]:
        sections: List[PaperSection] = []
        for sp in spans:
            start = sp.start_index
            end = sp.end_index
            if end <= start:
                continue
            title = sp.heading.normalized or sp.heading.original

            # Slice from boundary_lines so indices match exactly
            body_lines = boundary_lines[start + 1: end + 1]
            body = "\n".join(body_lines).strip()
            if len(body) < 50:
                continue

            pages = page_map[start: end + 1] if 0 <= start < len(page_map) else []
            page_start = pages[0] if pages else 1
            page_end = pages[-1] if pages else page_start

            label = sp.label if sp.label != "unknown" else "section"

            # Debug trace for boundary verification
            logger.debug(f"Section '{title}' [{label}]: lines {start+1}-{end} "
                         f"| preview: {body[:100].replace(chr(10),' ')}")

            sections.append(PaperSection(
                title=title,
                content=body,
                page_start=int(page_start),
                page_end=int(page_end),
                section_type=label
            ))
        return sections


# =========================
# Optional CLI
# =========================

def main():
    import sys
    if len(sys.argv) < 3:
        print("Usage: python improved_pdf_parser.py <pdf_path> <output_dir>")
        return
    pdf_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    parser = ImprovedAcademicPDFParser()
    processed = parser.process_pdf(pdf_path)
    parser.save_processed_paper(processed, out_dir)


if __name__ == "__main__":
    main()