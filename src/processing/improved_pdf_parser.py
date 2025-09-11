#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Improved Academic PDF Parser (layout-first)
- Robust title from largest-font block(s) on page 1
- Solid author extraction from lines after title, before affiliations/emails
- Layout-aware heading discovery with strong anti-noise filters
- Canonical labeling via fuzzy anchors (keeps original headings)
- Abstract via span-preferred, IEEE/ACM regex fallback
- Optional: keep abstract inside full_text; always add as explicit section
- Page start/end for sections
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
    full_text: str
    total_pages: int


# =========================
# Internal helpers
# =========================

_ROMAN = r"(?:[IVXLCDM]+)"
_ALPHA = r"(?:[A-Za-z])"
_NUMSEQ = r"(?:\d+(?:\.\d+)*)"
_PREFIX = rf"(?:{_NUMSEQ}|{_ROMAN}|{_ALPHA})(?:[\.\)]|\s+-)?"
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


def _safe_dehyphenate(text: str) -> str:
    """
    Join words split across hyphen + newline, but keep acronymic ALLCAPS like 'VF2-PS'.
    """
    pattern = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([A-Za-z]{2,})")

    def repl(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if left.isupper() and right.isupper():
            return f"{left}-{right}"
        return left + right

    text = pattern.sub(repl, text)
    # paragraph wrap smoothing: line break without terminal punctuation and lowercase next line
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
    __slots__ = ("text", "page", "y", "font_size", "bold", "centered")
    def __init__(self, text: str, page: int, y: float = 0.0,
                 font_size: Optional[float] = None, bold: Optional[bool] = None,
                 centered: Optional[bool] = None):
        self.text = text
        self.page = page
        self.y = y
        self.font_size = font_size
        self.bold = bold
        self.centered = centered


# =========================
# Heading detector
# =========================

def _looks_affiliation_or_location(s: str) -> bool:
    s0 = s.strip()
    # pure location patterns like "Newark, NJ, USA" or "City, ST"
    if re.match(r"^[A-Z][a-zA-Z]+,\s*[A-Z]{2}(?:,\s*(USA|United States))?$", s0):
        return True
    if re.search(r"@|doi:|10\.\d{4,9}/", s0, re.IGNORECASE):
        return True
    if re.search(r"\b(university|institute|department|school|college|laboratory|centre|center)\b", s0, re.IGNORECASE):
        return True
    if s0.startswith("{") and s0.endswith("}"):  # email brace lists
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
        min_heading_conf: int = 3,
        max_heading_words: int = 18,
        anchor_weight: float = 0.55,
        prefer_layout: bool = True,
    ):
        self.min_heading_conf = min_heading_conf
        self.max_heading_words = max_heading_words
        self.anchor_weight = anchor_weight
        self.prefer_layout = prefer_layout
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
        # hard rejections to prevent junk headings
        if _looks_affiliation_or_location(s):
            return -999

        score = 0
        # Enforce at least one blank neighbor to reduce inline matches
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

        # stopword light reward
        stop = {"the","of","and","to","in","a","an","on","for","with","from","by","as","at","or","vs","via","is","are","be","this","that"}
        toks = [w.lower() for w in _WORDS.findall(s)]
        if toks:
            ratio_stop = sum(t in stop for t in toks) / len(toks)
            if ratio_stop <= 0.6:
                score += 1

        # layout boosts: require real jump if not numbered
        if self.prefer_layout and body_fs and ln.font_size:
            if ln.font_size >= body_fs + 1.5:
                score += 2
        if self.prefer_layout and ln.bold:
            score += 1
        if self.prefer_layout and ln.centered:
            score += 1

        # If not numbered, require either font jump + (bold or centered or UPPER)
        if not _looks_numbered_prefix(s):
            strong_layout = (body_fs and ln.font_size and ln.font_size >= body_fs + 1.5)
            if not (strong_layout and (ln.bold or ln.centered or s.isupper())):
                score -= 3  # make it very hard to pass

        return score

    def _discover_headings(self, lines: List[Line]) -> List[HeadingHit]:
        body_fs = _estimate_body_font(ln.font_size for ln in lines if ln.font_size)
        N = len(lines)
        hits: List[HeadingHit] = []

        for i, ln in enumerate(lines):
            s = _norm_space(ln.text)
            if not s:
                continue
            prev_blank = (i == 0) or (not _norm_space(lines[i-1].text))
            next_blank = (i == N - 1) or (not _norm_space(lines[i+1].text))

            conf = self._heading_conf(ln, prev_blank, next_blank, body_fs)
            if conf < self.min_heading_conf:
                continue

            norm = self._normalize_heading_text(s)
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
        s = re.sub(rf"^\s*(?:{_NUMSEQ}|{_ROMAN}|{_ALPHA})(?:[\.\)]|\s+-)?\s+", "", s)
        s = re.sub(r"\s*[:\-–—]\s*$", "", s)
        s = _norm_space(s)
        return s

    def _label_headings(self, headings: List[HeadingHit]) -> None:
        for h in headings:
            htoks = _tokenize(h.normalized)
            best_label, best_score = "unknown", 0.0
            for lab, vlist in self._canon_tokens.items():
                for vtok in vlist:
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

        self.extractor = AcademicSectionExtractor(
            min_heading_conf=3,
            anchor_weight=0.55,
            prefer_layout=True
        )

    # ---------- public pipeline ----------
    def process_pdf(self, pdf_path: Path) -> ProcessedPaper:
        logger.info(f"Processing PDF: {pdf_path.name}")
        lines, page_map, page_count, first_page_lines = self._extract_lines_with_layout(pdf_path)
        full_text, line_texts = self._post_process_lines(lines)

        # Title + authors from page 1 layout
        title = self._title_from_layout(first_page_lines)
        authors = self._authors_from_layout(first_page_lines, title)

        # discover headings & spans
        headings, spans = self.extractor.extract_from_lines(lines)

        metadata = self._extract_metadata(full_text)
        if title:
            metadata.title = title
        if authors:
            metadata.authors = authors
        metadata.pages = page_count

        # abstract (may return line span)
        abstract_text, abstract_span = self._extract_abstract(full_text, headings, spans)
        abstract_section = None
        if abstract_text:
            metadata.abstract = abstract_text

            # remove abstract from full_text if configured and indices are known
            if (not self.keep_abstract_in_full_text) and abstract_span is not None:
                lines_ft = full_text.splitlines()
                s, e = abstract_span
                kept = lines_ft[:s] + lines_ft[e + 1:]
                full_text = "\n".join(kept)
                line_texts = full_text.splitlines()  # keep in sync

            # add abstract as explicit section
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

        # sections
        sections = self._sections_from_spans(spans, line_texts, page_map)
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
        out = output_dir / f"improved_{safe_filename}.json"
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

    # ---------- stage 1: extract layout ----------
    def _extract_lines_with_layout(self, pdf_path: Path) -> Tuple[List[Line], List[int], int, List[Line]]:
        doc = fitz.open(pdf_path)
        lines: List[Line] = []
        page_map: List[int] = []
        first_page_lines: List[Line] = []

        for pno in range(len(doc)):
            page = doc[pno]
            info = page.get_text("dict")
            page_width = page.rect.width

            for blk in info.get("blocks", []):
                if "lines" not in blk:
                    continue
                for ln in blk["lines"]:
                    spans = ln.get("spans", [])
                    text = "".join(s.get("text", "") for s in spans).strip()
                    # preserve blanks
                    if not text:
                        lobj = Line(text="", page=pno + 1)
                        lines.append(lobj)
                        page_map.append(pno + 1)
                        if pno == 0: first_page_lines.append(lobj)
                        continue

                    sizes = [s.get("size") for s in spans if s.get("size")]
                    font_size = (sum(sizes) / len(sizes)) if sizes else None
                    bold = any(("Bold" in (s.get("font", "") or "")) or (s.get("flags", 0) & 2)
                               for s in spans)
                    x0, y0, x1, y1 = ln.get("bbox", [0, 0, 0, 0])
                    centered = abs((page_width / 2) - ((x0 + x1) / 2)) < page_width * 0.1

                    text = _fix_ligatures(text)

                    lobj = Line(text=text, page=pno + 1, y=y0,
                                font_size=font_size, bold=bold, centered=centered)
                    lines.append(lobj)
                    page_map.append(pno + 1)
                    if pno == 0:
                        first_page_lines.append(lobj)

        doc.close()
        page_count = len({p for p in page_map}) if page_map else len(doc)
        return lines, page_map, page_count, first_page_lines

    # ---------- stage 2: cleanup ----------
    def _post_process_lines(self, lines: List[Line]) -> Tuple[str, List[str]]:
        cleaned: List[str] = []
        for ln in lines:
            s = ln.text.replace("\t", " ")
            s = re.sub(r"[ \u00A0]+", " ", s)
            s = s.rstrip()
            cleaned.append(s)

        full_text = "\n".join(cleaned)
        full_text = _safe_dehyphenate(full_text)
        full_text = re.sub(r"\n{3,}", "\n\n", full_text)
        return full_text, full_text.splitlines()

    # ---------- title/authors from layout ----------
    def _title_from_layout(self, first_page: List[Line]) -> Optional[str]:
        # find top region until 'Abstract'/'Introduction'
        stop_idx = None
        for i, ln in enumerate(first_page[:200]):
            if re.search(r"\b(Abstract|ABSTRACT|Introduction|INTRODUCTION)\b", ln.text):
                stop_idx = i
                break
        top = first_page[:stop_idx] if stop_idx is not None else first_page[:80]
        # pick the max font size
        sizes = [ln.font_size for ln in top if ln.font_size]
        if not sizes:
            return None
        max_size = max(sizes)
        # collect contiguous lines within ~0.6pt of max_size near the top (allow two-line titles)
        title_lines: List[str] = []
        started = False
        for ln in top:
            if ln.font_size and abs(ln.font_size - max_size) <= 0.6 and ln.text.strip():
                if self._looks_author_line(ln.text):
                    continue
                title_lines.append(_norm_space(ln.text))
                started = True
            elif started:
                break
        title = _norm_space(" ".join(title_lines)).strip() if title_lines else None
        if title and self._looks_author_line(title):
            return None
        if title and 8 < len(title) < 250:
            return title
        return None

    def _looks_author_line(self, s: str) -> bool:
        if '+' in s:
            return True
        if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z]\.)*\s+[A-Z][a-z]+(?:,| and )", s):
            return True
        if s.count(",") >= 2 and sum(w[0:1].isupper() for w in s.split()) >= 3:
            return True
        return False

    def _authors_from_layout(self, first_page: List[Line], title: Optional[str]) -> List[str]:
        if not first_page:
            return []
        # find where title ended
        start_idx = 0
        if title:
            for i, ln in enumerate(first_page[:120]):
                if title.strip().startswith(_norm_space(ln.text).split(" ")[0]):
                    start_idx = i + 1
        # collect contiguous lines until affiliations/emails/abstract
        buf: List[str] = []
        for ln in first_page[start_idx:start_idx+40]:
            t = ln.text.strip()
            if not t:
                if buf:
                    break
                continue
            if re.search(r"\b(Abstract|ABSTRACT|Introduction|INTRODUCTION)\b", t):
                break
            if _looks_affiliation_or_location(t):
                break
            buf.append(t)

        joined = " ".join(buf)
        # remove footnote fragments like "+ Sounak ..."
        joined = re.sub(r"\+\s*\S.*?(?=(,| and |$))", "", joined)

        # split candidates
        parts = re.split(r";|, and | and |,|\u2020|\u2021", joined)
        name_pat = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z]\.)*(?:\s+[A-Z][a-z]+))\b")
        authors: List[str] = []
        for p in parts:
            p = p.strip()
            if not p or _looks_affiliation_or_location(p):
                continue
            for m in name_pat.finditer(p):
                name = m.group(1).strip()
                if len(name.split()) >= 2 and name not in authors:
                    authors.append(name)
        return authors

    # ---------- metadata ----------
    def _extract_metadata(self, full_text: str) -> PaperMetadata:
        meta = PaperMetadata()

        m_year = re.search(r"\b(19|20)\d{2}\b", full_text)
        if m_year:
            try: meta.year = int(m_year.group(0))
            except Exception: pass

        m_doi = re.search(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)\b", full_text, re.IGNORECASE)
        if m_doi:
            meta.doi = m_doi.group(1).rstrip(").,;")

        m_venue = re.search(r"(Proceedings of the .+?|IEEE .+? Conference|ACM .+? Conference)[\s,]", full_text)
        if m_venue:
            meta.venue = _norm_space(m_venue.group(1))

        txt_low = full_text.lower()
        meta.keywords = [kw for kw in self.domain_keywords if kw in txt_low][:10]
        return meta

    # ---------- abstract (returns text + line span) ----------
    def _extract_abstract(
        self,
        full_text: str,
        headings: List[HeadingHit],
        spans: List[SectionSpan]
    ) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
        """
        Prefer span-based extraction (line indices). Fallback to regex.
        Returns:
            (abstract_text, (start_idx, end_idx))  OR  (None, None)
        """
        # 1) span-based (have exact line indices)
        for sp in spans:
            if sp.label == "abstract":
                lines = full_text.splitlines()
                start_idx = sp.start_index + 1
                end_idx = sp.end_index
                chunk = "\n".join(lines[start_idx: end_idx + 1])
                abstract = self._clean_paragraph(chunk)
                if self._is_reasonable_abstract(abstract):
                    logger.info("Abstract extracted via span labeling.")
                    return abstract, (start_idx, end_idx)

        # 2) regex fallback (no reliable line indices)
        pat = (
            r"(?:^|\n)\s*ABSTRACT\s*[\-–—:]?\s*(.*?)(?=\n\s*(?:I\.?|1\.?)\s*(?:INTRODUCTION|Introduction)\b)"
            r"|"
            r"(?:^|\n)\s*Abstract\s*[\-–—:]?\s*(.*?)(?=\n\s*(?:I\.?|1\.?)\s*(?:INTRODUCTION|Introduction)\b)"
        )
        m = re.search(pat, full_text, flags=re.IGNORECASE | re.DOTALL)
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
    def _sections_from_spans(self, spans: List[SectionSpan], line_texts: List[str], page_map: List[int]) -> List[PaperSection]:
        sections: List[PaperSection] = []
        for sp in spans:
            start = sp.start_index
            end = sp.end_index
            if end <= start:
                continue
            title = sp.heading.normalized or sp.heading.original
            body_lines = line_texts[start + 1: end + 1]
            body = "\n".join(body_lines).strip()
            if len(body) < 50:
                continue

            pages = page_map[start: end + 1] if 0 <= start < len(page_map) else []
            page_start = pages[0] if pages else 1
            page_end = pages[-1] if pages else page_start

            label = sp.label if sp.label != "unknown" else "section"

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
