#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test the improved PDF parser and compare with original results (if present).
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path

from loguru import logger

# Project paths (same convention you used)
try:
    from config.settings import RAW_PDFS_DIR, PROCESSED_DIR
except Exception:
    ROOT = Path(__file__).resolve().parent
    RAW_PDFS_DIR = ROOT / "pdfs"
    PROCESSED_DIR = ROOT / "processed"
    RAW_PDFS_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(exist_ok=True)

# Import from your package namespace
from src.processing.improved_pdf_parser import ImprovedAcademicPDFParser


def setup_logging(level: str = "INFO") -> None:
    logger.remove()
    logger.add(lambda msg: print(msg, end=""), level=level)


def summarize_section(sec) -> str:
    preview = sec.content[:100].replace("\n", " ")
    return f"    • [{sec.section_type}] {sec.title}\n      {preview}..."


def compare_specific_files(original_file: Path, improved_file: Path) -> None:
    try:
        original_data = json.loads(original_file.read_text(encoding="utf-8"))
        improved_data = json.loads(improved_file.read_text(encoding="utf-8"))

        print(f"   📄 BEFORE (Original):")
        print(f"      Title: {original_data.get('metadata', {}).get('title')}")
        o_authors = original_data.get('metadata', {}).get('authors') or []
        print(f"      Authors: {len(o_authors)}")
        o_abs = original_data.get('metadata', {}).get('abstract') or ""
        print(f"      Abstract: {len(o_abs)} chars")
        print(f"      Sections: {len(original_data.get('sections', []))}")

        print(f"   📄 AFTER (Improved):")
        print(f"      Title: {improved_data.get('metadata', {}).get('title')}")
        i_authors = improved_data.get('metadata', {}).get('authors') or []
        print(f"      Authors: {len(i_authors)}")
        i_abs = improved_data.get('metadata', {}).get('abstract') or ""
        print(f"      Abstract: {len(i_abs)} chars")
        print(f"      Sections: {len(improved_data.get('sections', []))}")

        print(f"   🎯 Improvements:")
        if (original_data.get('metadata', {}).get('title') or "") != (improved_data.get('metadata', {}).get('title') or ""):
            print("      ✓ Title extraction changed/improved")
        if len(i_authors) > len(o_authors):
            print(f"      ✓ More authors extracted ({len(o_authors)} → {len(i_authors)})")
        if len(i_abs) > len(o_abs):
            print(f"      ✓ Abstract length increased ({len(o_abs)} → {len(i_abs)})")
        if len(improved_data.get('sections', [])) != len(original_data.get('sections', [])):
            print(f"      ✓ Section identification changed ({len(original_data.get('sections', []))} → {len(improved_data.get('sections', []))})")

    except Exception as e:
        print(f"      ❌ Error comparing files: {e}")


def compare_with_original():
    print("\n🔍 Comparing with Original Processing")
    print("=" * 50)

    original_files = [f for f in PROCESSED_DIR.glob("*.json")
                      if not (f.name.startswith("improved_") or f.name.startswith("chunked_"))]
    improved_files = list(PROCESSED_DIR.glob("improved_*.json"))

    if not original_files:
        print("📝 No original files found for comparison")
        return
    if not improved_files:
        print("📝 No improved files found yet — run processing first")
        return

    print(f"📊 Found {len(original_files)} original and {len(improved_files)} improved files")
    improved_index = {f.name.replace("improved_", ""): f for f in improved_files}

    for orig in original_files:
        name = orig.name
        imp = improved_index.get(name)
        if imp and imp.exists():
            print(f"\n📝 Comparing: {name}")
            compare_specific_files(orig, imp)


def compare_processing_results():
    print("🔧 Testing Improved PDF Parser")
    print("=" * 60)

    # Configure behavior here
    parser = ImprovedAcademicPDFParser(
        keep_abstract_in_full_text=True,   # keep abstract in full_text
        add_abstract_as_section=True       # and also emit an Abstract section
    )

    pdf_files = sorted(RAW_PDFS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"❌ No PDF files found in {RAW_PDFS_DIR}")
        return

    print(f"📁 Found {len(pdf_files)} PDF files to process:")
    for i, f in enumerate(pdf_files, 1):
        print(f"   {i}. {f.name}")

    results = []

    for pdf in pdf_files:
        print(f"\n🔄 Processing: {pdf.name}")
        print("-" * 60)
        try:
            processed = parser.process_pdf(pdf)
            out = parser.save_processed_paper(processed, PROCESSED_DIR)

            r = {
                "filename": pdf.name,
                "title": processed.metadata.title,
                "authors": processed.metadata.authors,
                "abstract_length": len(processed.metadata.abstract or ""),
                "sections": len(processed.sections),
                "total_pages": processed.total_pages,
                "has_abstract": bool(processed.metadata.abstract),
                "output_file": out,
            }
            results.append(r)

            print(f"✅ Success")
            print(f"   📄 Title: {r['title']}")
            print(f"   👥 Authors: {len(r['authors'])} found")
            if r["authors"]:
                print(f"       - {', '.join(r['authors'][:5])}")
            print(f"   📝 Abstract: {'✓' if r['has_abstract'] else '✗'} ({r['abstract_length']} chars)")
            print(f"   📖 Sections: {r['sections']}")
            print(f"   📄 Pages: {r['total_pages']}")

            if processed.sections:
                print(f"   📚 Section breakdown (first five):")
                for sec in processed.sections[:5]:
                    print(summarize_section(sec))

        except Exception as e:
            print(f"❌ Failed to process {pdf.name}: {e.__class__.__name__}: {e}")
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("🎉 Processing Summary")
    print(f"   📊 Total files: {len(pdf_files)}")
    print(f"   ✅ Successfully processed: {len(results)}")
    print(f"   ❌ Failed: {len(pdf_files) - len(results)}")

    if results:
        avg_sections = sum(r["sections"] for r in results) / len(results)
        papers_with_abs = sum(1 for r in results if r["has_abstract"])
        total_abs_len = sum(r["abstract_length"] for r in results if r["abstract_length"] > 0)
        avg_abs_len = (total_abs_len / papers_with_abs) if papers_with_abs else 0.0

        print(f"\n📈 Quality Metrics:")
        print(f"   📄 Average sections per paper: {avg_sections:.2f}")
        print(f"   📋 Papers with abstracts: {papers_with_abs}/{len(results)}")
        print(f"   📝 Average abstract length: {avg_abs_len:.0f} chars")

        print(f"\n📋 Detailed Results:")
        for r in results:
            print(f"   📄 {r['filename'][:30]:<30} | Sections: {r['sections']:2d} | Abstract: {'✓' if r['has_abstract'] else '✗'}")


def main():
    print("🚀 Improved PDF Parser Test")
    print("Testing layout-aware headings and abstract extraction")
    print("=" * 70)

    setup_logging("INFO")

    compare_processing_results()
    compare_with_original()

    print(f"\n🚀 Next Steps:")
    print(f"   1) Inspect files in {PROCESSED_DIR}")
    print(f"   2) Spot-check title/authors on page 1")
    print(f"   3) Tune min_heading_conf/anchor_weight if over/under-detecting headings")


if __name__ == "__main__":
    main()
