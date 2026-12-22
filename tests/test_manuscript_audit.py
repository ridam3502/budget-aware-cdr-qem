"""
Automated Manuscript Audit:
Verifies clean structure and compilation of the final manuscript:
  - paper/research_paper.tex / paper/research_paper.pdf
"""

import os
import re

import pytest
from pypdf import PdfReader


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESEARCH_TEX = os.path.join(ROOT_DIR, "paper", "research_paper.tex")
RESEARCH_LOG = os.path.join(ROOT_DIR, "paper", "research_paper.log")
RESEARCH_PDF = os.path.join(ROOT_DIR, "paper", "research_paper.pdf")
MACROS_TEX = os.path.join(ROOT_DIR, "paper", "generated_numbers.tex")


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _extract_pdf_pages(pdf_path: str):
    reader = PdfReader(pdf_path)
    return [(page.extract_text() or "") for page in reader.pages]


def _extract_pdf_text() -> str:
    return "\n".join(_extract_pdf_pages(RESEARCH_PDF))


class TestManuscriptSourceRules:
    def test_document_classes_and_macros(self):
        res_tex = _read(RESEARCH_TEX)
        assert "\\documentclass[11pt]{article}" in res_tex
        assert "\\pagestyle{plain}" in res_tex
        assert "\\input{generated_numbers}" in res_tex
        assert "IEEEtran" not in res_tex, "Found forbidden IEEEtran branding in research_paper.tex"
        assert "\\IEEEkeywords" not in res_tex, "Found forbidden \\IEEEkeywords in research_paper.tex"
        assert "\\markboth" not in res_tex, "Found forbidden running header \\markboth in research_paper.tex"
        assert os.path.exists(MACROS_TEX)

    def test_abstract_word_count_and_purity(self):
        tex = _read(RESEARCH_TEX)
        m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL)
        assert m is not None, "Missing abstract environment in research_paper.tex"
        abs_raw = m.group(1)
        assert "\\cite{" not in abs_raw, "Abstract must not contain citations"
        assert "\\begin{equation" not in abs_raw, "Abstract must not contain equations"
        pages = _extract_pdf_pages(RESEARCH_PDF)
        p1 = pages[0]
        m_pdf = re.search(r"Abstract[—\-\s]*(.*?)\s*Keywords:", p1, re.DOTALL)
        assert m_pdf is not None, "Could not locate rendered Abstract/Keywords: in research_paper.pdf page 1"
        abs_words = m_pdf.group(1).split()
        assert len(abs_words) <= 200, f"Abstract word count {len(abs_words)} exceeds 200-word limit"


class TestCompiledPDFAudit:
    def test_pdfs_exist(self):
        assert os.path.exists(RESEARCH_PDF), "research_paper.pdf missing"
        assert len(PdfReader(RESEARCH_PDF).pages) >= 8

    def test_zero_latex_errors_and_undefined_refs(self):
        if not os.path.exists(RESEARCH_LOG):
            return
        log = _read(RESEARCH_LOG)
        assert "\n! " not in log, "LaTeX error ('! ') found in research_paper.log"
        assert re.search(r"Citation .* undefined", log) is None, "Undefined citation in research_paper.log"
        assert re.search(r"Reference .* undefined", log) is None, "Undefined reference in research_paper.log"
        assert "Undefined control sequence" not in log, "Undefined control sequence in research_paper.log"
        assert "There were undefined references" not in log, "Undefined references warning in research_paper.log"
        overfulls = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)]
        severe = [w for w in overfulls if w > 5.0]
        assert not severe, f"Overfull \\hbox warnings > 5.0 pt found in research_paper.log: {severe}"

    def test_zero_float_leakage_past_section_v(self):
        label = "research_paper.pdf"
        pages = _extract_pdf_pages(RESEARCH_PDF)
        lim_kw, conc_kw, app_kw, ref_kw = ("6 Limitations", "7 Conclusions", "A Supplementary", "References")
        lim_pages = [i for i, txt in enumerate(pages) if lim_kw in txt]
        conc_pages = [i for i, txt in enumerate(pages) if conc_kw in txt]
        app_pages = [i for i, txt in enumerate(pages) if app_kw in txt]
        ref_pages = [i for i, txt in enumerate(pages) if ref_kw in txt]
        assert lim_pages, f"Missing {lim_kw} in {label}"
        assert conc_pages, f"Missing {conc_kw} in {label}"
        assert app_pages, f"Missing {app_kw} in {label}"
        assert ref_pages, f"Missing {ref_kw} in {label}"
        lim_start, conc_start, app_start, ref_start = (
            lim_pages[0], conc_pages[0], app_pages[0], ref_pages[0]
        )
        assert lim_start <= conc_start <= app_start <= ref_start

        float_pat = re.compile(r"^\s*(?:Table|TABLE|Figure|Fig\.)\s+(?:\d+|[IVXLCDM]+)[:.]", re.MULTILINE)
        for i in range(lim_start, app_start):
            m = float_pat.search(pages[i])
            assert m is None, f"Float caption {m.group(0)!r} leaked onto Limitations/Conclusions page {i + 1} ({label})"

        app_heading_pos = pages[app_start].index(app_kw)
        for m in float_pat.finditer(pages[app_start]):
            assert m.start() > app_heading_pos, (
                f"Float caption {m.group(0)!r} appeared above Appendix A on page {app_start + 1} ({label})"
            )

        for i in range(ref_start + 1, len(pages)):
            m = float_pat.search(pages[i])
            assert m is None, f"Float caption {m.group(0)!r} leaked into References page {i + 1} ({label})"

    def test_extracted_pdf_text_clean(self):
        txt = _extract_pdf_text()
        label = "research_paper.pdf"
        assert "[?]" not in txt, f"Found '[?]' in {label}"
        assert "??" not in txt, f"Found '??' in {label}"
        for bad in [
            "1.0677",
            "to 0.1327",
            "monotonic error control",
            "hardware scaling remains future work",
            "QPU runs staged",
            "Base Paper Reference [ ]",
            "Base Paper Reference []",
            "Mitigatior",
            "Roll No.",
            "Supervisor:",
            "Figure 4 in",
            "TODO",
        ]:
            assert bad not in txt, f"Forbidden regression string '{bad}' found in {label}"
