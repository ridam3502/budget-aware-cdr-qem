# Paper LaTeX Sources

**Budget-Aware Evaluation and Characterization of Clifford Data Regression Feature Maps for Quantum Error Mitigation**

## Compile

```bash
pdflatex research_paper && bibtex research_paper && pdflatex research_paper && pdflatex research_paper
```

## Contents

- `research_paper.tex` / `research_paper.pdf` — Final manuscript source and compiled PDF
- `generated_numbers.tex` — Auto-generated numeric macros (do not hand-edit)
- `references.bib` / `research_paper.bbl` — Bibliography files
- `images/` — Publication vector figures (PDF)
- `algorithm.sty`, `algorithmicx.sty`, `algpseudocode.sty` — Local style files for deterministic builds
