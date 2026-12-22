# Budget-Aware Evaluation and Characterization of Clifford Data Regression Feature Maps for Quantum Error Mitigation

This repository accompanies the manuscript:

> **Budget-Aware Evaluation and Characterization of Clifford Data Regression Feature Maps for Quantum Error Mitigation**  
> Ridam Sharma and Abhishek Bajpai — Department of Computer Science and Engineering, Rajkiya Engineering College, Kannauj, Uttar Pradesh 209732, India.

All core numerical metrics, tables, and figures in `paper/research_paper.tex` are generated programmatically from verified CSV/JSON/NPY artifacts via `scripts/build_paper_macros.py` (`paper/generated_numbers.tex`) and `scripts/generate_ieee_figures.py`.

---

## Upstream Attribution & License

This work builds on the open-source Clifford Data Regression (CDR) routines of:

- J. Pérez-Guijarro, A. Pagès-Zamora, and J. R. Fonollosa, *"Extension of Clifford Data Regression Methods for Quantum Error Mitigation,"* **IEEE Transactions on Quantum Engineering**, vol. 7, pp. 1–22, 2026, art. no. 3102422, doi: `10.1109/TQE.2026.3677541` ([upstream repository](https://github.com/Jordi-Perez-Guijarro/code_and_data_Extension-of-Clifford-Data-Regression)).

In compliance with the upstream repository, this repository is distributed under the **GNU General Public License v3.0 (GPL-3.0)** (see [`LICENSE`](LICENSE)).

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `01_base_paper/` | Upstream baseline routines (`library_QEM.py`, Pérez-Guijarro et al., IEEE TQE 2026) |
| `02_novel_contribution/experiments/` | Phase 3 equal-budget simulator engine, feature maps, selection arms, and extensions |
| `02_novel_contribution/results/` | Primary `284,400`-row simulator dataset, 30 circuit checkpoints, ablations, and summary CSVs/JSONs |
| `02_novel_contribution/qpu/` | Offline hardware analysis scripts for cached IBM Quantum (`ibm_marrakesh`) bitstrings |
| `02_novel_contribution/qpu/results/` | Cached raw bitstring JSONs for all 6 runtime jobs, sanitized calibration snapshot, and output CSVs |
| `scripts/` | Automated macro generator (`build_paper_macros.py`), figure generator (`generate_ieee_figures.py`), and 9-gate validator (`validate_everything.py`) |
| `tests/` | Unit, integration, QPU cache/transpilation, and manuscript audit tests (`pytest`) |
| `paper/` | Final LaTeX manuscript (`research_paper.tex`, `research_paper.pdf`), generated macros, bibliography, and PDF figures |
| `docs/` | Concise methodology documentation |

---

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

(Or install the same packages into a Conda environment via `pip install -r requirements.txt`.)

---

## Reproducing All Results Offline (No Live QPU Access Required)

All hardware analyses read strictly from cached raw `ibm_marrakesh` bitstring JSONs under `02_novel_contribution/qpu/results/`. No IBM Quantum credentials or live QPU jobs are required to run tests or reproduce every table and figure.

```bash
# 1. Run full automated test suite
pytest -v

# 2. Run the 9-gate scientific validation pipeline
python scripts/validate_everything.py

# 3. Recompute hardware summary CSVs from cached raw ibm_marrakesh JSONs
python 02_novel_contribution/qpu/analyze_existing_qpu_job.py
python 02_novel_contribution/qpu/reanalyze_remaining_qpu_cached.py
python 02_novel_contribution/qpu/analyze_targeted_qpu_checks.py

# 4. (Optional) Recompute simulator statistical summaries & extensions
python 02_novel_contribution/experiments/analyze_phase3_results.py \
  --results_csv 02_novel_contribution/results/phase3_statistical_benchmark/phase3_results.csv \
  --output_dir 02_novel_contribution/results/phase3_statistical_benchmark
python 02_novel_contribution/experiments/compute_r2_r3_r4_updates.py

# 5. Regenerate LaTeX macros and publication vector figures
python scripts/build_paper_macros.py
python scripts/generate_ieee_figures.py

# 6. Compile the manuscript PDF (requires LaTeX / pdflatex + bibtex)
cd paper
pdflatex -interaction=nonstopmode research_paper.tex
bibtex research_paper
pdflatex -interaction=nonstopmode research_paper.tex
pdflatex -interaction=nonstopmode research_paper.tex
cd ..
```

---

## Cached IBM Quantum (`ibm_marrakesh`) Raw Datasets (Table 20)

| Experimental Suite | IBM Job ID | Cached Raw JSON (`02_novel_contribution/qpu/results/`) | Multiplexing |
| :--- | :--- | :--- | :--- |
| Primary Depth-30 ($N=10$) | `dbt835fasvbs73b9e0dg` | `qpu_raw_dbt835fasvbs73b9e0dg.json` | 8-way |
| 21-Gate Boundary QFT ($N=1$) | `dcbpubko36ts73d65lsg` | `qpu_raw_qft_dcbpubko36ts73d65lsg.json` | 12-way |
| High-Budget $B=100\text{k}$ ($N=5$) | `dcbq0lkaia7s73etdgv0` | `qpu_raw_high_budget_dcbq0lkaia7s73etdgv0.json` | 12-way |
| Register Scaling ($n \in \{4,5,6,8\}$) | `dcbpv9saia7s73etdf20` | `qpu_raw_scaling_dcbpv9saia7s73etdf20.json` | Greedy 6-way |
| Interior QFT + $N=5$ Hold-Out | `dcdakp2hqbjc73adnj50` | `qpu_raw_qft_interior_and_ext_dcdakp2hqbjc73adnj50.json` | 12-way |
| Solo vs. 12-Way Mux (Seed 500) | `dcdals4o4aoc73fhb58g` | `qpu_raw_solo_vs_mux_dcdals4o4aoc73fhb58g.json` | Solo / 12-way |

Note: Account identifiers (`instance_id`, `plan_id`) in `qpu_calibration_snapshot.json` are redacted (`"<REDACTED>"`) prior to public release.

---

## Citation

Please cite this repository using [`CITATION.cff`](CITATION.cff) alongside the upstream base paper by Pérez-Guijarro et al. (IEEE TQE, 2026).
