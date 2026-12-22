# Contributing Guidelines

Thank you for your interest in contributing to the **Budget-Aware Clifford Data Regression (CDR)** evaluation framework!

## Development Workflow

1. **Fork & Clone**:
   ```bash
   git clone https://github.com/<your-username>/code_and_data_Extension-of-Clifford-Data-Regression.git
   cd code_and_data_Extension-of-Clifford-Data-Regression
   ```

2. **Environment Setup**:
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate

   pip install -r requirements.txt
   pip install -r requirements-dev.txt   # pytest + pypdf for the audit suite
   ```

3. **Running the Pipeline**:
   Before submitting changes, ensure the entire 14-stage experimental suite passes without errors:
   - Windows: `run.bat`
   - Linux/macOS: `./run.sh`
   - Audit suite: `python -m pytest tests/ -q` (47 tests)

4. **Code Style & Formatting**:
   - Write clean, modular Python conforming to PEP 8 standards.
   - Maintain explicit quantum shot accounting: all training evaluations must conform to $B_m(S, J, N) = S \cdot K_m(J) \cdot N \le B$.

## Adding New Feature Maps or Experiments

When contributing a new feature map or target quantum circuit:
- Define the feature mapping function in `01_base_paper/scripts/library_QEM.py` or as an extended subclass in `02_novel_contribution/experiments/`.
- Specify its quantum circuit multiplier $K_m(J)$.
- Add unit/integration verification tests into `.github/workflows/ci.yml`.

## Submitting Pull Requests
- Provide a clear PR title and description outlining the scientific or implementation rationale.
- Reference related issues or sections of `docs/reports/REPORT.md`.
