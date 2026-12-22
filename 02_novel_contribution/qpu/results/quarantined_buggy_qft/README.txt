QUARANTINED DATA: qpu_qft_benchmark.csv (IBM ibm_marrakesh Job ID: dbt835fasvbs73b9e0dg)

ROOT CAUSE:
`generate_qft_21gate_ops()` in `run_fast_qpu_cdr.py` initialized the 3-qubit QFT state
preparation with `RX(pi/4), RY(pi/3), RZ(pi/5)` instead of `H(0), H(1), H(2)`
(as required for U = F_3 H^{\otimes 3}).

CONSEQUENCE:
Because RX(pi/4) RY(pi/3) RZ(pi/5) |000> followed by F_3 produces an output state whose
exact ZZZ parity expectation is ideal <ZZZ> = 0.000000 (and Clifford replacements also
collapsed around 0.0), the folded regressors yielded artificial 0.0000 +/- 0.0000 MAE.

POLICY:
Do NOT cite or plot `qpu_qft_benchmark.csv` in the manuscript, figures, or presentation.
Use `run_remaining_qpu_benchmarks.py --batch qft --real_qpu` (with assertion
`abs(ideal_zzz - 1.0) < 1e-9` and `len(ops) == 21`) to collect valid QFT hardware data.
