# SECTION 2: NOVEL RESEARCH CONTRIBUTION

> **Research Framework:** Equal Quantum Shot Budget Protocol for Clifford Data Regression  
> **Scientific Target:** Resolving the Unaccounted Resource Disparity in NISQ Error Mitigation  
> **Full Technical Report:** [`docs/reports/REPORT.md`](../docs/reports/REPORT.md)  
> **Architecture Manuscript:** [`docs/reports/PROJECT.md`](../docs/reports/PROJECT.md)

---

## 1. Scientific Motivation: The Unaccounted Resource Disparity

Prior CDR benchmarking literature (*Pérez-Guijarro et al.*, IEEE TQE 2026) evaluated feature maps under a **fixed sample-size protocol** ($S=120$ training circuits):
- Plain CDR executes **1 quantum circuit configuration** per training sample ($K_{\text{plain}}=1$). At $S=120, N=1000$, it consumes **$120,000$ shots**.
- Multi-scale folded feature maps (ZNE-CNOT, Geometric, Insertion-ZNE) execute **$J$ quantum circuit configurations** per training sample ($K_{\text{folded}}=J$). At $J=15, S=120, N=1000$, they silently consume **$1,800,000$ shots**.

Holding $S=120$ constant implicitly awarded folded feature maps a **15-fold larger quantum shot budget**! Under that unequal allocation, the base paper concluded that Geometric CDR offered negligible practical advantage over Plain CDR.

---

## 2. Our Novel Contribution: The Equal Shot Budget Framework

We formalize an exact, method-specific training/calibration quantum shot budget model:
$$B_m(S, J, N) = S \cdot K_m(J) \cdot N \le B$$

Where:
- $N = 1000$ measurement shots per circuit.
- $K_{\text{plain}} = 1$ (feature index 0 is a classical scalar bias requiring 0 quantum runs).
- $K_{\text{folded}}(J) = J$ (evaluates $J$ noise configurations per Clifford sample).
- *Boundary:* $B_m$ bounds training/calibration shots; target-circuit inference shots ($1 \times N$ Plain, $J \times N$ folded) are documented outside $B_m$.

### Feasible Configuration Frontier
Under total budget constraint $B$:
$$S_{\text{plain}}(B) = \left\lfloor \frac{B}{1 \cdot N} \right\rfloor, \qquad S_{\text{folded}}(B, J) = \left\lfloor \frac{B}{J \cdot N} \right\rfloor$$

This exposes the fundamental **Bias-Variance Trade-Off**:
- **Ansatz Expressivity:** Higher $J$ allows the linear model to represent non-linear state contraction and noise scaling.
- **Sample Variance:** Higher $S$ suppresses the empirical parameter estimation variance $\mathbf{w} = (X^T X + \lambda I)^{-1} X^T \mathbf{y}_{\text{ideal}}$.

---

## 3. Directory Layout (`02_novel_contribution/`)

```
02_novel_contribution/
├── experiments/                     # Modular Python experimental suite (Stages 1–14)
│   ├── budget_experiments.py        # Stage 1: Mathematical budget engine & foundation sweep
│   ├── experiment_2_noise_levels.py # Stage 2: Gate error sweeps (p in {0.01, 0.05, 0.1}, 5 seeds)
│   ├── experiment_2b_dense_noise.py # Stage 3: Multi-decade dense noise sweep (p in {0.001, 0.005, 0.2})
│   ├── experiment_3_noise_types.py  # Stage 4: Decoherence channels (Depolarizing, Amp, Phase Damping)
│   ├── experiment_4_validation_selector.py # Stage 5: 80/20 train/validation selector vs. Oracle
│   ├── validation_split_sensitivity.py     # Stage 6: Partition sensitivity (70/30, 80/20, 90/10)
│   ├── experiment_5_crossover_analysis.py  # Stage 7: Empirical crossover budget B* analysis
│   ├── basepaper_baseline.py        # Stage 8: Replicates base-paper fixed S=120 baseline
│   ├── multi_circuit_experiment.py  # Stage 9: Generalization across 5 diverse target circuits
│   ├── n_scaling_experiment.py      # Stage 10: Qubit register scaling (n = 3, 4, 5 qubits)
│   ├── qft_budget_experiment.py     # Stage 11: Structured 3-qubit QFT algorithm benchmark
│   ├── statistical_analysis.py      # Stage 12: Wilcoxon signed-rank + Holm-Bonferroni correction
│   ├── plot_final_figures.py        # Stage 13: Publication-ready figures generator (Figures A–H)
│   ├── generate_report.py           # Stage 14: Comprehensive technical report synthesizer
│   └── path_utils.py                # Centralized cross-section path resolution engine
├── qpu/                             # IBM Quantum hardware scripts, preflight checks, and raw results
├── results/                         # Structured numpy datasets (.npy) per experiment
│   ├── exp01_budget_sweep/          # Foundation sweep data
│   ├── exp02_noise_levels/          # Gate error sweeps data
│   ├── exp03_noise_types/           # Noise channels data
│   ├── exp04_validation_selector/   # Validation selector data
│   ├── exp05_split_sensitivity/     # Split sensitivity data
│   ├── exp06_crossover_analysis/    # Crossover B* data
│   ├── exp07_basepaper_baseline/    # Base-paper baseline data
│   ├── exp08_multi_circuit/         # 5 target circuits data
│   ├── exp09_system_scaling/        # Qubit register scaling data (n=3,4,5 across 5 seeds, corrected model)
│   └── exp10_qft_benchmark/         # Algorithmic QFT benchmark data
├── figures/                         # Publication-quality figures (300 DPI PNG & vector PDF)
│   ├── figure_A.png / .pdf          # Main budget sweep vs. baseline
│   ├── figure_B.png / .pdf          # 2x2 multi-panel noise grid
│   ├── figure_C.png / .pdf          # Crossover budget B* scaling
│   ├── figure_D.png / .pdf          # Practical validation selector gap
│   ├── figure_E_multi_circuit.png / .pdf # Multi-circuit generalization
│   ├── figure_F_split_sensitivity.png / .pdf # Split ratio sensitivity
│   ├── figure_G_n_scaling.png / .pdf# Register width scaling (n=3,4,5 across 5 seeds)
│   └── figure_H_qft.png / .pdf      # Structured QFT benchmark
├── statistics/                      # Hypothesis testing outcomes
│   ├── stats_results.txt            # Wilcoxon + Holm-Bonferroni test logs
│   └── stats_table.csv              # Machine-readable statistical test table
└── README.md                        # This novel contribution guide
```

---

## 4. Summary of Empirical Discoveries

1. **Low-Budget Supremacy of Folded Maps ($B \le 30,000$ shots, Oracle Frontier):**  
   At low budgets, multi-scale folded maps significantly outperform Plain CDR (e.g., at $B=10\text{k}$: ZNE-CNOT achieves MAE $0.0118$ vs. Plain CDR $0.0625$ — a **5.3× lower error**; descriptive, Holm n.s.). This disproves the base paper's claim that Geometric/ZNE feature maps provide no practical advantage.
2. **High-Budget Robustness of Plain CDR (Validation Regime):**  
   Under practical validation selection, Plain CDR dominates at higher budgets ($B \ge 100,000$) because it allocates all shots into more Clifford samples ($S = \lfloor B/N \rfloor$), effectively suppressing regression variance without starving the training partition.
3. **The Validation Tax:**  
   Reserving quantum shots for validation starves folded maps in resource-limited regimes. One-sided Wilcoxon $p = 0.0312$ confirms a statistically significant validation penalty for folded maps when $S \le 10$.
4. **Algorithmic Circuit Generalization (Simulated QFT Benchmark):**  
   On a decomposed 21-gate 3-qubit QFT circuit ($p_{\text{CNOT}}=0.1, 5$ seeds), unmitigated error ($0.8140$) is reduced by **98.66%** to $0.0109 \pm 0.0149$ via ZNE-CNOT under equal shot budget.

---

## 5. How to Run the Novel Suite

From the repository root, use the master pipeline script:

- **Windows:** `run.bat`
- **Linux / macOS:** `./run.sh`

This executes all 14 stages in fast verification mode against cached checkpoints in `02_novel_contribution/results/`. To recompute from scratch, rename that results directory first (see [docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md)).
