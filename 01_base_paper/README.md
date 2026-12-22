# SECTION 1: BASE PAPER IMPLEMENTATION

> **Reference Paper:**  
> Jordi Pérez-Guijarro, Alba Pagès-Zamora, and Javier R. Fonollosa  
> *"Extension of Clifford Data Regression Methods for Quantum Error Mitigation"*  
> **IEEE Transactions on Quantum Engineering (IEEE TQE)**, vol. 7, 2026. (arXiv:2411.16653)

---

## 1. Overview & Theoretical Foundations

Clifford Data Regression (CDR) is a supervised quantum error mitigation (QEM) technique tailored for Noisy Intermediate-Scale Quantum (NISQ) processors. It exploits the **Gottesman-Knill theorem**, which states that any quantum circuit composed exclusively of Clifford group gates ($H, S, \text{CNOT}$) can be simulated on a classical computer in polynomial time $\mathcal{O}(n^2)$.

### The CDR Workflow
1. **Target Circuit:** A near-Clifford quantum circuit consisting of $N_g$ gates with $t$ non-Clifford rotations (e.g., $R_z(\theta)$ or $T$ gates).
2. **Clifford Training Set Generation:** The $t$ non-Clifford gates are replaced with random single-qubit Clifford generators chosen from $\{I, X, Y, Z, H, S\}$. This generates $S$ classically simulable Clifford training circuits.
3. **Dual Execution:**
   - **Classical Simulation:** Ideal expectation values $y_{\text{ideal}, i} = \text{Tr}(O \rho_{\text{ideal}, i})$ are computed exactly on a classical machine.
   - **Noisy Quantum Execution:** The same circuits are executed on the noisy quantum processor or density-matrix simulator to yield noisy feature vectors $\mathbf{x}_i = \mathbf{f}(\rho_{\text{noisy}, i})$.
4. **Ridge Regression:** A linear post-processing ansatz is fitted using regularized least-squares:
   $$\mathbf{w} = \left(X^T X + \lambda I\right)^{-1} X^T \mathbf{y}_{\text{ideal}}$$
5. **Inference / Mitigation:** The unmitigated target circuit is executed to extract its feature vector $\mathbf{f}(\rho_{\text{target}})$, and the mitigated expectation value is computed as:
   $$\hat{O}_{\text{mitigated}} = \mathbf{w}^T \mathbf{f}(\rho_{\text{target}})$$

---

## 2. Feature Maps Evaluated from the Base Paper

The base paper evaluates and introduces extensions to the feature map vector $\mathbf{f}(\rho)$:

| Feature Map | Paper Attribution | Description | Quantum Circuits per Sample ($K_m$) |
|:---|:---|:---|:---:|
| **Plain CDR** (Feature 0) | Czarnik et al. (2021) | Linear ansatz: $\mathbf{f}(\rho) = [1, \text{Tr}(O\rho)]^T$. Classical bias costs 0 quantum runs. | **$K = 1$** |
| **ZNE-CNOT CDR** (Feature 1) | Lowe et al. (2021) / Pérez-Guijarro et al. | Digital gate folding on CNOT gates: $\text{CNOT} \to \text{CNOT}(\text{CNOT}^\dagger \text{CNOT})^j$. | **$K = J$** |
| **Geometric CDR** (Feature 4) | Pérez-Guijarro et al. (New) | Unitary circuit powers: $\text{Tr}(O(U^k)^\dagger \rho U^k)$ capturing state contraction. | **$K = J$** |
| **Insertion-ZNE CDR** (Feature 5) | Pérez-Guijarro et al. (New) | Parameterized single-qubit rotation $R(\theta)$ at circuit midpoint followed by CNOT folding. Evaluated at $J_1=1, \theta=0.1$. | **$K = J$** |

---

## 3. Directory Layout (`01_base_paper/`)

```
01_base_paper/
├── scripts/                         # Base-paper Python codebase
│   ├── library_QEM.py               # Core quantum simulation engine (PennyLane default.mixed)
│   ├── script_figure_1.py           # Base paper Figure 1: Regularization parameter sweep
│   ├── script_figure_2_3a.py        # Base paper Figures 2 & 3a: Fixed S=120 baseline reference
│   ├── script_figure_3b_plot.py     # Base paper Figure 3b plotting routine
│   ├── script_figure_5a.py          # Base paper Figure 5a: 3-qubit QFT circuit generator (21 gates)
│   ├── script_figure_5b_plot.py     # Base paper Figure 5b QFT plotting routine
│   └── scritp_figure_5b.py          # Base paper Figure 5b evaluation script
├── data/                            # Original base-paper datasets (.spydata / historical files)
│   ├── Figure1/                     # Historical Figure 1 data
│   ├── Figure2_and_3a/              # Historical Figures 2 & 3a data
│   ├── Figure3b/                    # Historical Figure 3b data (17 non-empty .spydata files)
│   ├── Figure5a/                    # Historical Figure 5a data (2 non-empty .spydata files)
│   └── Figure5b/                    # Historical Figure 5b data (18 non-empty .spydata files)
└── README.md                        # This architecture and method guide
```

---

## 4. Key Functions in `library_QEM.py`

- `qml.device("default.mixed", wires=n, shots=N)`: Open-system density matrix quantum simulator.
- `generate_clifford(circuit)`: Randomly replaces non-Clifford rotations with single-qubit Clifford gates.
- `circuit_noisy(circuit, dev, p_CNOT, type_of_noise)`: Executes circuits under physical open-system decoherence:
  - `type_of_noise = 1`: Single-qubit Depolarizing channel.
  - `type_of_noise = 2`: Single-qubit Amplitude Damping channel ($T_1$ relaxation).
  - `type_of_noise = 3`: Single-qubit Phase Damping channel ($T_2$ pure dephasing).
  - `type_of_noise = 4`: $n$-qubit Collective Depolarizing channel ($4^n=64$ Kraus operators).
- `feature_vector_VANILLA`: Constructs the 2-element Plain CDR feature vector ($[1, \text{Tr}(O\rho)]$).
- `feature_vector_ZNE_CNOT`: Constructs the $(J+1)$-element CNOT folding feature vector.
- `feature_vector_geometric`: Constructs the $(J+1)$-element unitary powers feature vector.
- `feature_vector_ZNE_insertion`: Constructs the $(J_1 \cdot J_2 + 1)$-element midpoint insertion feature vector.
- `compute_weigths_shared_training_with_custom_regu`: Closed-form regularized least-squares Ridge solver.

---

## 5. Scope & Status of Base Paper Replication

### What is Verified & Complete:
1. **Algorithm Fidelity:** All four evaluated feature maps run directly through `library_QEM.py`.
2. **Fixed-$S=120$ Baseline Replication:** Evaluated in `02_novel_contribution/experiments/basepaper_baseline.py` (`exp07`). Replicates the base paper's qualitative curve: Geometric CDR achieves its lowest error ($0.0227$) at $J=1$, and error degrades as $J \to 15$ due to matrix ill-conditioning.
3. **Algorithmic Circuit:** The structured 3-qubit, 21-gate QFT circuit generator from Section 5.1 of the base paper is implemented and evaluated.

### Explicit Scope Boundaries:
- **Standalone Insertion (no folding):** Exists in the library as an edge case, but was not evaluated in prior literature sweeps.
- **Generalized $J_1 \times J_2$ Grids ($J_1 > 1$):** Library supports arbitrary grids; experiments fix $J_1=1, \theta=0.1$.
- **Alternate ZNE Folding (`feature_vector_ZNE_CNOT_`):** Present in the library but unused by experiment scripts.
- **Direct Numerical Parity against Historical `.spydata`:** The `Figure1/` and `Figure2_and_3a/` directories contain 2-byte placeholders; valid `.spydata` in Figures 3b and 5 were unparsed (Spyder HDF5 format). Baseline trends are replicated via fresh simulation.

---

## 6. How to Run the Base Paper Baseline

To execute the replicated base paper baseline (fixed $S=120$ protocol across $J \in [1, 15]$):

- **Windows:**
  ```cmd
  run_base_paper.bat
  ```
- **Linux / macOS:**
  ```bash
  chmod +x run_base_paper.sh
  ./run_base_paper.sh
  ```
Results are saved to: `02_novel_contribution/results/exp07_basepaper_baseline/`.
