#!/usr/bin/env bash
# ==============================================================================
# Master Execution Pipeline for Budget-Aware Clifford Data Regression (CDR)
# Reference: Perez-Guijarro et al., IEEE TQE 2026
# Evaluates CDR feature maps under an equal quantum execution budget:
#   B_m(S, J, N) = S * K_m(J) * N  (K_plain = 1, K_folded = J)
# ==============================================================================

set -e  # Exit on error

echo "================================================================================"
echo "Starting Budget-Aware CDR Full Experimental Suite"
echo "Date: $(date)"
echo "================================================================================"

# Python executable resolution (check virtualenv first)
if [ -d "venv/Scripts" ]; then
    PYTHON="./venv/Scripts/python"
elif [ -d "venv/bin" ]; then
    PYTHON="./venv/bin/python"
else
    PYTHON="python"
fi

echo "Using Python executable: $PYTHON"
$PYTHON --version

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 1/14] Foundation Budget Sweep (B in [10k, 50k, 100k])"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/budget_experiments.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 2/14] Noise Level Sweep across 5 Seeds (p_CNOT in [0.01, 0.05, 0.1])"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/experiment_2_noise_levels.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 3/14] Extended Denser Noise Sweep (p_CNOT in [0.001, 0.005, 0.2])"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/experiment_2b_dense_noise.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 4/14] Noise Channel Sweep (Depolarizing, Amp Damping, Phase Damping)"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/experiment_3_noise_types.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 5/14] Practical Validation Selector vs Oracle (80/20 Train/Val Split)"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/experiment_4_validation_selector.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 6/14] Validation Split Sensitivity (70/30, 80/20, 90/10 Splits)"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/validation_split_sensitivity.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 7/14] Crossover Budget B* Analysis & Empirical Scaling"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/experiment_5_crossover_analysis.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 8/14] Base-Paper Baseline Replication (Fixed S = 120, Varying J)"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/basepaper_baseline.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 9/14] Multi-Circuit Generalization (5 Distinct Target Circuits)"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/multi_circuit_experiment.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 10/14] System Size Scaling (n = 3, 4, 5 Qubits)"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/n_scaling_experiment.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 11/14] QFT Algorithm Benchmark (Structured 3-Qubit Circuit, 21 Gates)"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/qft_budget_experiment.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 12/14] Formal Statistical Analysis (Hypothesis Tests, 95% CIs, Cohen's d)"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/statistical_analysis.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 13/14] Publication-Quality Figures Generation (Figures A-H, PNG and PDF)"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/plot_final_figures.py

echo ""
echo "--------------------------------------------------------------------------------"
echo "[Stage 14/14] Academic Report Synthesis (docs/reports/REPORT.md)"
echo "--------------------------------------------------------------------------------"
$PYTHON 02_novel_contribution/experiments/generate_report.py

echo ""
echo "================================================================================"
echo "ALL EXPERIMENTAL WORKFLOWS COMPLETED SUCCESSFULLY!"
echo "Organized Artifacts:"
echo "  - Experiment Results: 02_novel_contribution/results/exp01_... through exp10_..."
echo "  - Publication Figures: 02_novel_contribution/figures/ (Figures A-H in PNG and PDF)"
echo "  - Statistical Analysis: 02_novel_contribution/statistics/ (stats_results.txt, stats_table.csv)"
echo "  - Final Research Report: docs/reports/REPORT.md"
echo "Finished: $(date)"
echo "================================================================================"
