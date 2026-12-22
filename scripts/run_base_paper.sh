#!/usr/bin/env bash
# ==============================================================================
# Base Paper Runner: Fixed-S Protocol Baseline Replication
# Reference: Perez-Guijarro et al., IEEE TQE 2026
# ==============================================================================

set -e

echo "================================================================================"
echo "Running Section 1: Base Paper Implementation & Baseline Replication"
echo "Date: $(date)"
echo "================================================================================"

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
echo "Running Base-Paper Fixed S=120 Baseline Replication..."
$PYTHON 02_novel_contribution/experiments/basepaper_baseline.py

echo ""
echo "================================================================================"
echo "BASE PAPER BASELINE REPLICATION COMPLETED SUCCESSFULLY!"
echo "Results saved in: 02_novel_contribution/results/exp07_basepaper_baseline/"
echo "================================================================================"
