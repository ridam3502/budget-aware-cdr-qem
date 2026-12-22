"""
Plotting script for Phase 3 Confirmatory Equal-Budget CDR Benchmark.
Reads verified metrics from 02_novel_contribution/results/phase3_statistical_benchmark/phase3_summary_metrics.csv
Generates publication-quality figures:
- 02_novel_contribution/figures/figure_phase3_mode_i.png and .pdf
- 02_novel_contribution/figures/figure_phase3_mode_ii.png and .pdf
- 02_novel_contribution/figures/figure_phase3_summary.png and .pdf
"""

import os
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV_PATH = os.path.join(BASE_DIR, '02_novel_contribution', 'results', 'phase3_statistical_benchmark', 'phase3_summary_metrics.csv')
IMG_DIR = os.path.join(BASE_DIR, '02_novel_contribution', 'figures')

os.makedirs(IMG_DIR, exist_ok=True)

# Styling parameters
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 9.5
plt.rcParams['figure.titlesize'] = 14

COLORS = {
    'plain': '#1f77b4',                 # Blue
    'geometric': '#2ca02c',             # Green
    'zne_cnot': '#ff7f0e',              # Orange
    'insertion_basepaper': '#d62728',   # Red
    'plain_matched': '#17becf'          # Cyan
}

LABELS = {
    'plain': 'Plain CDR',
    'geometric': 'Geometric CDR',
    'zne_cnot': 'ZNE-CNOT CDR',
    'insertion_basepaper': '1D Insertion CDR',
    'plain_matched': 'Plain CDR (Matched Target Shots)'
}

MARKERS = {
    'plain': 'o',
    'geometric': 's',
    'zne_cnot': '^',
    'insertion_basepaper': 'D',
    'plain_matched': 'v'
}


def load_metrics(csv_path):
    records = []
    with open(csv_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            records.append({
                'mode': r['mode'],
                'arm': r['arm'],
                'budget': int(r['budget']),
                'method': r['method'],
                'n_evals': int(r['n_evals']),
                'rmse': float(r['rmse']),
                'rmse_ci_lower_95': float(r['rmse_ci_lower_95']),
                'rmse_ci_upper_95': float(r['rmse_ci_upper_95']),
                'mae': float(r['mae']),
                'mae_ci_lower_95': float(r['mae_ci_lower_95']),
                'mae_ci_upper_95': float(r['mae_ci_upper_95']),
            })
    return records


def get_series(records, mode, arm, method):
    sub = [r for r in records if r['mode'] == mode and r['arm'] == arm and r['method'] == method]
    sub.sort(key=lambda x: x['budget'])
    budgets = [r['budget'] for r in sub]
    rmse = [r['rmse'] for r in sub]
    ci_lower = [r['rmse_ci_lower_95'] for r in sub]
    ci_upper = [r['rmse_ci_upper_95'] for r in sub]
    mae = [r['mae'] for r in sub]
    # Asymmetric error bars: [[y - lower], [upper - y]]
    yerr = [
        [y - l for y, l in zip(rmse, ci_lower)],
        [u - y for y, u in zip(rmse, ci_upper)]
    ]
    return budgets, rmse, yerr, mae


def plot_mode_i(records):
    """Plot Mode I (Inclusive Target Shots: Strict Total Shot Ceiling) for Arm C and Arm D."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    methods = ['plain', 'geometric', 'zne_cnot', 'insertion_basepaper']

    # Subplot 1: Arm C (Validation 80/20 Refit)
    for m in methods:
        b, y, yerr, _ = get_series(records, 'mode_i_inclusive', 'arm_C_val_refit', m)
        ax1.errorbar(b, y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m],
                     label=LABELS[m], linewidth=2.0, markersize=7, capsize=4, capthick=1.2, alpha=0.9)
    
    ax1.set_xscale('log')
    ax1.set_xticks([10000, 30000, 100000, 200000])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel('Total Quantum Shot Budget $B$ (Inclusive Target)', fontsize=11)
    ax1.set_ylabel('Target Observable RMSE (Primary Metric)', fontsize=11)
    ax1.set_title('(a) Arm C: Validation 80/20 Selection with Full-Data Refit', fontsize=11)
    ax1.grid(True, which='both', linestyle='--', alpha=0.3)
    ax1.legend(loc='upper right', framealpha=0.9)

    # Subplot 2: Arm D (5-Fold CV Refit)
    for m in methods:
        b, y, yerr, _ = get_series(records, 'mode_i_inclusive', 'arm_D_cv_refit', m)
        ax2.errorbar(b, y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m],
                     label=LABELS[m], linewidth=2.0, markersize=7, capsize=4, capthick=1.2, alpha=0.9)
        
    ax2.set_xscale('log')
    ax2.set_xticks([10000, 30000, 100000, 200000])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel('Total Quantum Shot Budget $B$ (Inclusive Target)', fontsize=11)
    ax2.set_title('(b) Arm D: 5-Fold Cross-Validation with Full-Data Refit', fontsize=11)
    ax2.grid(True, which='both', linestyle='--', alpha=0.3)
    ax2.legend(loc='upper right', framealpha=0.9)

    fig.suptitle('Mode I: Strict Total-Shot Budget Ceiling ($N=30$ Circuits, 30 Seeds, 95% Cluster-Bootstrap CIs)', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'figure_phase3_mode_i.png'), dpi=300)
    plt.savefig(os.path.join(IMG_DIR, 'figure_phase3_mode_i.pdf'))
    plt.close()
    print("Saved figure_phase3_mode_i.png and .pdf")


def plot_mode_ii(records):
    """Plot Mode II (Target-Shot Parity: Calibration-Budget Accounting)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    methods = ['geometric', 'zne_cnot', 'insertion_basepaper']

    # For Mode II Arm C
    for m in methods:
        b, y, yerr, _ = get_series(records, 'mode_ii_parity', 'arm_C_val_refit', m)
        ax1.errorbar(b, y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m],
                     label=LABELS[m], linewidth=2.0, markersize=7, capsize=4, capthick=1.2, alpha=0.9)
    # Also plot Plain matched
    b_pm, y_pm, yerr_pm, _ = get_series(records, 'mode_ii_parity', 'arm_C_val_refit', 'plain_matched_zne_cnot')
    ax1.errorbar(b_pm, y_pm, yerr=yerr_pm, fmt='v--', color=COLORS['plain'],
                 label='Plain CDR (Matched Target Precision)', linewidth=2.2, markersize=7, capsize=4, capthick=1.2, alpha=0.95)

    ax1.set_xscale('log')
    ax1.set_xticks([10000, 30000, 100000, 200000])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel('Calibration Shot Budget $B$ (Target Shots Matched)', fontsize=11)
    ax1.set_ylabel('Target Observable RMSE (Primary Metric)', fontsize=11)
    ax1.set_title('(a) Arm C: Validation 80/20 Refit (Mode II Parity)', fontsize=11)
    ax1.grid(True, which='both', linestyle='--', alpha=0.3)
    ax1.legend(loc='upper right', framealpha=0.9)

    # For Mode II Arm D
    for m in methods:
        b, y, yerr, _ = get_series(records, 'mode_ii_parity', 'arm_D_cv_refit', m)
        ax2.errorbar(b, y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m],
                     label=LABELS[m], linewidth=2.0, markersize=7, capsize=4, capthick=1.2, alpha=0.9)
    b_pm, y_pm, yerr_pm, _ = get_series(records, 'mode_ii_parity', 'arm_D_cv_refit', 'plain_matched_zne_cnot')
    ax2.errorbar(b_pm, y_pm, yerr=yerr_pm, fmt='v--', color=COLORS['plain'],
                 label='Plain CDR (Matched Target Precision)', linewidth=2.2, markersize=7, capsize=4, capthick=1.2, alpha=0.95)

    ax2.set_xscale('log')
    ax2.set_xticks([10000, 30000, 100000, 200000])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel('Calibration Shot Budget $B$ (Target Shots Matched)', fontsize=11)
    ax2.set_title('(b) Arm D: 5-Fold CV Refit (Mode II Parity)', fontsize=11)
    ax2.grid(True, which='both', linestyle='--', alpha=0.3)
    ax2.legend(loc='upper right', framealpha=0.9)

    fig.suptitle(r'Mode II: Calibration-Budget Accounting with Target-Shot Parity ($p_{\mathrm{adj}} < 10^{-4}$ for Plain)', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'figure_phase3_mode_ii.png'), dpi=300)
    plt.savefig(os.path.join(IMG_DIR, 'figure_phase3_mode_ii.pdf'))
    plt.close()
    print("Saved figure_phase3_mode_ii.png and .pdf")


def plot_summary_comparison(records):
    """Side-by-side comparison of Mode I and Mode II under Primary Arm C."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    methods = ['plain', 'geometric', 'zne_cnot', 'insertion_basepaper']

    # Panel 1: Mode I (Strict Total Ceiling)
    for m in methods:
        b, y, yerr, _ = get_series(records, 'mode_i_inclusive', 'arm_C_val_refit', m)
        ax1.errorbar(b, y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m],
                     label=LABELS[m], linewidth=2.0, markersize=7, capsize=4, capthick=1.2, alpha=0.9)
    
    ax1.set_xscale('log')
    ax1.set_xticks([10000, 30000, 100000, 200000])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel(r'Total Quantum Shot Budget $B$ ($B_{\mathrm{total}} \leq B$)', fontsize=11)
    ax1.set_ylabel('Target Observable RMSE (95% Cluster CI)', fontsize=11)
    ax1.set_title('Mode I: Strict Total-Shot Ceiling (Arm C Refit)', fontsize=11)
    ax1.grid(True, which='both', linestyle='--', alpha=0.3)
    ax1.legend(loc='upper right', framealpha=0.9)

    # Panel 2: Mode II (Target Parity)
    for m in ['geometric', 'zne_cnot', 'insertion_basepaper']:
        b, y, yerr, _ = get_series(records, 'mode_ii_parity', 'arm_C_val_refit', m)
        ax2.errorbar(b, y, yerr=yerr, fmt=f"{MARKERS[m]}-", color=COLORS[m],
                     label=LABELS[m], linewidth=2.0, markersize=7, capsize=4, capthick=1.2, alpha=0.9)
    b_pm, y_pm, yerr_pm, _ = get_series(records, 'mode_ii_parity', 'arm_C_val_refit', 'plain_matched_zne_cnot')
    ax2.errorbar(b_pm, y_pm, yerr=yerr_pm, fmt='v--', color=COLORS['plain'],
                 label='Plain CDR (Matched Target Precision)', linewidth=2.2, markersize=7, capsize=4, capthick=1.2, alpha=0.95)

    ax2.set_xscale('log')
    ax2.set_xticks([10000, 30000, 100000, 200000])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel(r'Calibration Shot Budget $B$ ($B_{\mathrm{calib}} \leq B, \mathrm{Total} > B$)', fontsize=11)
    ax2.set_title('Mode II: Calibration Budget + Target Parity (Arm C Refit)', fontsize=11)
    ax2.grid(True, which='both', linestyle='--', alpha=0.3)
    ax2.legend(loc='upper right', framealpha=0.9)

    fig.suptitle('Phase 3 Confirmatory Benchmark: Equal-Budget CDR Feature-Map Comparison ($N=30$ Circuits, 30 Seeds)', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'figure_phase3_summary.png'), dpi=300)
    plt.savefig(os.path.join(IMG_DIR, 'figure_phase3_summary.pdf'))
    plt.close()
    print("Saved figure_phase3_summary.png and .pdf")


if __name__ == '__main__':
    records = load_metrics(CSV_PATH)
    plot_mode_i(records)
    plot_mode_ii(records)
    plot_summary_comparison(records)
    print("All Phase 3 figures successfully generated!")
