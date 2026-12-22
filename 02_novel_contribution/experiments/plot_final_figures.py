"""
Task 6: Publication-Quality Final Figures Generator
Generates:
- Figure A: Budget sweep at p=0.1, all 4 maps (main result) + base paper S=120 comparison
- Figure B: 2x2 grid — budget sweeps across noise levels and noise types
- Figure C: Crossover budget B* vs noise level and noise type
- Figure D: Validation selector gap vs budget
Saves each as both high-resolution .png and vector .pdf.
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from path_utils import resolve_path, get_figures_dir
except ImportError:
    from experiments.path_utils import resolve_path, get_figures_dir

FIG_DIR = get_figures_dir()

def save_fig(name, **kwargs):
    out = os.path.join(FIG_DIR, name)
    plt.savefig(out, **kwargs)
    return out

# Styling parameters for publication quality
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

COLORS = {
    'plain': '#1f77b4',        # Blue
    'geometric': '#2ca02c',    # Green
    'zne_cnot': '#ff7f0e',     # Orange
    'insertion_zne': '#d62728' # Red
}

LABELS = {
    'plain': 'Plain CDR',
    'geometric': 'Geometric CDR',
    'zne_cnot': 'ZNE-CNOT CDR',
    'insertion_zne': 'Insertion-ZNE CDR'
}

MARKERS = {
    'plain': 'o',
    'geometric': 's',
    'zne_cnot': '^',
    'insertion_zne': 'D'
}


def plot_figure_A(noise_data):
    """Figure A: Main budget sweep at p=0.1, all 4 maps."""
    print("Generating Figure A: Main budget sweep at p=0.1...")
    p = 0.1
    if p not in noise_data['p_CNOT_results']:
        p = list(noise_data['p_CNOT_results'].keys())[-1]
        
    res = noise_data['p_CNOT_results'][p]
    budgets = noise_data['budgets']
    maps = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    
    fig, ax = plt.subplots(figsize=(8, 5.5))
    
    for m in maps:
        mean_y = [res['mean'][B][m] for B in budgets]
        std_y = [res['std'][B][m] for B in budgets]
        ax.errorbar(budgets, mean_y, yerr=std_y, fmt=f"{MARKERS[m]}-",
                    color=COLORS[m], label=f"{LABELS[m]} (Equal Budget)",
                    linewidth=2.2, markersize=6, capsize=4, alpha=0.95)
        # Base paper S=120 baseline
        bp_val = res['base_paper_mean'][m]
        ax.axhline(bp_val, color=COLORS[m], linestyle='--', alpha=0.45,
                   label=f"{LABELS[m]} (Base Paper $S=120$: {bp_val:.4f})")
        
    ax.set_xscale('log')
    ax.set_xlabel(r'Equal Quantum Shot Budget $B_{\mathrm{shots}} = S \cdot K_m(J) \cdot N$', fontsize=12)
    ax.set_ylabel('Mean Absolute Error (Target Circuit)', fontsize=12)
    ax.set_title(f'Figure A: CDR Feature Map Accuracy vs. Shot Budget ($p_{{CNOT}}={p}$)', fontsize=13)
    ax.grid(True, which='both', linestyle='--', alpha=0.3)
    ax.legend(loc='upper right', framealpha=0.92, fontsize=8.5, ncol=1)
    
    plt.tight_layout()
    save_fig('figure_A.png', dpi=300)
    save_fig('figure_A.pdf')
    plt.close()
    print("  Saved figure_A.png/pdf")


def plot_figure_B(noise_data, type_data=None):
    """Figure B: 2x2 grid of budget sweeps across noise levels and noise types."""
    print("Generating Figure B: 2x2 Grid of budget sweeps...")
    budgets = noise_data['budgets']
    maps = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    p_levels = noise_data['noise_levels']
    
    # Subplot (0, 0): p = 0.01
    p0 = p_levels[0]
    ax0 = axes[0, 0]
    res0 = noise_data['p_CNOT_results'][p0]
    for m in maps:
        ax0.errorbar(budgets, [res0['mean'][B][m] for B in budgets],
                     yerr=[res0['std'][B][m] for B in budgets],
                     fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m],
                     linewidth=1.8, markersize=5, capsize=3)
    ax0.set_xscale('log')
    ax0.set_ylabel('Loss (MAE)', fontsize=11)
    ax0.set_title(f'(a) Low Noise ($p_{{CNOT}}={p0}$)', fontsize=12)
    ax0.grid(True, linestyle='--', alpha=0.3)
    ax0.legend(fontsize=9, loc='upper right')
    
    # Subplot (0, 1): p = 0.05
    p1 = p_levels[1]
    ax1 = axes[0, 1]
    res1 = noise_data['p_CNOT_results'][p1]
    for m in maps:
        ax1.errorbar(budgets, [res1['mean'][B][m] for B in budgets],
                     yerr=[res1['std'][B][m] for B in budgets],
                     fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m],
                     linewidth=1.8, markersize=5, capsize=3)
    ax1.set_xscale('log')
    ax1.set_title(f'(b) Moderate Noise ($p_{{CNOT}}={p1}$)', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.legend(fontsize=9, loc='upper right')
    
    # Subplot (1, 0): p = 0.10
    p2 = p_levels[2] if len(p_levels) > 2 else p_levels[-1]
    ax2 = axes[1, 0]
    res2 = noise_data['p_CNOT_results'][p2]
    for m in maps:
        ax2.errorbar(budgets, [res2['mean'][B][m] for B in budgets],
                     yerr=[res2['std'][B][m] for B in budgets],
                     fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m],
                     linewidth=1.8, markersize=5, capsize=3)
    ax2.set_xscale('log')
    ax2.set_xlabel(r'Shot Budget $B_{\mathrm{shots}}$', fontsize=11)
    ax2.set_ylabel('Loss (MAE)', fontsize=11)
    ax2.set_title(f'(c) Standard Noise ($p_{{CNOT}}={p2}$)', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.legend(fontsize=9, loc='upper right')
    
    # Subplot (1, 1): Noise Type Comparison or Type 2 Amplitude Damping
    ax3 = axes[1, 1]
    if type_data and 'type_results' in type_data and 2 in type_data['type_results']:
        res_t2 = type_data['type_results'][2]
        for m in maps:
            ax3.errorbar(budgets, [res_t2['mean'][B][m] for B in budgets],
                         yerr=[res_t2['std'][B][m] for B in budgets],
                         fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m],
                         linewidth=1.8, markersize=5, capsize=3)
        ax3.set_title('(d) Amplitude Damping ($p_{CNOT}=0.1$)', fontsize=12)
    else:
        # Fallback comparison plot across budgets
        winner_counts = {m: 0 for m in maps}
        for p in p_levels:
            for B in budgets:
                w = min(maps, key=lambda m: noise_data['p_CNOT_results'][p]['mean'][B][m])
                winner_counts[w] += 1
        bars = ax3.bar([LABELS[m] for m in maps], [winner_counts[m] for m in maps],
                       color=[COLORS[m] for m in maps], alpha=0.85, edgecolor='black')
        ax3.set_ylabel('Number of Budget Regimes Won', fontsize=11)
        ax3.set_title('(d) Overall Regime Superiority Summary', fontsize=12)
        ax3.tick_params(axis='x', rotation=15)
        
    ax3.set_xscale('log')
    ax3.set_xlabel(r'Shot Budget $B_{\mathrm{shots}}$', fontsize=11)
    ax3.grid(True, linestyle='--', alpha=0.3)
    if type_data and 'type_results' in type_data and 2 in type_data['type_results']:
        ax3.legend(fontsize=9, loc='upper right')
        
    fig.suptitle('Figure B: Shot Budget-Aware CDR Evaluation Across Noise Regimes (5 Seeds Mean ± Std)', fontsize=14, y=0.99)
    plt.tight_layout()
    save_fig('figure_B.png', dpi=300)
    save_fig('figure_B.pdf')
    plt.close()
    print("  Saved figure_B.png/pdf")


def plot_figure_C(crossover_data):
    """Figure C: Crossover budget B* vs noise level and noise type."""
    print("Generating Figure C: Crossover budget scaling...")
    noise_lvl_data = crossover_data.get('noise_levels', {})
    noise_type_data = crossover_data.get('noise_types', {})
    
    has_types = bool(noise_type_data)
    fig, axes = plt.subplots(1, 2 if has_types else 1, figsize=(12 if has_types else 6.5, 5))
    if not has_types:
        ax1 = axes
    else:
        ax1, ax2 = axes
        
    # Subplot 1: B* vs p_CNOT
    p_vals = sorted(noise_lvl_data.keys())
    b_means = [noise_lvl_data[p]['mean'] for p in p_vals]
    b_stds = [noise_lvl_data[p]['std'] for p in p_vals]
    
    ax1.errorbar(p_vals, b_means, yerr=b_stds, fmt='o-', color='#1f77b4',
                 linewidth=2.2, markersize=7, capsize=5, ecolor='#1f77b4', alpha=0.9)
    ax1.set_xlabel('Two-Qubit Error Rate $p_{CNOT}$', fontsize=12)
    ax1.set_ylabel('Crossover Budget $B^*$ (shots)', fontsize=12)
    ax1.set_title('Figure C1: Crossover Budget $B^*$ vs. Gate Error', fontsize=12.5)
    ax1.grid(True, linestyle='--', alpha=0.3)
    
    # Subplot 2: B* across Noise Types
    if has_types:
        types_sorted = sorted(noise_type_data.keys())
        labels = [noise_type_data[nt]['label'].replace('1-qubit ', '').replace('n-qubit ', 'n-qubit\n') for nt in types_sorted]
        t_means = [noise_type_data[nt]['mean'] for nt in types_sorted]
        t_stds = [noise_type_data[nt]['std'] for nt in types_sorted]
        
        ax2.bar(labels, t_means, yerr=t_stds, color='#2ca02c', alpha=0.85, capsize=5, edgecolor='black', width=0.55)
        ax2.set_xlabel('Noise Channel Type', fontsize=12)
        ax2.set_ylabel('Crossover Budget $B^*$ (shots)', fontsize=12)
        ax2.set_title('Figure C2: Crossover Budget $B^*$ by Noise Channel', fontsize=12.5)
        ax2.grid(True, linestyle='--', alpha=0.3, axis='y')
        
    plt.tight_layout()
    save_fig('figure_C.png', dpi=300)
    save_fig('figure_C.pdf')
    plt.close()
    print("  Saved figure_C.png/pdf")


def plot_figure_D(selector_data):
    """Figure D: Validation selector gap vs budget."""
    print("Generating Figure D: Validation selector gap vs budget...")
    agg = selector_data['aggregated']
    budgets = agg['budgets']
    maps = agg['map_names']
    
    fig, ax = plt.subplots(figsize=(8, 5.5))
    
    for m in maps:
        gap_mean = agg['metrics'][m]['gap_mean']
        gap_std = agg['metrics'][m]['gap_std']
        ax.errorbar(budgets, gap_mean, yerr=gap_std, fmt=f"{MARKERS[m]}-",
                    color=COLORS[m], label=f"{LABELS[m]} Gap",
                    linewidth=2.0, markersize=6, capsize=4, alpha=0.9)
        
    ax.axhline(0, color='black', linestyle=':', linewidth=1.5, label='Zero Gap (Oracle Perfection)')
    ax.set_xscale('log')
    ax.set_xlabel(r'Shot Budget $B_{\mathrm{shots}} = S \cdot K_m(J) \cdot N$', fontsize=12)
    ax.set_ylabel('Selector Gap: Oracle Loss - Val-Selected Loss', fontsize=12)
    ax.set_title('Figure D: Practical Validation Selector Gap vs. Shot Budget', fontsize=13)
    ax.grid(True, which='both', linestyle='--', alpha=0.3)
    ax.legend(loc='lower right', framealpha=0.92, fontsize=9.5)
    
    plt.tight_layout()
    save_fig('figure_D.png', dpi=300)
    save_fig('figure_D.pdf')
    plt.close()
    print("  Saved figure_D.png/pdf")


def plot_figure_E_multi_circuit(multi_circuit_data):
    """Figure E: Multi-circuit generalization across 5 distinct target circuits."""
    print("Generating Figure E: Multi-circuit generalization...")
    circuits = multi_circuit_data['circuits']
    macro_mean = multi_circuit_data['macro_mean']
    macro_std = multi_circuit_data['macro_std']
    budgets = multi_circuit_data['budgets']
    maps = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    axes_flat = axes.flatten()
    
    for idx, c_id in enumerate(sorted(circuits.keys())):
        if idx >= 5:
            break
        ax = axes_flat[idx]
        c_res = circuits[c_id]
        for m in maps:
            ax.errorbar(budgets, [c_res['mean'][B][m] for B in budgets],
                        yerr=[c_res['std'][B][m] for B in budgets],
                        fmt=f"{MARKERS[m]}-", color=COLORS[m], label=LABELS[m],
                        linewidth=1.8, markersize=5, capsize=3)
        ax.set_xscale('log')
        ax.set_ylabel('Loss (MAE)', fontsize=10)
        ax.set_title(f"Circuit {c_id}: {c_res['name']}", fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8, loc='upper right')
            
    # Macro-Average Subplot
    ax_macro = axes_flat[5]
    for m in maps:
        ax_macro.errorbar(budgets, [macro_mean[B][m] for B in budgets],
                          yerr=[macro_std[B][m] for B in budgets],
                          fmt=f"{MARKERS[m]}-", color=COLORS[m], label=f"{LABELS[m]} (Macro)",
                          linewidth=2.2, markersize=6, capsize=4)
    ax_macro.set_xscale('log')
    ax_macro.set_xlabel(r'Shot Budget $B_{\mathrm{shots}}$', fontsize=11)
    ax_macro.set_ylabel('Macro Loss Across Circuits', fontsize=11)
    ax_macro.set_title('Macro-Average (All 5 Circuits)', fontsize=12, fontweight='bold')
    ax_macro.grid(True, linestyle='--', alpha=0.3)
    ax_macro.legend(fontsize=9, loc='upper right')
    
    for ax in [axes_flat[3], axes_flat[4]]:
        ax.set_xlabel(r'Shot Budget $B_{\mathrm{shots}}$', fontsize=11)
        
    plt.suptitle('Figure E: Multi-Circuit Generalization under Equal Shot Budgets (5 Target Circuits, 5 Seeds)', fontsize=14, y=0.99)
    plt.tight_layout()
    save_fig('figure_E_multi_circuit.png', dpi=300)
    save_fig('figure_E_multi_circuit.pdf')
    plt.close()
    print("  Saved figure_E_multi_circuit.png/pdf")


def plot_figure_F_split_sensitivity(split_data):
    """Figure F: Train/validation split sensitivity (70/30, 80/20, 90/10)."""
    print("Generating Figure F: Validation split ratio sensitivity...")
    aggregated = split_data['aggregated']
    ratios = split_data['ratios']
    split_labels = {0.70: "70/30 Split", 0.80: "80/20 Split", 0.90: "90/10 Split"}
    ratio_colors = {0.70: '#9b59b6', 0.80: '#2980b9', 0.90: '#e67e22'}
    ratio_markers = {0.70: '^', 0.80: 'o', 0.90: 's'}
    budgets = [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for idx, m in enumerate(['plain', 'geometric']):
        ax = axes[idx]
        for r in ratios:
            gm = aggregated[r][m]['gap_mean']
            gs = aggregated[r][m]['gap_std']
            ax.errorbar(budgets, gm, yerr=gs, fmt=f"{ratio_markers[r]}-",
                        color=ratio_colors[r], label=split_labels[r],
                        linewidth=2.0, capsize=4, alpha=0.9)
                        
        ax.axhline(0, color='black', linestyle=':', label='Zero Gap (Oracle)')
        ax.set_xscale('log')
        ax.set_xlabel(r'Shot Budget $B_{\mathrm{shots}}$', fontsize=12)
        ax.set_ylabel('Selector Gap (Oracle Loss - Val Loss)', fontsize=12)
        ax.set_title(f'Figure F: Selector Gap vs. Split Ratio ({m.capitalize()} CDR)', fontsize=13)
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.legend(fontsize=10, loc='lower right')
        
    plt.tight_layout()
    save_fig('figure_F_split_sensitivity.png', dpi=300)
    save_fig('figure_F_split_sensitivity.pdf')
    plt.close()
    print("  Saved figure_F_split_sensitivity.png/pdf")


def plot_figure_G_n_scaling(n_scaling_data):
    """Figure G: System size scaling (n = 3, 4, 5 qubits)."""
    print("Generating Figure G: System size scaling...")
    results = n_scaling_data['results']
    budgets = n_scaling_data['budgets']
    qubit_list = [3, 4, 5]
    maps = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for idx, n_q in enumerate(qubit_list):
        ax = axes[idx]
        if n_q in results:
            res = results[n_q]
            for m in maps:
                m_losses = [res['mean'][B][m] for B in budgets]
                s_losses = [res['std'][B][m] for B in budgets]
                ax.errorbar(budgets, m_losses, yerr=s_losses, fmt=f"{MARKERS[m]}-",
                            color=COLORS[m], label=LABELS[m], linewidth=2.0, capsize=4)
        ax.set_xscale('log')
        ax.set_xlabel(r'Shot Budget $B_{\mathrm{shots}}$', fontsize=11)
        ax.set_title(f'{n_q}-Qubit System ($n={n_q}$)', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3)
        if idx == 0:
            ax.set_ylabel('Mean Absolute Error', fontsize=11)
            ax.legend(fontsize=9, loc='upper right')
            
    plt.suptitle('Figure G: Feature Map Performance Across System Sizes (n = 3, 4, 5 Qubits)', fontsize=13, y=0.98)
    plt.tight_layout()
    save_fig('figure_G_n_scaling.png', dpi=300)
    save_fig('figure_G_n_scaling.pdf')
    plt.close()
    print("  Saved figure_G_n_scaling.png/pdf")


def plot_figure_H_qft(qft_data):
    """Figure H: QFT Benchmark Under Equal Shot Budget."""
    print("Generating Figure H: QFT benchmark under equal budget...")
    budgets = qft_data['budgets']
    maps = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    unmitigated_error = qft_data.get('unmitigated_error', None)
    n_qubits = qft_data.get('n_qubits', 3)
    p_cnot = qft_data.get('p_CNOT', 0.1)
    
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for m in maps:
        y_vals = [qft_data['mean'][B][m] for B in budgets]
        y_errs = [qft_data['std'][B][m] for B in budgets]
        ax.errorbar(budgets, y_vals, yerr=y_errs, fmt=f"{MARKERS[m]}-",
                    color=COLORS[m], label=LABELS[m],
                    linewidth=2.2, markersize=6, capsize=4, alpha=0.95)
                    
    if unmitigated_error is not None:
        ax.axhline(unmitigated_error, color='#7f8c8d', linestyle='--', linewidth=1.8,
                   label=f'Unmitigated Baseline ({unmitigated_error:.3f})')
                   
    ax.set_xscale('log')
    ax.set_xlabel(r'Shot Budget $B_{\mathrm{shots}} = S \cdot K_m(J) \cdot N$', fontsize=12)
    ax.set_ylabel('Target Expectation Error (MAE)', fontsize=12)
    ax.set_title(f'Figure H: QFT Benchmark Under Equal Budget ($n={n_qubits}$, $p_{{CNOT}}={p_cnot}$)', fontsize=13)
    ax.grid(True, which='both', linestyle='--', alpha=0.3)
    ax.legend(loc='upper right', framealpha=0.92, fontsize=9.5)
    
    plt.tight_layout()
    save_fig('figure_H_qft.png', dpi=300)
    save_fig('figure_H_qft.pdf')
    plt.close()
    print("  Saved figure_H_qft.png/pdf")


def generate_all_final_figures():
    print("=" * 70)
    print("TASK 6: GENERATING PUBLICATION-QUALITY FINAL FIGURES (FIGURES A-H)")
    print("=" * 70)
    
    noise_file = resolve_path('noise_results.npy')
    if not os.path.exists(noise_file):
        print(f"ERROR: {noise_file} missing.")
        return
        
    noise_data = np.load(noise_file, allow_pickle=True).item()
    type_file = resolve_path('type_results.npy')
    type_data = np.load(type_file, allow_pickle=True).item() if os.path.exists(type_file) else None
    
    # 1. Figure A
    plot_figure_A(noise_data)
    
    # 2. Figure B
    plot_figure_B(noise_data, type_data)
    
    # 3. Figure C
    crossover_file = resolve_path('crossover_results.npy')
    if os.path.exists(crossover_file):
        crossover_data = np.load(crossover_file, allow_pickle=True).item()
        plot_figure_C(crossover_data)
    else:
        print(f"Note: {crossover_file} not found yet. Skipping Figure C.")
        
    # 4. Figure D
    selector_file = resolve_path('selector_results.npy')
    if os.path.exists(selector_file):
        selector_data = np.load(selector_file, allow_pickle=True).item()
        plot_figure_D(selector_data)
    else:
        print(f"Note: {selector_file} not found yet. Skipping Figure D.")
        
    # 5. Figure E (Multi-Circuit)
    multi_file = resolve_path('multi_circuit_results.npy')
    if os.path.exists(multi_file):
        multi_circuit_data = np.load(multi_file, allow_pickle=True).item()
        plot_figure_E_multi_circuit(multi_circuit_data)
        
    # 6. Figure F (Split Sensitivity)
    split_file = resolve_path('validation_split_sensitivity.npy')
    if os.path.exists(split_file):
        split_data = np.load(split_file, allow_pickle=True).item()
        plot_figure_F_split_sensitivity(split_data)
        
    # 7. Figure G (System Size Scaling)
    scaling_file = resolve_path('n_scaling_results.npy')
    if os.path.exists(scaling_file):
        n_scaling_data = np.load(scaling_file, allow_pickle=True).item()
        plot_figure_G_n_scaling(n_scaling_data)

    # 8. Figure H (QFT Benchmark)
    qft_file = resolve_path('qft_results.npy')
    if os.path.exists(qft_file):
        qft_data = np.load(qft_file, allow_pickle=True).item()
        plot_figure_H_qft(qft_data)
    else:
        print(f"Note: {qft_file} not found yet. Skipping Figure H.")
        
    print(f"\nAll available final figures generated successfully in {FIG_DIR}!")


if __name__ == "__main__":
    generate_all_final_figures()
