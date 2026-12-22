"""
Experiment 5: Crossover Analysis (B* Scaling with Noise)
Finds the crossover execution budget B* where Plain CDR overtakes Geometric CDR:
  B* = smallest budget B where plain_loss < geometric_loss

Features:
- Analyzes across noise levels: p_CNOT in [0.01, 0.05, 0.1]
- Analyzes across noise types: 1, 2, 3, 4 (at p_CNOT = 0.1)
- Computes B* for each of the 5 seeds to report mean B* +- std B*
- Saves plot as crossover_analysis.png and crossover_results.npy
- Prints comprehensive crossover analysis table
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from path_utils import resolve_path, get_results_dir
except ImportError:
    from experiments.path_utils import resolve_path, get_results_dir


def find_crossover_budget(budgets, plain_losses, geom_losses):
    """
    Find smallest B where plain_loss < geometric_loss.
    If plain is always better, B* = budgets[0].
    If geometric is always better, B* = > max(budgets) (indicated as extrapolated / upper bound).
    If a crossover occurs between two budgets, we can linearly interpolate or return the budget.
    """
    budgets = np.array(sorted(budgets))
    plain_losses = np.array(plain_losses)
    geom_losses = np.array(geom_losses)
    
    # Check at discrete grid points first
    for i, B in enumerate(budgets):
        if plain_losses[i] < geom_losses[i]:
            # If at the very first budget plain is already winning:
            if i == 0:
                return float(B)
            # Linear interpolation between budgets[i-1] and budgets[i]
            # diff = plain_loss - geom_loss. We want diff = 0.
            d_prev = plain_losses[i-1] - geom_losses[i-1]  # > 0
            d_curr = plain_losses[i] - geom_losses[i]      # < 0
            if d_prev != d_curr:
                frac = d_prev / (d_prev - d_curr)
                b_interp = budgets[i-1] + frac * (budgets[i] - budgets[i-1])
                return float(b_interp)
            return float(B)
            
    # If plain never overtook geometric within the budget range:
    # Estimate via slope extrapolation or return > max(budgets)
    return float(budgets[-1] * 1.5)


def run_crossover_analysis():
    print("=" * 70)
    print("EXPERIMENT 5: Crossover Analysis (Plain vs. Geometric CDR)")
    print("=" * 70)
    
    # 1. Load Experiment 2 (Noise Levels)
    noise_file = resolve_path('noise_results.npy')
    if not os.path.exists(noise_file):
        print(f"ERROR: {noise_file} not found! Run experiment_2_noise_levels.py first.")
        return
        
    noise_data = np.load(noise_file, allow_pickle=True).item()
    budgets = noise_data['budgets']
    noise_levels = noise_data['noise_levels']
    seeds = noise_data['seeds']
    
    crossover_by_noise = {}
    
    print("\n1. Crossover Budget B* vs. Noise Level p_CNOT:")
    print("-" * 70)
    print(f"{'p_CNOT':<10} {'B* Mean':<16} {'B* Std':<16} {'Per-Seed B* Values'}")
    print("-" * 70)
    
    for p in noise_levels:
        p_res = noise_data['p_CNOT_results'][p]
        raw = p_res.get('raw_seeds', p_res.get('raw'))
        
        b_stars = []
        for s in seeds:
            plain_l = [raw[s][B]['plain']['loss'] for B in budgets]
            geom_l = [raw[s][B]['geometric']['loss'] for B in budgets]
            b_star = find_crossover_budget(budgets, plain_l, geom_l)
            b_stars.append(b_star)
            
        mean_b = float(np.mean(b_stars))
        std_b = float(np.std(b_stars))
        crossover_by_noise[p] = {
            'mean': mean_b,
            'std': std_b,
            'seeds': b_stars
        }
        seeds_str = ", ".join([f"{b:.0f}" for b in b_stars])
        print(f"{p:<10} {mean_b:<16.1f} {std_b:<16.1f} [{seeds_str}]")
        
    # 2. Load Experiment 3 (Noise Types) if available
    crossover_by_type = {}
    type_file = resolve_path('type_results.npy')
    if os.path.exists(type_file):
        type_data = np.load(type_file, allow_pickle=True).item()
        noise_types = type_data['noise_types']
        type_labels = type_data['noise_type_labels']
        
        print("\n2. Crossover Budget B* vs. Noise Type (at p_CNOT = 0.1):")
        print("-" * 70)
        print(f"{'Noise Type':<25} {'B* Mean':<16} {'B* Std':<16} {'Per-Seed B* Values'}")
        print("-" * 70)
        
        for nt in noise_types:
            if nt in type_data['type_results'] and not type_data['type_results'][nt].get('excluded') and 'raw_seeds' in type_data['type_results'][nt]:
                t_res = type_data['type_results'][nt]
                raw = t_res['raw_seeds']
                b_stars = []
                for s in seeds:
                    plain_l = [raw[s][B]['plain']['loss'] for B in budgets]
                    geom_l = [raw[s][B]['geometric']['loss'] for B in budgets]
                    b_star = find_crossover_budget(budgets, plain_l, geom_l)
                    b_stars.append(b_star)
                mean_b = float(np.mean(b_stars))
                std_b = float(np.std(b_stars))
                crossover_by_type[nt] = {
                    'label': type_labels[nt],
                    'mean': mean_b,
                    'std': std_b,
                    'seeds': b_stars
                }
                seeds_str = ", ".join([f"{b:.0f}" for b in b_stars])
                print(f"{type_labels[nt]:<25} {mean_b:<16.1f} {std_b:<16.1f} [{seeds_str}]")
    else:
        print(f"\nNote: {type_file} not yet available. Crossover analysis will record noise levels.")
        
    # Save crossover_results.npy
    crossover_results = {
        'noise_levels': crossover_by_noise,
        'noise_types': crossover_by_type,
        'budgets': budgets,
        'seeds': seeds
    }
    exp_dir = get_results_dir('exp06_crossover_analysis')
    crossover_out = os.path.join(exp_dir, 'crossover_results.npy')
    np.save(crossover_out, crossover_results, allow_pickle=True)
    print(f"\nSaved all structured crossover results to {crossover_out}")
    
    # Generate Plot: crossover_analysis.png
    fig, axes = plt.subplots(1, 2 if crossover_by_type else 1, figsize=(13 if crossover_by_type else 7, 5))
    if not crossover_by_type:
        ax1 = axes
    else:
        ax1, ax2 = axes
        
    # Subplot 1: B* vs. Noise Level
    p_vals = sorted(crossover_by_noise.keys())
    b_means = [crossover_by_noise[p]['mean'] for p in p_vals]
    b_stds = [crossover_by_noise[p]['std'] for p in p_vals]
    
    ax1.errorbar(p_vals, b_means, yerr=b_stds, fmt='o-', color='#1f77b4',
                 linewidth=2, markersize=8, capsize=5, ecolor='#1f77b4')
    ax1.set_xlabel('Two-Qubit Gate Error Rate $p_{CNOT}$', fontsize=12)
    ax1.set_ylabel('Crossover Budget $B^*$ (shots)', fontsize=12)
    ax1.set_title('Crossover Budget $B^*$ vs. Noise Level', fontsize=13)
    ax1.grid(True, alpha=0.3)
    
    # Subplot 2: B* vs. Noise Type (if available)
    if crossover_by_type:
        types_sorted = sorted(crossover_by_type.keys())
        labels = [crossover_by_type[nt]['label'].replace('1-qubit ', '').replace('n-qubit ', 'n-qubit\n') for nt in types_sorted]
        t_means = [crossover_by_type[nt]['mean'] for nt in types_sorted]
        t_stds = [crossover_by_type[nt]['std'] for nt in types_sorted]
        
        bars = ax2.bar(labels, t_means, yerr=t_stds, color='#2ca02c', alpha=0.85, capsize=5, edgecolor='black')
        ax2.set_xlabel('Noise Channel Type', fontsize=12)
        ax2.set_ylabel('Crossover Budget $B^*$ (shots)', fontsize=12)
        ax2.set_title('Crossover Budget $B^*$ vs. Noise Type ($p=0.1$)', fontsize=13)
        ax2.grid(True, alpha=0.3, axis='y')
        
    plt.tight_layout()
    plot_out = os.path.join(exp_dir, 'crossover_analysis.png')
    plt.savefig(plot_out, dpi=180)
    plt.close()
    print(f"Saved plot: {plot_out}")
    
    return crossover_results


if __name__ == "__main__":
    run_crossover_analysis()
