"""
Task 8: Train/Validation Split Ratio Sensitivity Analysis
Evaluates the impact of different validation split ratios:
  - 70/30 (70% train, 30% val - lower val variance, higher training starvation)
  - 80/20 (80% train, 20% val - standard baseline)
  - 90/10 (90% train, 10% val - higher training data, noisy validation ranking)

Features:
- Evaluates across 5 seeds (seed=1, 2, 3, 4, 5)
- Dense budget grid: [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
- All 4 feature maps: plain, geometric, zne_cnot, insertion_zne
- Outputs validation_split_sensitivity.npy and validation_split_comparison.png/.pdf
"""

import sys
import os
import time
import warnings
warnings.filterwarnings('ignore')

try:
    from path_utils import save_result, get_results_dir, resolve_path
except ImportError:
    from experiments.path_utils import save_result, get_results_dir, resolve_path

import library_QEM
from library_QEM import (
    generate_clifford, circuit_ideal,
    feature_vector_VANILLA, feature_vector_geometric,
    feature_vector_ZNE_CNOT, feature_vector_ZNE_insertion
)
import numpy as np
from numpy.linalg import inv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from budget_experiments import feasible_configs
from experiment_2_noise_levels import precompute_features_for_seed


def fit_model(X, y, reg=0.001):
    K = X.shape[1]
    A = inv(X.T @ X + reg * np.identity(K))
    return A @ X.T @ y


def evaluate_split_selector(feat_train, feat_target, y_train, y_target_ideal, B, N, map_name, split_ratio, J_max=15):
    configs = feasible_configs(B, N, S_min=5, J_max=J_max, map_name=map_name, S_cap=len(y_train))
    if not configs:
        return None
        
    best_oracle = (float('inf'), None, None)
    best_val_choice = (float('inf'), None, None, None)
    
    for (S, J) in configs:
        K = 2 if map_name == 'plain' else J + 1
        X_full = feat_train[:S, :K]
        y_full = y_train[:S]
        target_f = feat_target[:K]
        
        # Oracle
        try:
            w_orc = fit_model(X_full, y_full)
            pred_orc = float(np.dot(w_orc, target_f))
            t_loss = abs(y_target_ideal - pred_orc)
            if np.isfinite(t_loss) and t_loss < best_oracle[0]:
                best_oracle = (t_loss, S, J)
        except Exception:
            pass
            
        # Validation selector with split_ratio
        S_tr = max(2, int(np.floor(split_ratio * S)))
        S_val = S - S_tr
        if S_val < 1:
            S_tr = S - 1
            S_val = 1
            
        X_tr = feat_train[:S_tr, :K]
        y_tr = y_train[:S_tr]
        X_v = feat_train[S_tr:S, :K]
        y_v = y_train[S_tr:S]
        
        try:
            w_val = fit_model(X_tr, y_tr)
            preds_v = np.dot(X_v, w_val)
            val_loss = float(np.mean(np.abs(y_v - preds_v)))
            if np.isfinite(val_loss) and val_loss < best_val_choice[0]:
                best_val_choice = (val_loss, S, J, w_val)
        except Exception:
            pass
            
    val_loss_m, S_sel, J_sel, w_sel = best_val_choice
    K_sel = 2 if map_name == 'plain' else J_sel + 1
    pred_val_sel = float(np.dot(w_sel, feat_target[:K_sel]))
    val_selected_loss = abs(y_target_ideal - pred_val_sel)
    
    oracle_loss = best_oracle[0]
    selector_gap = oracle_loss - val_selected_loss
    
    return {
        'oracle_loss': oracle_loss,
        'val_loss': val_selected_loss,
        'gap': selector_gap
    }


def run_split_sensitivity_experiment(reuse_existing=True):
    print("=" * 75)
    print("TASK 8: VALIDATION SPLIT RATIO SENSITIVITY (70/30, 80/20, 90/10)")
    print("=" * 75)
    
    gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
    wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                 [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
    angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    target_circuit = (gates_seq, wires_seq, angles_seq)
    
    p_cnot = 0.1
    library_QEM.p_CNOT = p_cnot
    type_noise = 1
    y_target_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
    
    split_ratios = [0.70, 0.80, 0.90]
    split_labels = {0.70: "70/30 Split", 0.80: "80/20 Split", 0.90: "90/10 Split"}
    budgets = [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
    seeds = [1, 2, 3, 4, 5]
    N = 1000
    S_max = 200
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    
    chk_file = resolve_path('validation_split_sensitivity.npy')
    if reuse_existing and os.path.exists(chk_file):
        print(f"Found existing {chk_file}, loading cached split results...")
        cached_data = np.load(chk_file, allow_pickle=True).item()
        aggregated = cached_data['aggregated']
        raw_results = cached_data.get('raw', {})
    else:
        raw_results = {r: {s: {B: {} for B in budgets} for s in seeds} for r in split_ratios}
        
        for seed in seeds:
            t0 = time.time()
            np.random.seed(seed)
            
            training_set = []
            y_train_list = []
            for _ in range(S_max):
                c = generate_clifford(gates_seq, t=3)
                training_set.append(c)
                y_train_list.append(float(np.mean(circuit_ideal(c, wires_seq, angles_seq))))
            y_train = np.array(y_train_list)
            
            feature_cache = precompute_features_for_seed(training_set, target_circuit, type_noise, J_max=15)
            
            for r in split_ratios:
                for B in budgets:
                    for m in map_names:
                        feat_tr, feat_tgt = feature_cache[m]
                        res = evaluate_split_selector(
                            feat_tr, feat_tgt, y_train, y_target_ideal, B, N, m, r, J_max=15
                        )
                        raw_results[r][seed][B][m] = res
                        
            print(f"  Seed {seed}/5 completed in {time.time()-t0:.1f}s")
            
        # Aggregate statistics
        aggregated = {r: {m: {'gap_mean': [], 'gap_std': []} for m in map_names} for r in split_ratios}
        for r in split_ratios:
            for m in map_names:
                for B in budgets:
                    gaps = [raw_results[r][s][B][m]['gap'] for s in seeds]
                    aggregated[r][m]['gap_mean'].append(float(np.mean(gaps)))
                    aggregated[r][m]['gap_std'].append(float(np.std(gaps)))
                    
        out_payload = {'aggregated': aggregated, 'raw': raw_results, 'ratios': split_ratios}
        save_result('validation_split_sensitivity.npy', out_payload)
        print("\nSaved validation_split_sensitivity.npy")
    
    # Plot comparison across split ratios for Plain and Geometric
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ratio_colors = {0.70: '#9b59b6', 0.80: '#2980b9', 0.90: '#e67e22'}
    ratio_markers = {0.70: '^', 0.80: 'o', 0.90: 's'}
    
    for idx, m in enumerate(['plain', 'geometric']):
        ax = axes[idx]
        for r in split_ratios:
            gm = aggregated[r][m]['gap_mean']
            gs = aggregated[r][m]['gap_std']
            ax.errorbar(budgets, gm, yerr=gs, fmt=f"{ratio_markers[r]}-",
                        color=ratio_colors[r], label=split_labels[r],
                        linewidth=2.0, capsize=4, alpha=0.9)
                        
        ax.axhline(0, color='black', linestyle=':', label='Zero Gap (Oracle)')
        ax.set_xscale('log')
        ax.set_xlabel('Execution Budget $B$', fontsize=12)
        ax.set_ylabel('Selector Gap (Oracle Loss - Val Loss)', fontsize=12)
        ax.set_title(f'Selector Gap vs. Split Ratio ({m.capitalize()} CDR)', fontsize=13)
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.legend(fontsize=10, loc='lower right')
        
    plt.tight_layout()
    out_dir = get_results_dir('exp05_split_sensitivity')
    plt.savefig(os.path.join(out_dir, 'validation_split_comparison.png'), dpi=300)
    plt.savefig(os.path.join(out_dir, 'validation_split_comparison.pdf'))
    plt.close()
    print(f"Saved validation_split_comparison.png and .pdf in {out_dir}")
    
    return aggregated


if __name__ == "__main__":
    run_split_sensitivity_experiment()
