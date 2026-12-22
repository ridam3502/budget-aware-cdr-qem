"""
Experiment 4: Practical Validation Selector vs. Oracle Baseline
Compares realistic hyperparameter selection (80% train / 20% validation split)
against the theoretical Oracle selector (which assumes target circuit loss is known).

Features:
- 5 random seeds (seed=1, 2, 3, 4, 5) with mean +- std reporting
- Dense budget grid: [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
- Evaluates Plain (0), Geometric (4), ZNE-CNOT (1), and Insertion-ZNE (5)
- Computes selector gap = oracle_loss - validation_selected_loss (expected to be negative)
- Saves plot as validation_selector_gap.png and all results to selector_results.npy
- Prints detailed summary table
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


def precompute_features_for_seed(training_set, target_circuit, type_noise=1, J_max=15):
    """Precompute feature vectors for training set and target circuit."""
    gates_seq, wires_seq, angles_seq = target_circuit
    S_total = len(training_set)
    
    # 1. Plain
    feat_plain_train = np.zeros((S_total, 2))
    for i, c in enumerate(training_set):
        feat_plain_train[i] = feature_vector_VANILLA(c, wires_seq, angles_seq, type_noise)
    feat_plain_target = feature_vector_VANILLA(gates_seq, wires_seq, angles_seq, type_noise)
    
    # 2. Geometric
    feat_geom_train = np.zeros((S_total, J_max + 1))
    for i, c in enumerate(training_set):
        feat_geom_train[i] = feature_vector_geometric(c, wires_seq, angles_seq, J_max, type_noise)
    feat_geom_target = feature_vector_geometric(gates_seq, wires_seq, angles_seq, J_max, type_noise)
    
    # 3. ZNE-CNOT
    feat_zne_train = np.zeros((S_total, J_max + 1))
    for i, c in enumerate(training_set):
        feat_zne_train[i] = feature_vector_ZNE_CNOT(c, wires_seq, angles_seq, J_max, type_noise)
    feat_zne_target = feature_vector_ZNE_CNOT(gates_seq, wires_seq, angles_seq, J_max, type_noise)
    
    # 4. Insertion-ZNE
    feat_ins_train = np.zeros((S_total, J_max + 1))
    for i, c in enumerate(training_set):
        feat_ins_train[i] = feature_vector_ZNE_insertion(c, wires_seq, angles_seq, J_max, type_noise, 1, 0.1)
    feat_ins_target = feature_vector_ZNE_insertion(gates_seq, wires_seq, angles_seq, J_max, type_noise, 1, 0.1)
    
    return {
        'plain': (feat_plain_train, feat_plain_target),
        'geometric': (feat_geom_train, feat_geom_target),
        'zne_cnot': (feat_zne_train, feat_zne_target),
        'insertion_zne': (feat_ins_train, feat_ins_target),
    }


def fit_model(X, y, reg=0.001):
    """Fit ridge regression weights."""
    K = X.shape[1]
    A = inv(X.T @ X + reg * np.identity(K))
    return A @ X.T @ y


def evaluate_validation_selector_at_budget(feat_train, feat_target, y_train, y_target_ideal, B, N, map_name, J_max=15):
    """
    Evaluate practical validation selection vs theoretical oracle selection.
    
    For each candidate config (S, J) in feasible_configs(B, N):
      - Split data: 80% train (S_tr = floor(0.8*S)), 20% validation (S_val = S - S_tr)
      - Fit weights on X_train[:S_tr]
      - Compute validation MAE on X_val[S_tr:S]
      - Also compute full-budget fit on X[:S] evaluated on target (Oracle)
    """
    configs = feasible_configs(B, N, map_name=map_name, S_min=5, J_max=J_max, S_cap=len(y_train))
    if not configs:
        return None
        
    best_oracle = (float('inf'), None, None)  # (target_loss, S, J)
    best_val_choice = (float('inf'), None, None, None)  # (val_loss, S, J, weights_val)
    
    for (S, J) in configs:
        K = 2 if map_name == 'plain' else J + 1
        X_full = feat_train[:S, :K]
        y_full = y_train[:S]
        target_f = feat_target[:K]
        
        # 1. Oracle: Fit on 100% of data, evaluate directly on target
        try:
            w_oracle = fit_model(X_full, y_full)
            pred_oracle = float(np.dot(w_oracle, target_f))
            target_loss_oracle = abs(y_target_ideal - pred_oracle)
            if np.isfinite(target_loss_oracle) and target_loss_oracle < best_oracle[0]:
                best_oracle = (target_loss_oracle, S, J)
        except Exception:
            pass
            
        # 2. Validation Selector: 80% train, 20% validation
        S_tr = max(2, int(np.floor(0.8 * S)))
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
            
    # Evaluate validation-selected model on target circuit
    val_loss_metric, S_sel, J_sel, w_sel = best_val_choice
    K_sel = 2 if map_name == 'plain' else J_sel + 1
    pred_val_sel = float(np.dot(w_sel, feat_target[:K_sel]))
    val_selected_target_loss = abs(y_target_ideal - pred_val_sel)
    
    oracle_loss, S_orc, J_orc = best_oracle
    selector_gap = oracle_loss - val_selected_target_loss  # Expected to be <= 0
    
    return {
        'oracle_loss': oracle_loss,
        'oracle_S': S_orc,
        'oracle_J': J_orc,
        'val_selected_loss': val_selected_target_loss,
        'val_S': S_sel,
        'val_J': J_sel,
        'selector_gap': selector_gap
    }


def run_validation_selector_experiment(reuse_existing=True):
    print("=" * 70)
    print("EXPERIMENT 4: Practical Validation Selector vs. Oracle Baseline")
    print("=" * 70)
    
    gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
    wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                 [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
    angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    target_circuit = (gates_seq, wires_seq, angles_seq)
    
    y_target_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
    print(f"Target Circuit Ideal Expectation Value: {y_target_ideal:.6f}")
    
    p_cnot_fixed = 0.1
    library_QEM.p_CNOT = p_cnot_fixed
    type_noise = 1  # 1-qubit depolarizing
    
    budgets = [10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000]
    seeds = [1, 2, 3, 4, 5]
    N = 1000
    S_max = 200
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_zne']
    
    chk_file = resolve_path('selector_results.npy')
    if reuse_existing and os.path.exists(chk_file):
        print(f"Found existing {chk_file}, loading cached selector results...")
        cached_data = np.load(chk_file, allow_pickle=True).item()
        aggregated = cached_data['aggregated']
        raw_results = cached_data.get('raw', {})
    else:
        raw_results = {s: {B: {} for B in budgets} for s in seeds}
        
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
            
            for B in budgets:
                for m in map_names:
                    feat_tr, feat_tgt = feature_cache[m]
                    res = evaluate_validation_selector_at_budget(
                        feat_tr, feat_tgt, y_train, y_target_ideal, B, N, m, J_max=15
                    )
                    raw_results[seed][B][m] = res
                    
            print(f"  Seed {seed}/5 completed in {time.time()-t0:.1f}s")
            
        # Aggregate statistics
        aggregated = {
            'budgets': budgets,
            'seeds': seeds,
            'map_names': map_names,
            'metrics': {}
        }
        
        for m in map_names:
            aggregated['metrics'][m] = {
                'oracle_loss_mean': [],
                'oracle_loss_std': [],
                'val_loss_mean': [],
                'val_loss_std': [],
                'gap_mean': [],
                'gap_std': []
            }
            for B in budgets:
                orc_list = [raw_results[s][B][m]['oracle_loss'] for s in seeds]
                val_list = [raw_results[s][B][m]['val_selected_loss'] for s in seeds]
                gap_list = [raw_results[s][B][m]['selector_gap'] for s in seeds]
                
                aggregated['metrics'][m]['oracle_loss_mean'].append(float(np.mean(orc_list)))
                aggregated['metrics'][m]['oracle_loss_std'].append(float(np.std(orc_list)))
                aggregated['metrics'][m]['val_loss_mean'].append(float(np.mean(val_list)))
                aggregated['metrics'][m]['val_loss_std'].append(float(np.std(val_list)))
                aggregated['metrics'][m]['gap_mean'].append(float(np.mean(gap_list)))
                aggregated['metrics'][m]['gap_std'].append(float(np.std(gap_list)))
                
        # Save selector_results.npy
        save_result('selector_results.npy', {'aggregated': aggregated, 'raw': raw_results})
        print("\nSaved all structured results to selector_results.npy")
    
    # Plot validation_selector_gap.png
    plt.figure(figsize=(10, 6))
    colors = {'plain': '#1f77b4', 'geometric': '#2ca02c', 'zne_cnot': '#ff7f0e', 'insertion_zne': '#d62728'}
    markers = {'plain': 'o', 'geometric': 's', 'zne_cnot': '^', 'insertion_zne': 'D'}
    
    for m in map_names:
        gap_m = aggregated['metrics'][m]['gap_mean']
        gap_s = aggregated['metrics'][m]['gap_std']
        plt.errorbar(budgets, gap_m, yerr=gap_s, fmt=f"{markers[m]}-",
                     label=f"{m} (selector gap)", color=colors[m], linewidth=2, capsize=4)
        
    plt.axhline(0, color='black', linestyle=':', alpha=0.7, label='Zero Gap (Oracle Perfection)')
    plt.xscale('log')
    plt.xlabel(r'Execution Budget $B_m = S \times K_m(J) \times N$ ($K_{\mathrm{plain}}=1, K_{\mathrm{folded}}=J$) (log scale)', fontsize=11)
    plt.ylabel('Selector Gap (oracle_loss - validation_loss)', fontsize=12)
    plt.title('Validation Selector Gap vs. Execution Budget (5 Seeds Mean ± Std)', fontsize=13)
    plt.grid(True, alpha=0.3, which='both')
    plt.legend(fontsize=10, loc='lower right', framealpha=0.9)
    plt.tight_layout()
    out_dir = get_results_dir('exp04_validation_selector')
    plt.savefig(os.path.join(out_dir, 'validation_selector_gap.png'), dpi=180)
    plt.close()
    print(f"Saved plot: {os.path.join(out_dir, 'validation_selector_gap.png')}")
    
    # Print Detailed Table
    print("\n" + "=" * 105)
    print("DETAILED TABLE: VALIDATION SELECTOR GAP vs. ORACLE (5 SEEDS MEAN ± STD)")
    print("=" * 105)
    header = f"{'Map':<14} {'Budget B':<10} {'Oracle Loss':<18} {'Val-Selected Loss':<20} {'Selector Gap':<20}"
    print(header)
    print("-" * 105)
    for m in map_names:
        for idx, B in enumerate(budgets):
            orc_str = f"{aggregated['metrics'][m]['oracle_loss_mean'][idx]:.4f}±{aggregated['metrics'][m]['oracle_loss_std'][idx]:.4f}"
            val_str = f"{aggregated['metrics'][m]['val_loss_mean'][idx]:.4f}±{aggregated['metrics'][m]['val_loss_std'][idx]:.4f}"
            gap_str = f"{aggregated['metrics'][m]['gap_mean'][idx]:.4f}±{aggregated['metrics'][m]['gap_std'][idx]:.4f}"
            print(f"{m:<14} {B:<10} {orc_str:<18} {val_str:<20} {gap_str:<20}")
        print("-" * 105)
    print("=" * 105)
    
    return aggregated


if __name__ == "__main__":
    run_validation_selector_experiment()
