"""
Budget-Aware Comparison of CDR Feature Maps
Training/calibration quantum shot budget B_m(S,J,N) = S * K_m(J) * N
(K_plain=1, K_folded=J; excludes target-circuit feature measurements).

Fixed version: handles global S and training_set in library_QEM
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), '01_base_paper', 'scripts'))
import library_QEM
from library_QEM import *
import matplotlib.pyplot as plt
from numpy.linalg import inv

import os
try:
    from path_utils import save_result, get_results_dir, resolve_path
except ImportError:
    from experiments.path_utils import save_result, get_results_dir, resolve_path


# ============================================================
# NOVEL PART 1: BUDGET UTILITIES
# ============================================================

def compute_budget(S, J, N, map_name='geometric'):
    """Total quantum shot executions: B_shots = S * K_m(J) * N"""
    if map_name == 'plain':
        return S * 1 * N
    else:
        return S * J * N


def feasible_configs(B, N, map_name='geometric', S_min=5, J_max=15, S_cap=None):
    """
    All (S,J) pairs with S * K_m(J) * N <= B.
    Method-specific quantum feature circuit counts:
      - Plain CDR: K_plain = 1 (1 noisy circuit per sample; bias is classical scalar 1)
      - Folded CDR (Geometric, ZNE, Insertion with J1=1): K_folded = J (J quantum circuits per sample)
    """
    configs = []
    if map_name == 'plain':
        S = B // (N * 1)
        if S_cap is not None:
            S = min(S, S_cap)
        if S >= S_min:
            configs.append((int(S), 1))
    else:
        for J in range(1, J_max + 1):
            S = B // (N * J)
            if S_cap is not None:
                S = min(S, S_cap)
            if S >= S_min:
                configs.append((int(S), int(J)))
    return configs


# ============================================================
# NOVEL PART 2: CDR RUNNER (FIXED)
# ============================================================

def run_cdr(gates_seq, wires_seq, angles_seq, S, J, N,
            type_noise, type_of_feature, training_set,
            y_training_ideal, J_1=1, angle=0.1, reg=0.001):
    """
    Run CDR with specific (S,J), return loss.
    
    IMPORTANT: library_QEM uses global S and training_set,
    so we must update them before calling the functions.
    """
    # Update globals in library_QEM
    library_QEM.S = S
    library_QEM.training_set = training_set[:S]
    
    # Slice training data
    ts = training_set[:S]
    yt = y_training_ideal[:S]
    
    # Compute weights
    weights = compute_weigths_shared_training_with_custom_regu(
        gates_seq, wires_seq, angles_seq,
        type_noise, J, type_of_feature,
        ts, yt, J_1, angle, reg
    )
    
    # Compute loss on target
    loss = loss_circuit(
        gates_seq, wires_seq, angles_seq,
        weights, type_noise, type_of_feature,
        J, J_1, angle
    )
    return loss, weights


# ============================================================
# NOVEL PART 3: BEST CONFIG AT BUDGET
# ============================================================

def best_config(gates_seq, wires_seq, angles_seq, B, N,
                type_noise, type_of_feature, training_set,
                y_training_ideal, J_1=1, angle=0.1, reg=0.001):
    """Find best (S,J) at fixed budget B."""
    map_name = 'plain' if type_of_feature == 0 else 'geometric'
    configs = feasible_configs(B, N, map_name=map_name, S_cap=len(training_set))
    best = None
    
    for (S, J) in configs:
        try:
            loss, w = run_cdr(
                gates_seq, wires_seq, angles_seq, S, J, N,
                type_noise, type_of_feature, training_set,
                y_training_ideal, J_1, angle, reg
            )
            if np.isfinite(loss):
                if best is None or loss < best[0]:
                    best = (loss, S, J)
        except Exception as e:
            continue
    
    return best if best else (float('inf'), 0, 0)


# ============================================================
# NOVEL PART 4: BUDGET SWEEP (MAIN EXPERIMENT)
# ============================================================

def sweep(budgets, N, type_noise, gates_seq, wires_seq, angles_seq,
          training_set, y_training_ideal):
    """Compare all feature maps at each budget."""
    
    feature_maps = {
        'plain': 0,           # VANILLA
        'zne_cnot': 1,        # ZNE-CNOT
        'geometric': 4,       # Geometric
        'insertion_zne': 5,   # Insertion-ZNE
    }
    
    results = {}
    
    for B in budgets:
        print(f"\n{'='*50}")
        print(f"Budget B = {B}")
        print(f"{'='*50}")
        row = {}
        
        for name, feat in feature_maps.items():
            best = best_config(
                gates_seq, wires_seq, angles_seq, B, N,
                type_noise, feat, training_set, y_training_ideal
            )
            loss, S, J = best
            row[name] = {'loss': loss, 'S': S, 'J': J}
            if np.isfinite(loss):
                print(f"  {name:15s} -> loss={loss:.4f}, S={S}, J={J}")
            else:
                print(f"  {name:15s} -> FAILED (no feasible config)")
        
        results[B] = row
    
    return results


# ============================================================
# NOVEL PART 5: PLOT (FIXED for inf/NaN handling)
# ============================================================

def plot_results(results, save=None):
    """Plot loss vs budget for each map. Handles inf/NaN gracefully."""
    if save is None:
        save = os.path.join(get_results_dir('exp01_budget_sweep'), 'budget_comparison.png')
    plt.figure(figsize=(10, 6))
    
    names = list(list(results.values())[0].keys())
    budgets = sorted(results.keys())
    
    plotted_any = False
    
    for name in names:
        losses = []
        for B in budgets:
            l = results[B][name]['loss']
            losses.append(l if np.isfinite(l) and l > 0 else np.nan)
        
        if any(np.isfinite(losses)):
            plt.plot(budgets, losses, 'o-', label=name, linewidth=2)
            plotted_any = True
    
    plt.xscale('log')
    plt.xlabel('Training budget B_m = S x K_m(J) x N (K_plain=1, K_folded=J)', fontsize=12)
    plt.ylabel('Loss (RMSE)', fontsize=12)
    plt.title('Equal-Budget Comparison of CDR Feature Maps', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    if not plotted_any:
        plt.text(0.5, 0.5, 'No finite results to plot',
                 ha='center', va='center', transform=plt.gca().transAxes,
                 fontsize=14, color='red')
    
    plt.savefig(save, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nPlot saved: {save}")


# ============================================================
# MAIN EXPERIMENT
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("NOVEL EXPERIMENT: Equal-Budget CDR Comparison")
    print("=" * 60)
    
    # ---- Setup: Target circuit ----
    gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
    wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                 [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
    angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    
    # ---- Generate training set ----
    S_max = 120
    print(f"\nGenerating {S_max} training circuits...")
    training_set = []
    y_training_ideal = []
    
    for i in range(S_max):
        clifford = generate_clifford(gates_seq, t=3)
        training_set.append(clifford)
        y_ideal = np.mean(circuit_ideal(clifford, wires_seq, angles_seq))
        y_training_ideal.append(y_ideal)
    
    y_training_ideal = np.array(y_training_ideal)
    print(f"Training set ready: {len(training_set)} circuits")
    
    # Also set library_QEM globals for safety
    library_QEM.training_set = training_set
    library_QEM.y_training_ideal = y_training_ideal
    
    # ---- Budget sweep ----
    budgets = [10000, 50000, 100000]
    N = 1000
    type_noise = 1  # 1-qubit depolarizing
    
    print(f"\nBudgets: {budgets}")
    print(f"Shots: N={N}")
    print(f"Noise type: {type_noise}")
    
    res_file = resolve_path('results.npy')
    if os.path.exists(res_file):
        print(f"Found existing {res_file}, loading cached results...")
        results = np.load(res_file, allow_pickle=True).item()
    else:
        results = sweep(
            budgets, N, type_noise,
            gates_seq, wires_seq, angles_seq,
            training_set, y_training_ideal
        )
        save_result('results.npy', results)
        print("Results saved: results.npy")
    
    # ---- Plot ----
    plot_results(results)
    
    # ---- Crossover analysis ----
    print("\n" + "=" * 60)
    print("CROSSOVER ANALYSIS")
    print("=" * 60)
    
    for B in budgets:
        plain = results[B]['plain']['loss']
        insertion = results[B]['insertion_zne']['loss']
        if np.isfinite(plain) and np.isfinite(insertion):
            winner = "INSERTION" if insertion < plain else "PLAIN"
            print(f"B={B:7d}: plain={plain:.4f}, insertion={insertion:.4f} -> {winner} wins")
        else:
            print(f"B={B:7d}: insufficient data")
    
    print("\nExperiment complete!")
