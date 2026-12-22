"""
[PILOT - NOT FOR THE PAPER]
Phase 2 Benchmark: 5-Arm Selection Protocol Across Budgets
Arms:
  A. Fixed-config: no selection (Plain J=1; folded maps at fixed J=2 and J=3, lambda=1e-3)
  B. Validation-selected on 80/20 split, NO refit (old protocol, for comparison)
  C. Validation-selected on 80/20 split, then REFIT on all S circuits (PRIMARY DEPLOYABLE ARM)
  D. 5-fold cross-validation, then REFIT on all S circuits (PRIMARY DEPLOYABLE ARM)
  E. Oracle: min over configs against true target value (UPPER BOUND, NOT DEPLOYABLE)

Evaluates:
  - Methods: Plain CDR, Geometric CDR, ZNE-CNOT CDR, Base-Paper Insertion CDR
  - Budgets: B in [10000, 30000, 100000, 200000]
  - Seeds: 5 random seeds (1, 2, 3, 4, 5) on reference circuit
  - Equal tuning freedom: All methods (including Plain) sweep lambda in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    and candidate sample sizes S <= S_max.
  - Strict target isolation: Arms A-D never access target true value.
  - Modes:
      Mode (i): Budget inclusive of target shots (B_total = (S + 1) * K_m * N <= B).
      Mode (ii): Target-shot parity (Plain CDR allocated J * N target shots).

Status: PILOT - not for the paper. (Preliminary 5-seed reference circuit run; definitive scaling deferred to Phase 3).
"""

import sys
import os
import time
from typing import Dict, List, Any
import numpy as np

# Ensure path resolution
sys.path.append(os.path.abspath('01_base_paper/scripts'))
sys.path.append(os.path.abspath('02_novel_contribution/experiments'))

import library_QEM
from library_QEM import (
    generate_clifford, circuit_ideal, circuit_noisy,
    circuit_noisy_rep, circuit_3_CNOT_individual
)
from feature_maps import (
    execute_basepaper_insertion_noisy,
    precompute_crn_feature_cache
)
from selection_protocols import evaluate_all_arms_at_budget, LAMBDA_GRID


def precompute_optimized_crn_cache(
    training_set: List[np.ndarray],
    target_circuit: tuple,
    type_noise: int = 1,
    J_max_folded: int = 7,
    S_max_folded: int = 100
) -> Dict[str, Any]:
    """
    Optimized CRN Precomputor for 5-arm benchmark:
    - Measures unperturbed noisy circuits ONCE across all S_max = len(training_set) circuits.
    - Plain CDR features are populated for all S_max circuits.
    - Folded features (Geometric, ZNE, Insertion) are populated up to S_max_folded circuits
      (since under B <= 200k, any folded map at J >= 2 has feasible S <= 100).
    - Measures J_max_folded independent target shot blocks for Plain Mode (ii) target parity.
    """
    gates_seq, wires_seq, angles_seq = target_circuit
    S_total = len(training_set)
    
    # 1. Unperturbed circuits measured ONCE (CRN anchor)
    unperturbed_train = np.zeros(S_total)
    for i, c in enumerate(training_set):
        unperturbed_train[i] = float(np.mean(circuit_noisy(c, wires_seq, angles_seq, type_noise)))
    unperturbed_target = float(np.mean(circuit_noisy(gates_seq, wires_seq, angles_seq, type_noise)))
    
    # Target parity blocks for Plain CDR (Mode ii)
    target_parity_plain_blocks = np.zeros(J_max_folded)
    target_parity_plain_blocks[0] = unperturbed_target
    for k in range(1, J_max_folded):
        target_parity_plain_blocks[k] = float(np.mean(circuit_noisy(gates_seq, wires_seq, angles_seq, type_noise)))
        
    # Plain CDR: [1.0, unperturbed]
    feat_plain_train = np.zeros((S_total, 2))
    feat_plain_train[:, 0] = 1.0
    feat_plain_train[:, 1] = unperturbed_train
    feat_plain_target = np.array([1.0, unperturbed_target])
    
    # Folded circuits evaluated up to feasible sample size ceiling s_cap_j = min(S_max_folded, B_max // (j * N))
    S_f = min(S_total, S_max_folded)
    B_max = 200000
    N = 1000
    
    # Geometric CDR: allocate S_total rows, columns 0 & 1 valid for all S_total; higher J for feasible S(J)
    feat_geom_train = np.zeros((S_total, J_max_folded + 1))
    feat_geom_train[:, 0] = 1.0
    feat_geom_train[:, 1] = unperturbed_train  # CRN reuse for all S
    for j in range(2, J_max_folded + 1):
        s_cap_j = min(S_f, B_max // (j * N))
        for i in range(s_cap_j):
            c = training_set[i]
            feat_geom_train[i, j] = float(np.mean(circuit_noisy_rep(j, c, wires_seq, angles_seq, type_noise)))
            
    feat_geom_target = np.zeros(J_max_folded + 1)
    feat_geom_target[0] = 1.0
    feat_geom_target[1] = unperturbed_target  # CRN reuse
    for j in range(2, J_max_folded + 1):
        feat_geom_target[j] = float(np.mean(circuit_noisy_rep(j, gates_seq, wires_seq, angles_seq, type_noise)))
        
    # ZNE-CNOT CDR: allocate S_total rows
    feat_zne_train = np.zeros((S_total, J_max_folded + 1))
    feat_zne_train[:, 0] = 1.0
    feat_zne_train[:, 1] = unperturbed_train  # CRN reuse for all S
    for rep in range(1, J_max_folded):
        j_scale = rep + 1
        s_cap_j = min(S_f, B_max // (j_scale * N))
        for i in range(s_cap_j):
            c = training_set[i]
            fg, fw, fa = circuit_3_CNOT_individual(c, wires_seq, angles_seq, rep=rep)
            feat_zne_train[i, rep + 1] = float(np.mean(circuit_noisy(fg, fw, fa, type_noise)))
            
    feat_zne_target = np.zeros(J_max_folded + 1)
    feat_zne_target[0] = 1.0
    feat_zne_target[1] = unperturbed_target  # CRN reuse
    for rep in range(1, J_max_folded):
        fg, fw, fa = circuit_3_CNOT_individual(gates_seq, wires_seq, angles_seq, rep=rep)
        feat_zne_target[rep + 1] = float(np.mean(circuit_noisy(fg, fw, fa, type_noise)))
        
    # Base-Paper Insertion CDR: allocate S_total rows
    feat_ins_train = np.zeros((S_total, J_max_folded + 1))
    feat_ins_train[:, 0] = 1.0
    feat_ins_train[:, 1] = unperturbed_train  # CRN reuse (t=0) for all S
    for t in range(1, J_max_folded):
        j_scale = t + 1
        s_cap_j = min(S_f, B_max // (j_scale * N))
        for i in range(s_cap_j):
            c = training_set[i]
            feat_ins_train[i, t + 1] = execute_basepaper_insertion_noisy(
                c, wires_seq, angles_seq, type_noise=type_noise, t_replicas=t,
                qubit_target=1, insertion_angle=np.pi / 8.0, folding_rep=0
            )
            
    feat_ins_target = np.zeros(J_max_folded + 1)
    feat_ins_target[0] = 1.0
    feat_ins_target[1] = unperturbed_target  # CRN reuse (t=0)
    for t in range(1, J_max_folded):
        feat_ins_target[t + 1] = execute_basepaper_insertion_noisy(
            gates_seq, wires_seq, angles_seq, type_noise=type_noise, t_replicas=t,
            qubit_target=1, insertion_angle=np.pi / 8.0, folding_rep=0
        )
        
    return {
        'plain': (feat_plain_train, feat_plain_target),
        'geometric': (feat_geom_train, feat_geom_target),
        'zne_cnot': (feat_zne_train, feat_zne_target),
        'insertion_basepaper': (feat_ins_train, feat_ins_target),
        'target_parity_plain_blocks': target_parity_plain_blocks
    }


def run_benchmark(
    p_CNOT: float = 0.1,
    seeds: tuple = (1, 2, 3, 4, 5),
    budgets: tuple = (10000, 30000, 100000, 200000),
    N: int = 1000,
    J_max: int = 7
) -> Dict[str, Any]:
    print("=" * 115)
    print("PHASE 2 BENCHMARK: 5-ARM SELECTION PROTOCOLS UNDER COMMON RANDOM NUMBERS")
    print(f"Noise: p_CNOT = {p_CNOT} | Seeds: {list(seeds)} | Budgets: {list(budgets)}")
    print("Tag: PILOT - not for the paper (Exploratory / Reference Circuit Only)")
    print("=" * 115)
    
    # Reference circuit
    gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
    wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                 [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
    angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
    target_circuit = (gates_seq, wires_seq, angles_seq)
    
    library_QEM.p_CNOT = p_CNOT
    type_noise = 1
    y_target_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
    print(f"Target Circuit Ideal Expectation Value: y_ideal = {y_target_ideal:.6f}")
    
    map_names = ['plain', 'geometric', 'zne_cnot', 'insertion_basepaper']
    arm_names = [
        'arm_A_fixed_J2', 'arm_A_fixed_J3',
        'arm_B_val_no_refit', 'arm_C_val_refit',
        'arm_D_cv_refit', 'arm_E_oracle'
    ]
    modes = ['mode_i_inclusive', 'mode_ii_parity']
    
    S_max = 200
    
    # Data storage structure
    raw_results = {
        mode: {
            s: {
                B: {m: {} for m in map_names}
                for B in budgets
            } for s in seeds
        } for mode in modes
    }
    
    start_total = time.time()
    
    for seed_idx, seed in enumerate(seeds, 1):
        t0 = time.time()
        np.random.seed(seed)
        
        # Generate Clifford training circuits
        training_set = []
        y_train_list = []
        for _ in range(S_max):
            c = generate_clifford(gates_seq, t=3)
            training_set.append(c)
            y_train_list.append(float(np.mean(circuit_ideal(c, wires_seq, angles_seq))))
        y_train = np.array(y_train_list)
        
        # Precompute CRN cache
        cache = precompute_optimized_crn_cache(
            training_set, target_circuit, type_noise=type_noise,
            J_max_folded=J_max, S_max_folded=100
        )
        parity_blocks = cache['target_parity_plain_blocks']
        
        # Evaluate Mode (i): Target shots inclusive in budget
        for B in budgets:
            for m in map_names:
                tr_feat, tgt_feat = cache[m]
                res_i = evaluate_all_arms_at_budget(
                    tr_feat, tgt_feat, y_train, y_target_ideal,
                    B=B, N=N, map_name=m, J_max=J_max, S_cap=S_max,
                    include_target_in_budget=True, target_parity_blocks=None
                )
                raw_results['mode_i_inclusive'][seed][B][m] = res_i
                
        # Evaluate Mode (ii): Target-shot parity
        for B in budgets:
            for m in map_names:
                tr_feat, tgt_feat = cache[m]
                # In mode ii, Plain CDR gets parity target blocks matching degree J
                res_ii = evaluate_all_arms_at_budget(
                    tr_feat, tgt_feat, y_train, y_target_ideal,
                    B=B, N=N, map_name=m, J_max=J_max, S_cap=S_max,
                    include_target_in_budget=False,
                    target_parity_blocks=parity_blocks if m == 'plain' else None
                )
                raw_results['mode_ii_parity'][seed][B][m] = res_ii
                
        print(f"Seed {seed} ({seed_idx}/{len(seeds)}) completed in {time.time()-t0:.1f}s")
        
    print(f"\nAll simulations completed in {time.time()-start_total:.1f}s")
    
    # Aggregate statistics
    aggregated = {
        mode: {
            B: {
                m: {
                    a: {
                        'mean': float(np.mean([raw_results[mode][s][B][m][a]['loss'] for s in seeds])),
                        'std': float(np.std([raw_results[mode][s][B][m][a]['loss'] for s in seeds])),
                        'losses': [float(raw_results[mode][s][B][m][a]['loss']) for s in seeds]
                    } for a in arm_names
                } for m in map_names
            } for B in budgets
        } for mode in modes
    }
    
    # Compute paired differences vs. Plain CDR for each arm, mode, budget
    paired_diffs = {mode: {B: {m: {a: {} for a in arm_names} for m in map_names if m != 'plain'} for B in budgets} for mode in modes}
    for mode in modes:
        for B in budgets:
            for m in map_names:
                if m == 'plain':
                    continue
                for a in arm_names:
                    diffs = []
                    for s in seeds:
                        loss_m = raw_results[mode][s][B][m][a]['loss']
                        loss_plain = raw_results[mode][s][B]['plain'][a]['loss']
                        diffs.append(loss_m - loss_plain)
                    paired_diffs[mode][B][m][a] = {
                        'mean_diff': float(np.mean(diffs)),
                        'std_diff': float(np.std(diffs)),
                        'p_seeds': diffs
                    }
                    
    payload = {
        'status': 'PILOT - not for the paper',
        'p_CNOT': p_CNOT,
        'seeds': list(seeds),
        'budgets': list(budgets),
        'N': N,
        'J_max': J_max,
        'y_target_ideal': y_target_ideal,
        'lambda_grid': LAMBDA_GRID,
        'aggregated': aggregated,
        'paired_diffs': paired_diffs,
        'raw_results': raw_results
    }
    
    # Save output
    out_dir = os.path.join('results', 'pilot_selection_protocol_arms')
    os.makedirs(out_dir, exist_ok=True)
    out_path_npy = os.path.join(out_dir, 'pilot_five_arms_benchmark.npy')
    np.save(out_path_npy, payload, allow_pickle=True)
    print(f"\n[TAGGED PILOT - NOT FOR THE PAPER] Results saved to: {out_path_npy}")
    
    # -------------------------------------------------------------------------
    # PRINT RESULTS TABLES
    # -------------------------------------------------------------------------
    for mode_key, mode_title in [
        ('mode_i_inclusive', 'MODE (i): INCLUSIVE TARGET SHOTS (B_total = (S+1)*K*N <= B)'),
        ('mode_ii_parity', 'MODE (ii): TARGET-SHOT PARITY (Plain CDR allocated J*N target shots)')
    ]:
        print("\n" + "=" * 125)
        print(f"RESULTS: {mode_title}")
        print("=" * 125)
        print(f"{'Budget':<8} | {'Method':<18} | {'Arm A (J=2)':<15} | {'Arm A (J=3)':<15} | {'Arm B (Val NoRef)':<18} | {'Arm C (Val Refit)*':<18} | {'Arm D (5-fold CV)*':<18} | {'Arm E (Oracle)':<15}")
        print("-" * 125)
        
        for B in budgets:
            for m in map_names:
                m_str = m
                a2_m = aggregated[mode_key][B][m]['arm_A_fixed_J2']['mean']
                a2_s = aggregated[mode_key][B][m]['arm_A_fixed_J2']['std']
                a3_m = aggregated[mode_key][B][m]['arm_A_fixed_J3']['mean']
                a3_s = aggregated[mode_key][B][m]['arm_A_fixed_J3']['std']
                b_m  = aggregated[mode_key][B][m]['arm_B_val_no_refit']['mean']
                b_s  = aggregated[mode_key][B][m]['arm_B_val_no_refit']['std']
                c_m  = aggregated[mode_key][B][m]['arm_C_val_refit']['mean']
                c_s  = aggregated[mode_key][B][m]['arm_C_val_refit']['std']
                d_m  = aggregated[mode_key][B][m]['arm_D_cv_refit']['mean']
                d_s  = aggregated[mode_key][B][m]['arm_D_cv_refit']['std']
                e_m  = aggregated[mode_key][B][m]['arm_E_oracle']['mean']
                e_s  = aggregated[mode_key][B][m]['arm_E_oracle']['std']
                
                print(f"{B:<8} | {m_str:<18} | {a2_m:.4f}±{a2_s:.4f} | {a3_m:.4f}±{a3_s:.4f} | {b_m:.4f}±{b_s:.4f}   | {c_m:.4f}±{c_s:.4f}    | {d_m:.4f}±{d_s:.4f}    | {e_m:.4f}±{e_s:.4f}")
            print("-" * 125)
            
    # -------------------------------------------------------------------------
    # PRINT PAIRED DIFFERENCES TABLE (VS PLAIN CDR) FOR PRIMARY ARMS C & D
    # -------------------------------------------------------------------------
    print("\n" + "=" * 115)
    print("PAIRED DIFFERENCES VS. PLAIN CDR: Delta = Loss(Method) - Loss(Plain)")
    print("Note: Delta < 0 indicates Method outperforms Plain CDR.")
    print("=" * 115)
    print(f"{'Mode':<18} | {'Budget':<8} | {'Method':<18} | {'Delta Arm C (Val Refit)':<28} | {'Delta Arm D (5-fold CV)':<28}")
    print("-" * 115)
    for mode_key, mode_short in [('mode_i_inclusive', 'Mode (i) Inclusive'), ('mode_ii_parity', 'Mode (ii) Parity')]:
        for B in budgets:
            for m in ['geometric', 'zne_cnot', 'insertion_basepaper']:
                diff_c_m = paired_diffs[mode_key][B][m]['arm_C_val_refit']['mean_diff']
                diff_c_s = paired_diffs[mode_key][B][m]['arm_C_val_refit']['std_diff']
                diff_d_m = paired_diffs[mode_key][B][m]['arm_D_cv_refit']['mean_diff']
                diff_d_s = paired_diffs[mode_key][B][m]['arm_D_cv_refit']['std_diff']
                
                c_str = f"{diff_c_m:+.4f} ± {diff_c_s:.4f}"
                d_str = f"{diff_d_m:+.4f} ± {diff_d_s:.4f}"
                print(f"{mode_short:<18} | {B:<8} | {m:<18} | {c_str:<28} | {d_str:<28}")
            print("-" * 115)
            
    return payload


if __name__ == '__main__':
    run_benchmark()
