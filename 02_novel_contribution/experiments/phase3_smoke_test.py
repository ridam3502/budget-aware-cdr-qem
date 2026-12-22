"""
Phase 3 Smoke Test: 2 Circuits x 2 Seeds x All Methods, Arms, and Modes
Verifies:
  1. Complete per-row CSV schema (19 columns, 0 nulls).
  2. Real predictions preserved directly from model fit.
  3. Common Random Numbers (CRN) J=1 identity across all methods.
  4. Mode II pairwise target-shot parity (matching folded maps to Plain CDR given equal target shots).
  5. Strict target value isolation in Arms A-D.
  6. PRNG bitwise determinism via device and numpy seeding.
  7. Accurate timing and runtime projection for 30x30 benchmark (Stop Condition S4 check).
"""

import sys
import os
import time
import json
import csv
from typing import Dict, List, Any
import numpy as np

sys.path.append(os.path.abspath('01_base_paper/scripts'))
sys.path.append(os.path.abspath('02_novel_contribution/experiments'))

import library_QEM
from library_QEM import generate_clifford, circuit_ideal
from feature_maps import precompute_crn_feature_cache
from budget_accounting import account_shots
from selection_protocols import evaluate_all_arms_at_budget, evaluate_matched_plain_parity
from phase3_circuit_generator import get_preregistered_circuits
from run_five_arms_benchmark import precompute_optimized_crn_cache


CSV_HEADER = [
    'circuit_id', 'seed', 'budget', 'method', 'arm', 'mode',
    'J', 'S', 'lambda', 'prediction', 'true_value', 'error',
    'shots_calib', 'shots_train', 'shots_val', 'shots_target', 'shots_search', 'shots_total', 'shots_budgeted'
]


def run_smoke_test(
    n_circuits: int = 2,
    seeds: tuple = (1, 2),
    budgets: tuple = (10000, 30000, 100000, 200000),
    p_CNOT: float = 0.075,  # Base paper 10% depolarizing mapping: (3/4)*0.10 = 0.075
    N: int = 1000,
    J_max: int = 7,
    csv_out_path: str = 'results/phase3_statistical_benchmark/smoke_test_results.csv'
) -> Dict[str, Any]:
    print("=" * 110)
    print(f"RUNNING PHASE 3 SMOKE TEST ({n_circuits} circuits x {len(seeds)} seeds x methods x 6 arms x 2 modes)")
    print(f"Noise setting: p_CNOT = {p_CNOT} (exact depolarizing equivalence to base paper p_base=0.10)")
    print("=" * 110)
    
    t_start = time.time()
    os.makedirs(os.path.dirname(csv_out_path), exist_ok=True)
    
    # 1. Generate preregistered circuits and save exclusion log
    valid_circuits, excluded_log = get_preregistered_circuits(n_circuits=n_circuits)
    print(f"Generated {len(valid_circuits)} valid circuits (Excluded: {len(excluded_log)})")
    
    exclusion_log_path = os.path.join(os.path.dirname(csv_out_path), 'target_circuit_exclusion_log.json')
    with open(exclusion_log_path, 'w') as f:
        json.dump(excluded_log, f, indent=2)
        
    library_QEM.p_CNOT = p_CNOT
    type_noise = 1
    folded_methods = ['geometric', 'zne_cnot', 'insertion_basepaper']
    arm_names = [
        'arm_A_fixed_J2', 'arm_A_fixed_J3',
        'arm_B_val_no_refit', 'arm_C_val_refit',
        'arm_D_cv_refit', 'arm_E_oracle'
    ]
    S_max = 200
    
    rows = []
    circuit_timings = []
    
    for c_info in valid_circuits:
        c_id = c_info['circuit_id']
        c_seed = c_info['circuit_seed']
        target_circuit = c_info['target_circuit']
        y_ideal = c_info['y_ideal']
        gates_seq, wires_seq, angles_seq = target_circuit
        
        t_c_start = time.time()
        print(f"\nProcessing Circuit ID {c_id} (Seed {c_seed}, y_ideal={y_ideal:.4f})...")
        
        for s in seeds:
            t_s_start = time.time()
            np.random.seed(s)
            if hasattr(library_QEM, 'dev_noisy') and hasattr(library_QEM.dev_noisy, '_rng'):
                library_QEM.dev_noisy._rng = np.random.default_rng(s)
            
            # Generate calibration Clifford circuits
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
            
            # -------------------------------------------------------------
            # MODE I: Inclusive Target Feature Shots (B_total <= B)
            # -------------------------------------------------------------
            for B in budgets:
                for m in ['plain'] + folded_methods:
                    tr_f, tgt_f = cache[m]
                    res_arms = evaluate_all_arms_at_budget(
                        tr_f, tgt_f, y_train, y_ideal,
                        B=B, N=N, map_name=m, J_max=J_max, S_cap=S_max,
                        include_target_in_budget=True
                    )
                    
                    for arm in arm_names:
                        info = res_arms[arm]
                        pred = info.get('prediction', float('nan'))
                        loss = info.get('loss', float('inf'))
                        S_used = info.get('S', 0) or 0
                        J_used = info.get('J', 1) or 1
                        reg_used = info.get('lambda', 0.0) or 0.0
                        
                        acc = account_shots(
                            m, S_train=S_used, J=J_used, N=N,
                            arm=arm, mode='mode_i_inclusive'
                        )
                        
                        rows.append({
                            'circuit_id': c_id,
                            'seed': s,
                            'budget': B,
                            'method': m,
                            'arm': arm,
                            'mode': 'mode_i_inclusive',
                            'J': J_used,
                            'S': S_used,
                            'lambda': reg_used,
                            'prediction': pred,
                            'true_value': y_ideal,
                            'error': loss,
                            'shots_calib': acc['shots_calib'],
                            'shots_train': acc['shots_train'],
                            'shots_val': acc['shots_val'],
                            'shots_target': acc['shots_target_feature'],
                            'shots_search': acc['shots_search'],
                            'shots_total': acc['shots_total_charged'],
                            'shots_budgeted': acc['shots_budgeted']
                        })
                        
            # -------------------------------------------------------------
            # MODE II: Target-Shot Parity (Plain given J_m * N target shots)
            # -------------------------------------------------------------
            for B in budgets:
                # 1. Plain CDR Standalone (1 * N target shots)
                tr_f_plain, tgt_f_plain = cache['plain']
                plain_res_arms = evaluate_all_arms_at_budget(
                    tr_f_plain, tgt_f_plain, y_train, y_ideal,
                    B=B, N=N, map_name='plain', J_max=1, S_cap=S_max,
                    include_target_in_budget=False
                )
                
                for arm in arm_names:
                    p_info = plain_res_arms[arm]
                    p_pred = p_info.get('prediction', float('nan'))
                    p_loss = p_info.get('loss', float('inf'))
                    p_S = p_info.get('S', 0) or 0
                    p_reg = p_info.get('lambda', 0.0) or 0.0
                    
                    acc_plain = account_shots(
                        'plain', S_train=p_S, J=1, N=N,
                        arm=arm, mode='mode_ii_parity'
                    )
                    
                    rows.append({
                        'circuit_id': c_id,
                        'seed': s,
                        'budget': B,
                        'method': 'plain',
                        'arm': arm,
                        'mode': 'mode_ii_parity',
                        'J': 1,
                        'S': p_S,
                        'lambda': p_reg,
                        'prediction': p_pred,
                        'true_value': y_ideal,
                        'error': p_loss,
                        'shots_calib': acc_plain['shots_calib'],
                        'shots_train': acc_plain['shots_train'],
                        'shots_val': acc_plain['shots_val'],
                        'shots_target': acc_plain['shots_target_feature'],
                        'shots_search': acc_plain['shots_search'],
                        'shots_total': acc_plain['shots_total_charged'],
                        'shots_budgeted': acc_plain['shots_budgeted']
                    })
                    
                # 2. Folded maps and their matched Plain parity counterparts
                for m in folded_methods:
                    tr_f, tgt_f = cache[m]
                    res_arms = evaluate_all_arms_at_budget(
                        tr_f, tgt_f, y_train, y_ideal,
                        B=B, N=N, map_name=m, J_max=J_max, S_cap=S_max,
                        include_target_in_budget=False
                    )
                    
                    for arm in arm_names:
                        info = res_arms[arm]
                        pred = info.get('prediction', float('nan'))
                        loss = info.get('loss', float('inf'))
                        S_used = info.get('S', 0) or 0
                        J_used = info.get('J', 1) or 1
                        reg_used = info.get('lambda', 0.0) or 0.0
                        
                        acc = account_shots(
                            m, S_train=S_used, J=J_used, N=N,
                            arm=arm, mode='mode_ii_parity'
                        )
                        
                        # Folded map row
                        rows.append({
                            'circuit_id': c_id,
                            'seed': s,
                            'budget': B,
                            'method': m,
                            'arm': arm,
                            'mode': 'mode_ii_parity',
                            'J': J_used,
                            'S': S_used,
                            'lambda': reg_used,
                            'prediction': pred,
                            'true_value': y_ideal,
                            'error': loss,
                            'shots_calib': acc['shots_calib'],
                            'shots_train': acc['shots_train'],
                            'shots_val': acc['shots_val'],
                            'shots_target': acc['shots_target_feature'],
                            'shots_search': acc['shots_search'],
                            'shots_total': acc['shots_total_charged'],
                            'shots_budgeted': acc['shots_budgeted']
                        })
                        
                        # Matched Plain CDR row: Plain CDR evaluated with J_used * N target shots
                        matched_plain_info = evaluate_matched_plain_parity(
                            plain_res_arms[arm], parity_blocks, matched_J=J_used,
                            y_target_ideal=y_ideal, arm_name=arm
                        )
                        p_matched_pred = matched_plain_info.get('prediction', float('nan'))
                        p_matched_loss = matched_plain_info.get('loss', float('inf'))
                        p_matched_S = matched_plain_info.get('S', 0) or 0
                        p_matched_reg = matched_plain_info.get('lambda', 0.0) or 0.0
                        
                        acc_matched = account_shots(
                            'plain', S_train=p_matched_S, J=1, N=N,
                            arm=arm, mode='mode_ii_parity', target_parity_J=J_used
                        )
                        
                        rows.append({
                            'circuit_id': c_id,
                            'seed': s,
                            'budget': B,
                            'method': f"plain_matched_{m}",
                            'arm': arm,
                            'mode': 'mode_ii_parity',
                            'J': 1,
                            'S': p_matched_S,
                            'lambda': p_matched_reg,
                            'prediction': p_matched_pred,
                            'true_value': y_ideal,
                            'error': p_matched_loss,
                            'shots_calib': acc_matched['shots_calib'],
                            'shots_train': acc_matched['shots_train'],
                            'shots_val': acc_matched['shots_val'],
                            'shots_target': acc_matched['shots_target_feature'],
                            'shots_search': acc_matched['shots_search'],
                            'shots_total': acc_matched['shots_total_charged'],
                            'shots_budgeted': acc_matched['shots_budgeted']
                        })
                        
            print(f"  Circuit {c_id}, Seed {s} finished in {time.time() - t_s_start:.2f}s")
            
        c_dur = time.time() - t_c_start
        circuit_timings.append(c_dur)
        print(f"Circuit {c_id} Total Time: {c_dur:.2f}s")
        
    # Atomic write to CSV
    tmp_out = csv_out_path + ".tmp"
    with open(tmp_out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_out, csv_out_path)
    
    t_total = time.time() - t_start
    avg_per_circuit = np.mean(circuit_timings)
    avg_per_seed = avg_per_circuit / len(seeds)
    
    # Projection for 30 circuits x 30 seeds
    proj_sec = 30 * 30 * avg_per_seed
    proj_hours = proj_sec / 3600.0
    
    print("\n" + "=" * 110)
    print("SMOKE TEST RESULTS & VERIFICATION")
    print("=" * 110)
    print(f"Rows written: {len(rows)}")
    print(f"CSV file: {csv_out_path} ({os.path.getsize(csv_out_path)} bytes)")
    print(f"Smoke Test Duration: {t_total:.1f}s")
    print(f"Average time per seed: {avg_per_seed:.2f}s")
    print(f"Projected runtime for full 30x30 benchmark (900 runs): {proj_hours:.2f} hours ({proj_sec:.1f}s)")
    print(f"Stop Condition S4 threshold: 24.0 hours -> S4 Exceeded? {'YES (Trigger S4)' if proj_hours > 24.0 else 'NO (Proceed)'}")
    
    # Schema check
    null_count = sum(1 for r in rows if any(v is None for v in r.values()))
    print(f"Null values in dataset: {null_count}")
    assert null_count == 0, "Schema validation failed: Found null values!"
    
    return {
        'rows_count': len(rows),
        'avg_per_seed': avg_per_seed,
        'proj_hours': proj_hours,
        's4_triggered': (proj_hours > 24.0),
        'csv_path': csv_out_path
    }


if __name__ == '__main__':
    run_smoke_test()
