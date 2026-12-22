"""
Budget Accounting Module for Clifford Data Regression (CDR)
Phase 1 Requirements:
1. Strict component breakdown:
     - shots_train = S_train * K_m(J) * N
     - shots_val = S_val * K_m(J) * N
     - shots_target_feature = K_target * N
     - shots_hyperparameter_search: 0 under single-measurement caching (data measured once, sliced across candidate J)
2. Two Reporting Modes:
     - Mode (i): Total budget includes target shots:
         B_total = (S + 1) * K_m(J) * N <= B  ===>  S = floor(B / (K_m(J) * N)) - 1
     - Mode (ii): Target-shot parity:
         Plain CDR is allocated J * N target shots to match folded map target precision.
3. Verification functions to enforce that data reuse across candidate J does not double-count quantum shots.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np


def get_quantum_circuit_count(map_name: str, J: int = 1) -> int:
    """
    Returns K_m(J): physical noisy quantum circuits executed per sample.
    - Plain CDR: K_plain = 1
    - Folded CDR (Geometric, ZNE-CNOT, Base-Paper Insertion): K_folded = J
    """
    name = map_name.lower().replace('-', '_')
    if name in ('plain', 'vanilla'):
        return 1
    elif name in ('geometric', 'zne_cnot', 'zne', 'insertion_zne', 'insertion', 'insertion_basepaper', 'insertion_standalone'):
        return int(J)
    else:
        raise ValueError(f"Unknown feature map name: {map_name}")


def get_feature_dimension(map_name: str, J: int = 1) -> int:
    """
    Returns feature vector dimension (including classical bias scalar at index 0).
    - Plain CDR: 2
    - Folded maps: J + 1
    """
    name = map_name.lower().replace('-', '_')
    if name in ('plain', 'vanilla'):
        return 2
    elif name in ('geometric', 'zne_cnot', 'zne', 'insertion_zne', 'insertion', 'insertion_basepaper', 'insertion_standalone'):
        return int(J) + 1
    else:
        raise ValueError(f"Unknown feature map name: {map_name}")


def account_shots(
    map_name: str,
    S_train: int,
    J: int = 1,
    N: int = 1000,
    S_val: int = 0,
    arm: str = 'arm_C_val_refit',
    mode: str = 'mode_i_inclusive',
    target_parity_J: Optional[int] = None,
    plain_target_parity_J: Optional[int] = None
) -> Dict[str, int]:
    """
    Computes detailed quantum shot expenditures.
    
    Parameters:
      - map_name: 'plain', 'geometric', 'zne_cnot', 'insertion_basepaper'
      - S_train: training circuit sample size (or S_tr for Arm B)
      - J: degree / scale factor
      - N: shots per circuit execution (default: 1000)
      - S_val: validation circuit sample size (default: 0)
      - arm: selection arm ('arm_A_fixed_J2', 'arm_B_val_no_refit', 'arm_C_val_refit', etc.)
      - mode: 'mode_i_inclusive' (or 'inclusive_target') vs 'mode_ii_parity' (or 'target_parity')
      - target_parity_J: If set, awards target_parity_J * N target shots (for matched Plain Mode II).
    
    Guarantees:
      - shots_calib: total physical calibration shots = (S_train + S_val) * K * N.
      - shots_train: calibration shots directly used in final model training.
          In Arm B: S_tr * K * N.
          In Arms A, C, D, E: all S * K * N calibration samples are used.
      - shots_val: calibration shots assigned to validation role.
          In Arm B: S_val * K * N.
          In Arms C, D: S_val * K * N during selection, but reused in final refit (zero double counting).
          In Arm A: 0.
      - shots_target: physical measurement shots dedicated to target circuit feature evaluation.
          Folded maps: J * N.
          Plain standalone: 1 * N.
          Plain Mode II parity: target_parity_J * N.
      - shots_search: 0 (enforcing that candidate hyperparameter search slices cached arrays; 0 extra shots).
      - shots_total: total physical quantum processor executions = shots_calib + shots_target.
          (Never silently omits target shots in Mode II).
      - shots_budgeted: the quantity bounded by budget ceiling B:
          Mode (i): shots_total (calib + target) <= B.
          Mode (ii): shots_calib <= B.
    """
    K = get_quantum_circuit_count(map_name, J)
    S_total_calib = S_train + S_val
    shots_calib = int(S_total_calib * K * N)
    
    arm_clean = arm.lower().replace('-', '_')
    if 'arm_b' in arm_clean:
        shots_train_used = int(S_train * K * N)
        shots_val_used = int(S_val * K * N)
    else:
        # Arms A, C, D, E: all S circuits are used in final fit
        shots_train_used = int(S_total_calib * K * N)
        shots_val_used = int(S_val * K * N) if S_val > 0 else 0
        
    # Target feature shot allocation
    if target_parity_J is None and plain_target_parity_J is not None:
        target_parity_J = plain_target_parity_J
    name = map_name.lower().replace('-', '_')
    if target_parity_J is not None:
        shots_target = int(target_parity_J * N)
    elif name in ('plain', 'vanilla'):
        shots_target = int(1 * N)
    else:
        shots_target = int(K * N)
        
    shots_search = 0  # Reuses precomputed cache via slicing; zero extra device shots
    
    # Total physical shots executed on quantum hardware
    shots_total = shots_calib + shots_target
    
    # Budgeted shots constrained by ceiling B
    mode_clean = mode.lower().replace('-', '_')
    if mode_clean in ('mode_i_inclusive', 'inclusive_target', 'mode_iii_neyman'):
        shots_budgeted = shots_total
    else:
        shots_budgeted = shots_calib
        
    return {
        'K_m': K,
        'shots_calib': shots_calib,
        'shots_train': shots_train_used,
        'shots_val': shots_val_used,
        'shots_target_feature': shots_target,
        'shots_search': shots_search,
        'shots_total_charged': shots_total,  # Total physical shots
        'shots_budgeted': shots_budgeted     # Quantity constrained by B
    }


def max_feasible_S(
    B: int,
    N: int,
    map_name: str,
    J: int = 1,
    S_cap: Optional[int] = None,
    include_target_in_budget: bool = False
) -> int:
    """
    Computes S feasible under budget constraint B.
    - If include_target_in_budget=False: S = floor(B / (K_m(J) * N))
    - If include_target_in_budget=True:  S = floor(B / (K_m(J) * N)) - 1
    """
    K = get_quantum_circuit_count(map_name, J)
    denom = K * N
    if denom <= 0:
        return 0
        
    if include_target_in_budget:
        S = (B // denom) - 1
    else:
        S = B // denom
        
    S = max(0, S)
    if S_cap is not None:
        S = min(S, S_cap)
    return int(S)


def slice_cached_features(
    cached_train: np.ndarray,
    cached_target: np.ndarray,
    S: int,
    J: int,
    map_name: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slices precomputed feature matrices for smaller S and J without re-measuring quantum circuits.
    cached_train shape: (S_max, K_max)
    cached_target shape: (K_max,)
    Enforces data reuse across candidate J without double-counting.
    """
    dim = get_feature_dimension(map_name, J)
    X = cached_train[:S, :dim]
    target_feat = cached_target[:dim]
    return X, target_feat
