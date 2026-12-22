"""
Five-Arm Selection Protocol Engine for Clifford Data Regression (CDR)
Phase 2 Implementation:
  Arm A: Fixed-config (no selection: Plain J=1; folded maps at fixed J=2 and fixed J=3, lambda=1e-3).
  Arm B: Validation-selected on 80/20 split, NO refit (old protocol, for comparison).
  Arm C: Validation-selected on 80/20 split, then REFIT on all S training circuits (PRIMARY RESULT).
  Arm D: 5-fold cross-validation, then REFIT on all S training circuits (PRIMARY RESULT).
  Arm E: Oracle (min over configs against the true target, NOT DEPLOYABLE UPPER BOUND).

Rules:
- Selection never touches the target circuit's true value in Arms A, B, C, D.
  Hyperparameters (S, J, lambda) are selected strictly on calibration data.
- Equal tuning freedom: Plain CDR is given the identical lambda grid:
  [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1] and the identical set of candidate sample counts S
  in Arms B-E. Plain is never restricted to a single fixed lambda or single S.
- Validation and CV shots count toward budget B (they come out of the S circuits).
  Zero extra measurements for selection.
- Slicing from cached arrays guarantees data measured once, reused across candidate J.
- Dual budget modes:
    Mode (i): Target shots included in budget (B_total = (S + 1) * K_m * N <= B).
    Mode (ii): Target-shot parity (Plain CDR given J * N target shots).
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from numpy.linalg import inv

from budget_accounting import (
    get_quantum_circuit_count,
    get_feature_dimension,
    slice_cached_features,
    max_feasible_S
)

LAMBDA_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def fit_ridge_model(X: np.ndarray, y: np.ndarray, reg: float = 1e-3) -> np.ndarray:
    """Solves regularized least-squares: w = (X^T X + reg * I)^(-1) X^T y."""
    K = X.shape[1]
    A = inv(X.T @ X + reg * np.identity(K))
    return A @ X.T @ y


def evaluate_target_prediction(weights: np.ndarray, target_feat: np.ndarray, y_ideal: float) -> Tuple[float, float]:
    """Computes prediction and absolute error on the target circuit. Returns (pred, abs_error)."""
    pred = float(np.dot(weights, target_feat))
    loss = abs(y_ideal - pred)
    return pred, loss


def evaluate_target_error(weights: np.ndarray, target_feat: np.ndarray, y_ideal: float) -> float:
    """Computes absolute error on the target circuit."""
    _, loss = evaluate_target_prediction(weights, target_feat, y_ideal)
    return loss


def get_candidate_configs(
    B: int,
    N: int,
    map_name: str,
    J_max: int = 15,
    S_cap: Optional[int] = None,
    include_target_in_budget: bool = False,
    min_S: int = 5,
    enforce_dof: bool = False,
    min_S_folded: int = 10,
) -> List[Tuple[int, int, float]]:
    """
    Generates all candidate (S, J, lambda) configurations under budget B.
    - When J_max == 1 for Plain CDR (phase 3 uncapped protocol), Plain uses its full feasible
      S_max = floor(B/N) - delta_target and sweeps all lambdas in LAMBDA_GRID.
    - When enforce_dof=True, folded configurations (J >= 2) require S >= max(min_S_folded, 2 * (J + 1))
      to ensure at least 2 samples per model parameter and S_val >= 2 on 80/20 splits.
    """
    configs = []
    name = map_name.lower().replace('-', '_')
    if name in ('plain', 'vanilla'):
        candidate_S_set = set()
        if J_max > 1:
            for j_cand in range(1, J_max + 1):
                s_cand = max_feasible_S(B, N, 'geometric', j_cand, S_cap=S_cap, include_target_in_budget=include_target_in_budget)
                if s_cand >= min_S:
                    candidate_S_set.add(s_cand)
        s_max_plain = max_feasible_S(B, N, 'plain', 1, S_cap=S_cap, include_target_in_budget=include_target_in_budget)
        if s_max_plain >= min_S:
            candidate_S_set.add(s_max_plain)

        for s in sorted(list(candidate_S_set), reverse=True):
            for reg in LAMBDA_GRID:
                configs.append((s, 1, reg))
    else:
        for J in range(1, J_max + 1):
            s = max_feasible_S(B, N, map_name, J, S_cap=S_cap, include_target_in_budget=include_target_in_budget)
            req_S = max(min_S_folded, 2 * (J + 1)) if (enforce_dof and J >= 2) else min_S
            if s >= req_S:
                for reg in LAMBDA_GRID:
                    configs.append((s, J, reg))
    return configs


def run_arm_A_fixed(
    cached_train: np.ndarray,
    cached_target: np.ndarray,
    y_train: np.ndarray,
    y_target_ideal: float,
    B: int,
    N: int,
    map_name: str,
    fixed_J: int = 2,
    reg: float = 1e-3,
    S_cap: Optional[int] = None,
    include_target_in_budget: bool = False,
    target_parity_blocks: Optional[np.ndarray] = None,
    parity_J: Optional[int] = None
) -> Dict[str, Any]:
    """Arm A: Fixed-config, no selection (Plain J=1; folded maps at fixed J=2 or J=3)."""
    name = map_name.lower().replace('-', '_')
    J = 1 if name in ('plain', 'vanilla') else fixed_J
    S = max_feasible_S(B, N, map_name, J, S_cap=S_cap, include_target_in_budget=include_target_in_budget)
    if S < 2:
        return {'prediction': None, 'loss': float('inf'), 'S': S, 'J': J, 'lambda': reg, 'weights': None}
        
    X, target_f = slice_cached_features(cached_train, cached_target, S, J, map_name)
    if target_parity_blocks is not None and name in ('plain', 'vanilla'):
        pJ = max(1, parity_J if parity_J is not None else fixed_J)
        target_f = np.array([1.0, float(np.mean(target_parity_blocks[:pJ]))])
        
    yt = y_train[:S]
    try:
        w = fit_ridge_model(X, yt, reg)
        pred, loss = evaluate_target_prediction(w, target_f, y_target_ideal)
        return {'prediction': pred, 'loss': loss, 'S': S, 'J': J, 'lambda': reg, 'weights': w}
    except Exception:
        return {'prediction': None, 'loss': float('inf'), 'S': S, 'J': J, 'lambda': reg, 'weights': None}


# -----------------------------------------------------------------------------
# Target-Isolated Selection Routines (Arms B, C, D)
# These functions do NOT accept or use y_target_ideal or target features.
# -----------------------------------------------------------------------------

def select_config_arm_B(
    cached_train: np.ndarray,
    y_train: np.ndarray,
    candidates: List[Tuple[int, int, float]],
    map_name: str,
    val_ratio: float = 0.20
) -> Tuple[Optional[Tuple[int, int, float]], Optional[np.ndarray], float]:
    """
    Selects (S, J, lambda) minimizing MAE on 20% validation split.
    CRITICAL: Does NOT take, read, or touch target features or y_target_ideal.
    Returns: (best_config, best_weights_val_only, best_val_loss).
    """
    best_val_loss = float('inf')
    best_config = None
    best_w_val = None
    
    for (S, J, reg) in candidates:
        if S < 5:
            continue
        dim = get_feature_dimension(map_name, J)
        X = cached_train[:S, :dim]
        yt = y_train[:S]
        
        S_tr = max(2, int(np.floor((1.0 - val_ratio) * S)))
        S_val = S - S_tr
        if S_val < 1:
            S_tr = S - 1
            S_val = 1
            
        X_tr, yt_tr = X[:S_tr], yt[:S_tr]
        X_val, yt_val = X[S_tr:], yt[S_tr:]
        
        try:
            w_tr = fit_ridge_model(X_tr, yt_tr, reg)
            preds_val = np.dot(X_val, w_tr)
            val_mae = float(np.mean(np.abs(yt_val - preds_val)))
            if np.isfinite(val_mae) and val_mae < best_val_loss:
                best_val_loss = val_mae
                best_config = (S, J, reg)
                best_w_val = w_tr
        except Exception:
            continue
            
    return best_config, best_w_val, best_val_loss


def select_config_arm_C(
    cached_train: np.ndarray,
    y_train: np.ndarray,
    candidates: List[Tuple[int, int, float]],
    map_name: str,
    val_ratio: float = 0.20
) -> Tuple[Optional[Tuple[int, int, float]], float]:
    """
    Selects (S, J, lambda) minimizing MAE on 20% validation split.
    CRITICAL: Does NOT take, read, or touch target features or y_target_ideal.
    Returns: (best_config, best_val_loss).
    """
    best_config, _, best_val_loss = select_config_arm_B(
        cached_train, y_train, candidates, map_name, val_ratio=val_ratio
    )
    return best_config, best_val_loss


def select_config_arm_D(
    cached_train: np.ndarray,
    y_train: np.ndarray,
    candidates: List[Tuple[int, int, float]],
    map_name: str,
    K_folds: int = 5
) -> Tuple[Optional[Tuple[int, int, float]], float]:
    """
    Selects (S, J, lambda) minimizing 5-fold cross-validation MAE.
    CRITICAL: Does NOT take, read, or touch target features or y_target_ideal.
    Returns: (best_config, best_cv_loss).
    """
    best_cv_loss = float('inf')
    best_config = None
    
    # Pre-group candidates by (S, J) to partition folds once per (S, J)
    sj_groups: Dict[Tuple[int, int], List[float]] = {}
    for (S, J, reg) in candidates:
        if S < K_folds:
            continue
        sj_groups.setdefault((S, J), []).append(reg)
        
    for (S, J), regs in sj_groups.items():
        dim = get_feature_dimension(map_name, J)
        X = cached_train[:S, :dim]
        yt = y_train[:S]
        
        indices = np.arange(S)
        fold_sizes = np.full(K_folds, S // K_folds, dtype=int)
        fold_sizes[:S % K_folds] += 1
        current = 0
        folds = []
        for fsize in fold_sizes:
            folds.append(indices[current:current + fsize])
            current += fsize
            
        for reg in regs:
            fold_losses = []
            for k in range(K_folds):
                val_idx = folds[k]
                tr_idx = np.setdiff1d(indices, val_idx)
                X_tr, yt_tr = X[tr_idx], yt[tr_idx]
                X_val, yt_val = X[val_idx], yt[val_idx]
                try:
                    w_k = fit_ridge_model(X_tr, yt_tr, reg)
                    preds_val = np.dot(X_val, w_k)
                    fold_losses.append(float(np.mean(np.abs(yt_val - preds_val))))
                except Exception:
                    break
            if len(fold_losses) == K_folds:
                mean_cv = float(np.mean(fold_losses))
                if np.isfinite(mean_cv) and mean_cv < best_cv_loss:
                    best_cv_loss = mean_cv
                    best_config = (S, J, reg)
                    
    return best_config, best_cv_loss


def select_config_arm_F_loocv(
    cached_train: np.ndarray,
    y_train: np.ndarray,
    candidates: List[Tuple[int, int, float]],
    map_name: str,
) -> Tuple[Optional[Tuple[int, int, float]], float]:
    """
    Selects (S, J, lambda) minimizing exact Leave-One-Out Cross-Validation (LOOCV) MAE
    via the hat-matrix identity e_i^{LOO} = (y_i - (Xw)_i) / (1 - H_{ii}).
    CRITICAL: Does NOT take, read, or touch target features or y_target_ideal.
    """
    best_loo_loss = float('inf')
    best_config = None

    sj_groups: Dict[Tuple[int, int], List[float]] = {}
    for (S, J, reg) in candidates:
        if S < max(3, J + 2):
            continue
        sj_groups.setdefault((S, J), []).append(reg)

    for (S, J), regs in sj_groups.items():
        dim = get_feature_dimension(map_name, J)
        X = cached_train[:S, :dim]
        yt = y_train[:S]
        eye_k = np.identity(dim)

        for reg in regs:
            try:
                A = inv(X.T @ X + reg * eye_k)
                w_full = A @ (X.T @ yt)
                preds = X @ w_full
                # Exact diagonal of hat matrix H = X A X^T
                h_diag = np.sum((X @ A) * X, axis=1)
                denom = 1.0 - h_diag
                if np.any(denom <= 1e-8):
                    continue
                loo_errors = np.abs((yt - preds) / denom)
                mean_loo = float(np.mean(loo_errors))
                if np.isfinite(mean_loo) and mean_loo < best_loo_loss:
                    best_loo_loss = mean_loo
                    best_config = (S, J, reg)
            except Exception:
                continue

    return best_config, best_loo_loss


def allocate_neyman_target_shots(weights: np.ndarray, total_target_shots: int) -> np.ndarray:
    """
    Allocates `total_target_shots` (= J * N) across the J measured target features
    in proportion to |w_j| (j = 1..J) prior to measuring the target circuit.
    Guarantees integer counts >= 1 summing strictly to `total_target_shots`.
    """
    w_meas = np.abs(np.asarray(weights[1:], dtype=float))
    J = len(w_meas)
    if J == 0:
        return np.array([], dtype=int)
    if J == 1 or np.sum(w_meas) <= 1e-12:
        base = total_target_shots // J
        rem = total_target_shots - base * J
        alloc = np.full(J, base, dtype=int)
        alloc[:rem] += 1
        return alloc

    # Guarantee at least 10 shots per configuration (if budget allows) to avoid zero-shot degeneracy
    min_per = min(10, max(1, total_target_shots // (2 * J)))
    remaining = total_target_shots - min_per * J
    probs = w_meas / np.sum(w_meas)
    raw_extra = probs * remaining
    alloc = min_per + np.floor(raw_extra).astype(int)
    diff = int(total_target_shots - np.sum(alloc))
    if diff > 0:
        fracs = raw_extra - np.floor(raw_extra)
        top_idx = np.argsort(-fracs)[:diff]
        alloc[top_idx] += 1
    elif diff < 0:
        idx_max = int(np.argmax(alloc))
        alloc[idx_max] += diff
    return alloc


# -----------------------------------------------------------------------------
# End-to-End Execution Routines for Arms B, C, D, E
# -----------------------------------------------------------------------------

def run_arm_B_val_no_refit(
    cached_train: np.ndarray,
    cached_target: np.ndarray,
    y_train: np.ndarray,
    y_target_ideal: float,
    candidates: List[Tuple[int, int, float]],
    map_name: str,
    val_ratio: float = 0.20,
    target_parity_blocks: Optional[np.ndarray] = None,
    parity_J: Optional[int] = None
) -> Dict[str, Any]:
    """Arm B: Validation-selected, no refit (evaluates 80% fit on target circuit)."""
    best_config, best_w_val, best_val_loss = select_config_arm_B(
        cached_train, y_train, candidates, map_name, val_ratio=val_ratio
    )
    if best_config is None or best_w_val is None:
        return {'prediction': None, 'loss': float('inf'), 'S': None, 'J': None, 'lambda': None, 'val_loss': None, 'weights': None}
        
    S_sel, J_sel, reg_sel = best_config
    dim = get_feature_dimension(map_name, J_sel)
    target_f = cached_target[:dim].copy()
    name = map_name.lower().replace('-', '_')
    if target_parity_blocks is not None and name in ('plain', 'vanilla'):
        pJ = max(1, parity_J if parity_J is not None else J_sel)
        target_f = np.array([1.0, float(np.mean(target_parity_blocks[:pJ]))])
        
    pred, loss = evaluate_target_prediction(best_w_val, target_f, y_target_ideal)
    return {
        'prediction': pred,
        'loss': loss,
        'S': S_sel,
        'J': J_sel,
        'lambda': reg_sel,
        'val_loss': best_val_loss,
        'weights': best_w_val
    }


def run_arm_C_val_refit(
    cached_train: np.ndarray,
    cached_target: np.ndarray,
    y_train: np.ndarray,
    y_target_ideal: float,
    candidates: List[Tuple[int, int, float]],
    map_name: str,
    val_ratio: float = 0.20,
    target_parity_blocks: Optional[np.ndarray] = None,
    parity_J: Optional[int] = None
) -> Dict[str, Any]:
    """Arm C: Validation-selected, then REFIT on all S training circuits (PRIMARY RESULT)."""
    best_config, best_val_loss = select_config_arm_C(
        cached_train, y_train, candidates, map_name, val_ratio=val_ratio
    )
    if best_config is None:
        return {'prediction': None, 'loss': float('inf'), 'S': None, 'J': None, 'lambda': None, 'val_loss': None, 'weights': None}
        
    S_sel, J_sel, reg_sel = best_config
    dim = get_feature_dimension(map_name, J_sel)
    X_full = cached_train[:S_sel, :dim]
    target_f = cached_target[:dim].copy()
    name = map_name.lower().replace('-', '_')
    if target_parity_blocks is not None and name in ('plain', 'vanilla'):
        pJ = max(1, parity_J if parity_J is not None else J_sel)
        target_f = np.array([1.0, float(np.mean(target_parity_blocks[:pJ]))])
        
    yt_full = y_train[:S_sel]
    try:
        w_refit = fit_ridge_model(X_full, yt_full, reg_sel)
        pred, loss = evaluate_target_prediction(w_refit, target_f, y_target_ideal)
        return {
            'prediction': pred,
            'loss': loss,
            'S': S_sel,
            'J': J_sel,
            'lambda': reg_sel,
            'val_loss': best_val_loss,
            'weights': w_refit
        }
    except Exception:
        return {'prediction': None, 'loss': float('inf'), 'S': S_sel, 'J': J_sel, 'lambda': reg_sel, 'val_loss': best_val_loss, 'weights': None}


def run_arm_D_cv_refit(
    cached_train: np.ndarray,
    cached_target: np.ndarray,
    y_train: np.ndarray,
    y_target_ideal: float,
    candidates: List[Tuple[int, int, float]],
    map_name: str,
    K_folds: int = 5,
    target_parity_blocks: Optional[np.ndarray] = None,
    parity_J: Optional[int] = None
) -> Dict[str, Any]:
    """Arm D: 5-fold cross-validation, then REFIT on all S training circuits (PRIMARY RESULT)."""
    best_config, best_cv_loss = select_config_arm_D(
        cached_train, y_train, candidates, map_name, K_folds=K_folds
    )
    if best_config is None:
        return {'prediction': None, 'loss': float('inf'), 'S': None, 'J': None, 'lambda': None, 'cv_loss': None, 'weights': None}
        
    S_sel, J_sel, reg_sel = best_config
    dim = get_feature_dimension(map_name, J_sel)
    X_full = cached_train[:S_sel, :dim]
    target_f = cached_target[:dim].copy()
    name = map_name.lower().replace('-', '_')
    if target_parity_blocks is not None and name in ('plain', 'vanilla'):
        pJ = max(1, parity_J if parity_J is not None else J_sel)
        target_f = np.array([1.0, float(np.mean(target_parity_blocks[:pJ]))])
        
    yt_full = y_train[:S_sel]
    try:
        w_refit = fit_ridge_model(X_full, yt_full, reg_sel)
        pred, loss = evaluate_target_prediction(w_refit, target_f, y_target_ideal)
        return {
            'prediction': pred,
            'loss': loss,
            'S': S_sel,
            'J': J_sel,
            'lambda': reg_sel,
            'cv_loss': best_cv_loss,
            'weights': w_refit
        }
    except Exception:
        return {'prediction': None, 'loss': float('inf'), 'S': S_sel, 'J': J_sel, 'lambda': reg_sel, 'cv_loss': best_cv_loss, 'weights': None}


def run_arm_F_loocv_refit(
    cached_train: np.ndarray,
    cached_target: np.ndarray,
    y_train: np.ndarray,
    y_target_ideal: float,
    candidates: List[Tuple[int, int, float]],
    map_name: str,
    target_parity_blocks: Optional[np.ndarray] = None,
    parity_J: Optional[int] = None
) -> Dict[str, Any]:
    """Arm F: Exact Leave-One-Out CV, then REFIT on all S training circuits."""
    best_config, best_loo_loss = select_config_arm_F_loocv(
        cached_train, y_train, candidates, map_name
    )
    if best_config is None:
        return {'prediction': None, 'loss': float('inf'), 'S': None, 'J': None, 'lambda': None, 'loocv_loss': None, 'weights': None}

    S_sel, J_sel, reg_sel = best_config
    dim = get_feature_dimension(map_name, J_sel)
    X_full = cached_train[:S_sel, :dim]
    target_f = cached_target[:dim].copy()
    name = map_name.lower().replace('-', '_')
    if target_parity_blocks is not None and name in ('plain', 'vanilla'):
        pJ = max(1, parity_J if parity_J is not None else J_sel)
        target_f = np.array([1.0, float(np.mean(target_parity_blocks[:pJ]))])

    yt_full = y_train[:S_sel]
    try:
        w_refit = fit_ridge_model(X_full, yt_full, reg_sel)
        pred, loss = evaluate_target_prediction(w_refit, target_f, y_target_ideal)
        return {
            'prediction': pred,
            'loss': loss,
            'S': S_sel,
            'J': J_sel,
            'lambda': reg_sel,
            'loocv_loss': best_loo_loss,
            'weights': w_refit
        }
    except Exception:
        return {'prediction': None, 'loss': float('inf'), 'S': S_sel, 'J': J_sel, 'lambda': reg_sel, 'loocv_loss': best_loo_loss, 'weights': None}


def run_arm_E_oracle(
    cached_train: np.ndarray,
    cached_target: np.ndarray,
    y_train: np.ndarray,
    y_target_ideal: float,
    candidates: List[Tuple[int, int, float]],
    map_name: str,
    target_parity_blocks: Optional[np.ndarray] = None,
    parity_J: Optional[int] = None
) -> Dict[str, Any]:
    """
    Arm E: Oracle (min over configs against the true target, NOT DEPLOYABLE UPPER BOUND).
    Equal tuning freedom: Plain CDR minimizes over its full (S, lambda) candidate grid against y_target_ideal.
    """
    best_oracle_loss = float('inf')
    best_config = None
    best_pred = None
    best_w = None
    name = map_name.lower().replace('-', '_')
    
    for (S, J, reg) in candidates:
        if S < 2:
            continue
        dim = get_feature_dimension(map_name, J)
        X = cached_train[:S, :dim]
        target_f = cached_target[:dim].copy()
        if target_parity_blocks is not None and name in ('plain', 'vanilla'):
            pJ = max(1, parity_J if parity_J is not None else J)
            target_f = np.array([1.0, float(np.mean(target_parity_blocks[:pJ]))])
            
        yt = y_train[:S]
        try:
            w = fit_ridge_model(X, yt, reg)
            pred, loss = evaluate_target_prediction(w, target_f, y_target_ideal)
            if np.isfinite(loss) and loss < best_oracle_loss:
                best_oracle_loss = loss
                best_config = (S, J, reg)
                best_pred = pred
                best_w = w
        except Exception:
            continue
            
    if best_config is None:
        return {'prediction': None, 'loss': float('inf'), 'S': None, 'J': None, 'lambda': None, 'weights': None}
    S_opt, J_opt, reg_opt = best_config
    return {'prediction': best_pred, 'loss': best_oracle_loss, 'S': S_opt, 'J': J_opt, 'lambda': reg_opt, 'weights': best_w}


def evaluate_matched_plain_parity(
    plain_arm_result: Dict[str, Any],
    target_parity_blocks: np.ndarray,
    matched_J: int,
    y_target_ideal: float,
    cached_train_plain: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    plain_candidates: Optional[List[Tuple[int, int, float]]] = None,
    arm_name: str = 'arm_C_val_refit'
) -> Dict[str, Any]:
    """
    Evaluates Plain CDR under Mode II target-shot parity matched to a folded map's selected J.
    
    In Mode II (Target Shot Parity), the folded map executed J_m * N target feature shots.
    To determine whether the folded map's advantage is merely an artifact of having more target shots,
    Plain CDR is awarded an equal number of target shots: J_m * N, formed by averaging J_m independent
    N-shot blocks of the target circuit: target_f = [1.0, mean(target_parity_blocks[:J_m])].
    
    For Arms A, B, C, D:
      The training/validation protocol (which uses only calibration circuits) selects Plain's
      optimal configuration (S_plain, 1, lambda_plain) and fits weights w.
      The prediction is then evaluated on the matched target feature.
    
    For Arm E (Oracle):
      Plain sweeps its candidate grid against y_target_ideal using the matched target feature.
      
    Returns a result dict matching the arm output structure.
    """
    pJ = max(1, int(matched_J))
    
    # If Arm E (Oracle), re-run oracle search with matched target feature
    if arm_name.lower().replace('-', '_') in ('arm_e_oracle', 'oracle') and cached_train_plain is not None and y_train is not None and plain_candidates is not None:
        res = run_arm_E_oracle(
            cached_train=cached_train_plain,
            cached_target=target_parity_blocks[:1],
            y_train=y_train,
            y_target_ideal=y_target_ideal,
            candidates=plain_candidates,
            map_name='plain',
            target_parity_blocks=target_parity_blocks,
            parity_J=pJ
        )
        res['matched_J'] = pJ
        return res
        
    # For Arms A, B, C, D: evaluate existing fitted model on matched target feature
    w = plain_arm_result.get('weights')
    if w is None or not np.isfinite(plain_arm_result.get('loss', float('inf'))):
        return {
            'prediction': None,
            'loss': float('inf'),
            'S': plain_arm_result.get('S'),
            'J': 1,
            'matched_J': pJ,
            'lambda': plain_arm_result.get('lambda'),
            'val_loss': plain_arm_result.get('val_loss'),
            'cv_loss': plain_arm_result.get('cv_loss'),
            'weights': None
        }
        
    target_feat = np.array([1.0, float(np.mean(target_parity_blocks[:pJ]))])
    pred, loss = evaluate_target_prediction(w, target_feat, y_target_ideal)
    return {
        'prediction': pred,
        'loss': loss,
        'S': plain_arm_result.get('S'),
        'J': 1,
        'matched_J': pJ,
        'lambda': plain_arm_result.get('lambda'),
        'val_loss': plain_arm_result.get('val_loss'),
        'cv_loss': plain_arm_result.get('cv_loss'),
        'weights': w
    }


def evaluate_all_arms_at_budget(
    cached_train: np.ndarray,
    cached_target: np.ndarray,
    y_train: np.ndarray,
    y_target_ideal: float,
    B: int,
    N: int,
    map_name: str,
    J_max: int = 15,
    S_cap: Optional[int] = None,
    include_target_in_budget: bool = False,
    target_parity_blocks: Optional[np.ndarray] = None,
    parity_J: Optional[int] = None,
    enforce_dof: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Evaluates all selection arms (A through F) for a given method and budget."""
    name = map_name.lower().replace('-', '_')
    effective_J_max = 1 if name in ('plain', 'vanilla') else J_max
    candidates = get_candidate_configs(
        B, N, map_name, J_max=effective_J_max, S_cap=S_cap,
        include_target_in_budget=include_target_in_budget, min_S=5,
        enforce_dof=enforce_dof, min_S_folded=10,
    )

    arm_A_j2 = run_arm_A_fixed(
        cached_train, cached_target, y_train, y_target_ideal, B, N, map_name,
        fixed_J=2, reg=1e-3, S_cap=S_cap, include_target_in_budget=include_target_in_budget,
        target_parity_blocks=target_parity_blocks, parity_J=parity_J
    )
    arm_A_j3 = run_arm_A_fixed(
        cached_train, cached_target, y_train, y_target_ideal, B, N, map_name,
        fixed_J=3, reg=1e-3, S_cap=S_cap, include_target_in_budget=include_target_in_budget,
        target_parity_blocks=target_parity_blocks, parity_J=parity_J
    )
    arm_A_plain_ols = run_arm_A_fixed(
        cached_train, cached_target, y_train, y_target_ideal, B, N, 'plain',
        fixed_J=1, reg=1e-12, S_cap=S_cap, include_target_in_budget=include_target_in_budget,
        target_parity_blocks=target_parity_blocks, parity_J=parity_J
    )
    arm_B = run_arm_B_val_no_refit(
        cached_train, cached_target, y_train, y_target_ideal, candidates, map_name,
        val_ratio=0.20, target_parity_blocks=target_parity_blocks, parity_J=parity_J
    )
    arm_C = run_arm_C_val_refit(
        cached_train, cached_target, y_train, y_target_ideal, candidates, map_name,
        val_ratio=0.20, target_parity_blocks=target_parity_blocks, parity_J=parity_J
    )
    arm_D = run_arm_D_cv_refit(
        cached_train, cached_target, y_train, y_target_ideal, candidates, map_name,
        K_folds=5, target_parity_blocks=target_parity_blocks, parity_J=parity_J
    )
    arm_F = run_arm_F_loocv_refit(
        cached_train, cached_target, y_train, y_target_ideal, candidates, map_name,
        target_parity_blocks=target_parity_blocks, parity_J=parity_J
    )
    arm_E = run_arm_E_oracle(
        cached_train, cached_target, y_train, y_target_ideal, candidates, map_name,
        target_parity_blocks=target_parity_blocks, parity_J=parity_J
    )

    return {
        'arm_A_fixed_J2': arm_A_j2,
        'arm_A_fixed_J3': arm_A_j3,
        'arm_A_plain_ols': arm_A_plain_ols,
        'arm_B_val_no_refit': arm_B,
        'arm_C_val_refit': arm_C,
        'arm_D_cv_refit': arm_D,
        'arm_F_loocv_refit': arm_F,
        'arm_E_oracle': arm_E
    }
