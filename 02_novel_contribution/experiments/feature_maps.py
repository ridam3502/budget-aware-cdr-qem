"""
Feature Maps and Common Random Numbers (CRN) Engine for CDR
Phase 1 Implementation:
1. Plain CDR:
     f_plain = [1, Tr(O \tilde{U}(|0><0|))] in R^2
2. Geometric CDR:
     f_geom = [1, Tr(O \tilde{U}(|0><0|)), Tr(O \tilde{U}^2(|0><0|)), ..., Tr(O \tilde{U}^J(|0><0|))] in R^{J+1}
3. ZNE-CNOT CDR:
     f_zne = [1, Tr(O \tilde{U}(|0><0|)), Tr(O \tilde{U}_{fold,1}(|0><0|)), ...] in R^{J+1}
4. Base-Paper Insertion Map / Insertion-ZNE CDR:
     Inserts V = RX(pi/8) on qubit 1 with replicas t_i = i - 1 (t=0 -> no insertion, unperturbed circuit;
     t > 0 -> t consecutive RX(pi/8) gates inserted).
     Optional folding degree J_2 for multi-scale noise scaling.
5. Legacy Old Map:
     Renamed to `feature_vector_zne_identity_insertion` (ZNE-CNOT with 0-angle no-op insertion).
6. Common Random Numbers (CRN) Precomputation Engine:
     For any (circuit, seed), measures the unperturbed circuit U~ ONCE and reuses it across all maps.
     Guarantees that at J=1, Plain, Geometric, ZNE-CNOT, and Insertion-ZNE share the exact same
     measured feature value, ensuring identical predictions by construction.
"""

import sys
import os
from typing import Dict, List, Tuple, Optional
import numpy as np
import pennylane as qml

# Base paper library path
sys.path.append(os.path.abspath('01_base_paper/scripts'))
import library_QEM
from library_QEM import (
    circuit_noisy, circuit_noisy_rep, circuit_3_CNOT_individual,
    code_2_gate, n, dev_noisy, dev_ideal
)


def feature_vector_plain_with_cache(
    unperturbed_expval: float
) -> np.ndarray:
    """Returns Plain CDR feature vector [1.0, <O>_U~] using precomputed/cached unperturbed measurement."""
    return np.array([1.0, float(unperturbed_expval)])


def execute_basepaper_insertion_noisy(
    sequence_gates: np.ndarray,
    sequence_wires: List[List[int]],
    sequence_angles: np.ndarray,
    type_noise: int,
    t_replicas: int,
    qubit_target: int = 1,
    insertion_angle: float = np.pi / 8.0,
    folding_rep: int = 0
) -> float:
    """
    Executes circuit with t_replicas of V = RX(insertion_angle) on qubit_target (default: wire 1).
    - If t_replicas == 0: no gate inserted (unperturbed circuit).
    - If t_replicas > 0: inserts t_replicas RX(pi/8) gates at the midpoint.
    - If folding_rep > 0: applies CNOT folding to the resulting circuit.
    """
    if t_replicas == 0 and folding_rep == 0:
        return float(np.mean(circuit_noisy(sequence_gates, sequence_wires, sequence_angles, type_noise)))
        
    l = len(sequence_gates)
    mid_index = int(np.floor(l / 2))
    
    # Construct circuit with t_replicas of RX(insertion_angle) on qubit_target
    new_gates = []
    new_wires_0 = []
    new_wires_1 = []
    new_angles = []
    
    # Before midpoint
    for idx in range(mid_index):
        new_gates.append(sequence_gates[idx])
        new_wires_0.append(sequence_wires[0][idx])
        new_wires_1.append(sequence_wires[1][idx])
        new_angles.append(sequence_angles[idx])
        
    # Insert t_replicas of V = RX(insertion_angle) on qubit_target
    # In library_QEM code_2_gate: 1 -> RX
    for _ in range(t_replicas):
        new_gates.append(1)  # RX
        new_wires_0.append(qubit_target)
        new_wires_1.append((qubit_target + 1) % n)
        new_angles.append(insertion_angle)
        
    # After midpoint
    for idx in range(mid_index, l):
        new_gates.append(sequence_gates[idx])
        new_wires_0.append(sequence_wires[0][idx])
        new_wires_1.append(sequence_wires[1][idx])
        new_angles.append(sequence_angles[idx])
        
    gates_arr = np.array(new_gates)
    wires_arr = [new_wires_0, new_wires_1]
    angles_arr = np.array(new_angles)
    
    # Apply optional CNOT folding
    if folding_rep > 0:
        folded_gates, folded_wires, folded_angles = circuit_3_CNOT_individual(
            gates_arr, wires_arr, angles_arr, rep=folding_rep
        )
        return float(np.mean(circuit_noisy(folded_gates, folded_wires, folded_angles, type_noise)))
    else:
        return float(np.mean(circuit_noisy(gates_arr, wires_arr, angles_arr, type_noise)))


def execute_standalone_insertion_noisy(
    sequence_gates: np.ndarray,
    sequence_wires: List[List[int]],
    sequence_angles: np.ndarray,
    type_noise: int,
    t_replicas: int,
    qubit_target: int = 0,
    insertion_angle: float = np.pi / 8.0,
) -> float:
    """
    Base-paper Standalone Insertion CDR (Eq. 17 of Perez-Guijarro et al., IEEE TQE 2026):
    Splits U = U_2 U_1 at the midpoint and inserts V^{t_j} = RX(t_j * pi/8) on wire 0
    for t_j = j - 1 (j = 1..J), with ZERO CNOT folding.
    """
    if t_replicas == 0:
        return float(np.mean(circuit_noisy(sequence_gates, sequence_wires, sequence_angles, type_noise)))

    l = len(sequence_gates)
    mid_index = int(round(l / 2))

    new_gates = np.concatenate([
        sequence_gates[:mid_index],
        np.array([1], dtype=sequence_gates.dtype),
        sequence_gates[mid_index:]
    ])
    new_wires_0 = list(sequence_wires[0][:mid_index]) + [qubit_target] + list(sequence_wires[0][mid_index:])
    new_wires_1 = list(sequence_wires[1][:mid_index]) + [(qubit_target + 1) % n] + list(sequence_wires[1][mid_index:])
    new_angles = np.concatenate([
        sequence_angles[:mid_index],
        np.array([t_replicas * insertion_angle], dtype=float),
        sequence_angles[mid_index:]
    ])
    return float(np.mean(circuit_noisy(new_gates, [new_wires_0, new_wires_1], new_angles, type_noise)))


def feature_vector_insertion_standalone(
    sequence_gates: np.ndarray,
    sequence_wires: List[List[int]],
    sequence_angles: np.ndarray,
    J: int,
    type_noise: int = 1,
    unperturbed_cache: Optional[float] = None,
    qubit_target: int = 0,
    insertion_angle: float = np.pi / 8.0,
) -> np.ndarray:
    """
    Constructs the standalone Insertion CDR feature vector (Eq. 17 of Perez-Guijarro et al.):
      [1, Tr(O U~(|0><0|)), Tr(O U~_{V^1}(|0><0|)), ..., Tr(O U~_{V^{J-1}}(|0><0|))] in R^{J+1}.
    """
    feat = np.zeros(J + 1)
    feat[0] = 1.0
    for i in range(1, J + 1):
        t_rep = i - 1
        if t_rep == 0 and unperturbed_cache is not None:
            feat[i] = unperturbed_cache
        else:
            feat[i] = execute_standalone_insertion_noisy(
                sequence_gates, sequence_wires, sequence_angles,
                type_noise=type_noise, t_replicas=t_rep,
                qubit_target=qubit_target, insertion_angle=insertion_angle,
            )
    return feat


def feature_vector_insertion_basepaper(
    sequence_gates: np.ndarray,
    sequence_wires: List[List[int]],
    sequence_angles: np.ndarray,
    J: int,
    type_noise: int = 1,
    unperturbed_cache: Optional[float] = None,
    qubit_target: int = 1,
    insertion_angle: float = np.pi / 8.0,
    J_2: int = 1
) -> np.ndarray:
    """
    Constructs the base-paper faithful Insertion feature vector:
      V = RX(pi/8) on qubit 1, replicas t_i = i - 1 for i in {1, ..., J}.
      Index 0: bias term = 1.0.
      Index 1: t_1 = 0 replicas -> unperturbed circuit (uses unperturbed_cache if provided).
      Index i: t_i = i - 1 replicas of V.
    """
    feat = np.zeros(J + 1)
    feat[0] = 1.0
    
    for i in range(1, J + 1):
        t_rep = i - 1
        if t_rep == 0 and unperturbed_cache is not None:
            feat[i] = unperturbed_cache
        else:
            feat[i] = execute_basepaper_insertion_noisy(
                sequence_gates, sequence_wires, sequence_angles,
                type_noise=type_noise, t_replicas=t_rep,
                qubit_target=qubit_target, insertion_angle=insertion_angle,
                folding_rep=0
            )
    return feat


def precompute_crn_feature_cache(
    training_set: List[np.ndarray],
    target_circuit: Tuple[np.ndarray, List[List[int]], np.ndarray],
    type_noise: int = 1,
    J_max: int = 15,
    sample_shots: bool = True
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Common Random Numbers (CRN) Precomputor:
    1. For each training circuit and target circuit, executes the baseline unscaled
       noisy circuit U~ EXACTLY ONCE with the configured shot count.
    2. Reuses this exact measurement as the J=1 feature across:
       - Plain CDR
       - Geometric CDR
       - ZNE-CNOT CDR
       - Insertion-ZNE CDR (base-paper map with t=0)
    3. Guarantees that at J=1, all four feature vectors are IDENTICAL by construction.
    """
    gates_seq, wires_seq, angles_seq = target_circuit
    S_total = len(training_set)
    
    # 1. Step 1: Measure unperturbed circuits once (CRN anchor)
    unperturbed_train = np.zeros(S_total)
    for i, c in enumerate(training_set):
        unperturbed_train[i] = float(np.mean(circuit_noisy(c, wires_seq, angles_seq, type_noise)))
    unperturbed_target = float(np.mean(circuit_noisy(gates_seq, wires_seq, angles_seq, type_noise)))
    
    # 2. Plain CDR: [1, unperturbed]
    feat_plain_train = np.zeros((S_total, 2))
    feat_plain_train[:, 0] = 1.0
    feat_plain_train[:, 1] = unperturbed_train
    
    feat_plain_target = np.array([1.0, unperturbed_target])
    
    # 3. Geometric CDR: [1, unperturbed, U~^2, U~^3, ..., U~^J]
    feat_geom_train = np.zeros((S_total, J_max + 1))
    feat_geom_train[:, 0] = 1.0
    feat_geom_train[:, 1] = unperturbed_train  # CRN: exact reuse of J=1
    for i, c in enumerate(training_set):
        for j in range(2, J_max + 1):
            feat_geom_train[i, j] = float(np.mean(circuit_noisy_rep(j, c, wires_seq, angles_seq, type_noise)))
            
    feat_geom_target = np.zeros(J_max + 1)
    feat_geom_target[0] = 1.0
    feat_geom_target[1] = unperturbed_target  # CRN: exact reuse of J=1
    for j in range(2, J_max + 1):
        feat_geom_target[j] = float(np.mean(circuit_noisy_rep(j, gates_seq, wires_seq, angles_seq, type_noise)))
        
    # 4. ZNE-CNOT CDR: [1, unperturbed, fold_1, fold_2, ..., fold_{J-1}]
    feat_zne_train = np.zeros((S_total, J_max + 1))
    feat_zne_train[:, 0] = 1.0
    feat_zne_train[:, 1] = unperturbed_train  # CRN: exact reuse of J=1
    for i, c in enumerate(training_set):
        for rep in range(1, J_max):
            fg, fw, fa = circuit_3_CNOT_individual(c, wires_seq, angles_seq, rep=rep)
            feat_zne_train[i, rep + 1] = float(np.mean(circuit_noisy(fg, fw, fa, type_noise)))
            
    feat_zne_target = np.zeros(J_max + 1)
    feat_zne_target[0] = 1.0
    feat_zne_target[1] = unperturbed_target  # CRN: exact reuse of J=1
    for rep in range(1, J_max):
        fg, fw, fa = circuit_3_CNOT_individual(gates_seq, wires_seq, angles_seq, rep=rep)
        feat_zne_target[rep + 1] = float(np.mean(circuit_noisy(fg, fw, fa, type_noise)))
        
    # 5. Base-Paper Insertion CDR: [1, unperturbed (t=0), t=1, t=2, ..., t=J-1]
    feat_ins_train = np.zeros((S_total, J_max + 1))
    feat_ins_train[:, 0] = 1.0
    feat_ins_train[:, 1] = unperturbed_train  # CRN: exact reuse of J=1 (t=0)
    for i, c in enumerate(training_set):
        for t in range(1, J_max):
            feat_ins_train[i, t + 1] = execute_basepaper_insertion_noisy(
                c, wires_seq, angles_seq, type_noise=type_noise, t_replicas=t,
                qubit_target=1, insertion_angle=np.pi / 8.0, folding_rep=0
            )
            
    feat_ins_target = np.zeros(J_max + 1)
    feat_ins_target[0] = 1.0
    feat_ins_target[1] = unperturbed_target  # CRN: exact reuse of J=1 (t=0)
    for t in range(1, J_max):
        feat_ins_target[t + 1] = execute_basepaper_insertion_noisy(
            gates_seq, wires_seq, angles_seq, type_noise=type_noise, t_replicas=t,
            qubit_target=1, insertion_angle=np.pi / 8.0, folding_rep=0
        )
        
    # 5b. Base-Paper Standalone Insertion CDR (Eq. 17: V^{t_j} = RX(t_j * pi/8) on wire 0, ZERO CNOT folding)
    feat_ins_std_train = np.zeros((S_total, J_max + 1))
    feat_ins_std_train[:, 0] = 1.0
    feat_ins_std_train[:, 1] = unperturbed_train  # CRN: exact reuse of J=1 (t=0)
    for i, c in enumerate(training_set):
        for t in range(1, J_max):
            feat_ins_std_train[i, t + 1] = execute_standalone_insertion_noisy(
                c, wires_seq, angles_seq, type_noise=type_noise, t_replicas=t,
                qubit_target=0, insertion_angle=np.pi / 8.0,
            )

    feat_ins_std_target = np.zeros(J_max + 1)
    feat_ins_std_target[0] = 1.0
    feat_ins_std_target[1] = unperturbed_target  # CRN: exact reuse of J=1 (t=0)
    for t in range(1, J_max):
        feat_ins_std_target[t + 1] = execute_standalone_insertion_noisy(
            gates_seq, wires_seq, angles_seq, type_noise=type_noise, t_replicas=t,
            qubit_target=0, insertion_angle=np.pi / 8.0,
        )

    # 6. Target Parity Blocks for Plain CDR (Mode ii): J_max blocks of N=1000 shots
    target_parity_plain_blocks = np.zeros(J_max)
    target_parity_plain_blocks[0] = unperturbed_target
    for k in range(1, J_max):
        target_parity_plain_blocks[k] = float(np.mean(circuit_noisy(gates_seq, wires_seq, angles_seq, type_noise)))

    return {
        'plain': (feat_plain_train, feat_plain_target),
        'geometric': (feat_geom_train, feat_geom_target),
        'zne_cnot': (feat_zne_train, feat_zne_target),
        'insertion_basepaper': (feat_ins_train, feat_ins_target),
        'insertion_standalone': (feat_ins_std_train, feat_ins_std_target),
        'unperturbed_anchor': (unperturbed_train, unperturbed_target),
        'target_parity_plain_blocks': target_parity_plain_blocks
    }
