"""
Phase 3 Random Circuit Generator and Exclusion Filter
Adheres strictly to docs/PREREGISTRATION.md:
- Register: n = 3 qubits
- Length: L = 30 gates
- Gate set: Uniform from {RX, RY, RZ, CNOT}
- Rotation angles: Uniform[0, 2*pi)
- Qubit pairs for CNOT: Uniform from distinct pairs
- Exclusion rules for degenerate circuits:
    1. |y_ideal| < 1e-4
    2. |y_ideal| > 1 - 1e-4
    3. Pure Clifford (t = 0)
    4. |y_ideal - y_noisy| < 1e-3
"""

from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import sys
import os

sys.path.append(os.path.abspath('01_base_paper/scripts'))
import library_QEM
from library_QEM import circuit_ideal, circuit_noisy, n


def generate_preregistered_circuit(circuit_seed: int, length: int = 30) -> Tuple[np.ndarray, List[List[int]], np.ndarray, int]:
    """
    Generates a single random 3-qubit, 30-gate target circuit according to docs/PREREGISTRATION.md.
    Returns: (gates_seq, wires_seq, angles_seq, t_non_clifford_count).
    Gate encoding (library_QEM standard):
      1: RX, 2: RY, 3: RZ, 4: CNOT
    """
    rng = np.random.RandomState(circuit_seed)
    
    # Gate choices: 1 (RX), 2 (RY), 3 (RZ), 4 (CNOT)
    gate_types = [1, 2, 3, 4]
    
    # CNOT wire pairs on 3 qubits
    cnot_pairs = [
        (0, 1), (0, 2),
        (1, 0), (1, 2),
        (2, 0), (2, 1)
    ]
    
    gates = []
    wires_0 = []
    wires_1 = []
    angles = []
    t_rotations = 0
    
    for _ in range(length):
        g = rng.choice(gate_types)
        gates.append(g)
        if g == 4:  # CNOT
            pair_idx = rng.randint(0, len(cnot_pairs))
            q_c, q_t = cnot_pairs[pair_idx]
            wires_0.append(q_c)
            wires_1.append(q_t)
            angles.append(0.0)
        else:  # RX, RY, RZ
            q = rng.randint(0, n)
            wires_0.append(q)
            wires_1.append((q + 1) % n)  # dummy secondary wire per library_QEM
            theta = rng.uniform(0.0, 2.0 * np.pi)
            angles.append(theta)
            t_rotations += 1
            
    gates_seq = np.array(gates, dtype=int)
    wires_seq = [wires_0, wires_1]
    angles_seq = np.array(angles, dtype=float)
    
    return gates_seq, wires_seq, angles_seq, t_rotations


def check_circuit_degeneracy(
    target_circuit: Tuple[np.ndarray, List[List[int]], np.ndarray],
    t_rotations: int,
    type_noise: int = 1
) -> Tuple[bool, str, float, float]:
    """
    Checks whether target circuit violates any preregistered degeneracy exclusion rule.
    Returns: (is_degenerate, reason, y_ideal, y_noisy_unmitigated).
    """
    gates_seq, wires_seq, angles_seq = target_circuit
    
    # Rule 3: Pure Clifford
    if t_rotations == 0:
        return True, "Pure Clifford circuit (t=0 rotations)", 0.0, 0.0
        
    y_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
    y_noisy = float(np.mean(circuit_noisy(gates_seq, wires_seq, angles_seq, type_noise)))
    
    # Rule 1: Orthogonal / trivial target
    if abs(y_ideal) < 1e-4:
        return True, f"Orthogonal to observable (|y_ideal| = {abs(y_ideal):.2e} < 1e-4)", y_ideal, y_noisy
        
    # Rule 2: Eigenstate triviality
    if abs(y_ideal) > 1.0 - 1e-4:
        return True, f"Eigenstate triviality (|y_ideal| = {abs(y_ideal):.6f} > 1 - 1e-4)", y_ideal, y_noisy
        
    # Rule 4: Float-floor unmitigated error
    unmit_err = abs(y_ideal - y_noisy)
    if unmit_err < 1e-3:
        return True, f"Unmitigated error below single-shot floor (|y_ideal - y_noisy| = {unmit_err:.2e} < 1e-3)", y_ideal, y_noisy
        
    return False, "VALID", y_ideal, y_noisy


def get_preregistered_circuits(n_circuits: int = 30, base_seed: int = 1000) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generates n_circuits valid target circuits following the preregistered schedule and exclusion rules.
    Returns: (valid_circuits, excluded_circuits_log).
    """
    valid_circuits = []
    excluded_log = []
    
    for i in range(1, n_circuits + 1):
        circuit_seed = base_seed + i
        attempt = 0
        
        while True:
            current_seed = circuit_seed + attempt * 10000
            gates, wires, angles, t_rot = generate_preregistered_circuit(current_seed, length=30)
            target = (gates, wires, angles)
            is_degen, reason, y_id, y_nz = check_circuit_degeneracy(target, t_rot)
            
            if not is_degen:
                valid_circuits.append({
                    'circuit_id': i,
                    'circuit_seed': current_seed,
                    'target_circuit': target,
                    't_rotations': t_rot,
                    'y_ideal': y_id,
                    'y_noisy_unmitigated': y_nz,
                    'initial_error': abs(y_id - y_nz)
                })
                break
            else:
                excluded_log.append({
                    'circuit_id': i,
                    'rejected_seed': current_seed,
                    'reason': reason,
                    'y_ideal': y_id,
                    'y_noisy': y_nz,
                    'attempt': attempt + 1
                })
                attempt += 1
                
    return valid_circuits, excluded_log
