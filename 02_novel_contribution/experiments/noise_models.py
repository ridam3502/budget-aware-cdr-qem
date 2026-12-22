"""
Noise Models and Quantum Device Management for Clifford Data Regression (CDR)
Phase 1 Correctness Fixes:
1. Base-paper depolarizing channel:
     D_p(rho) = (1 - p_base) * rho + p_base * (I / 2) on each qubit after CNOT.
2. PennyLane depolarizing channel:
     E_p(rho) = (1 - p_pl) * rho + (p_pl / 3) * (X rho X + Y rho Y + Z rho Z).
3. Exact mathematical parameter mapping:
     Since I / 2 = (rho + X rho X + Y rho Y + Z rho Z) / 4:
       D_p(rho) = (1 - 3*p_base/4) * rho + (p_base/4) * (X rho X + Y rho Y + Z rho Z).
     Equating with E_p(rho):
       p_pl / 3 = p_base / 4  ===>  p_pl = (3 / 4) * p_base
                                ===>  p_base = (4 / 3) * p_pl
4. Explicit configurable shot sampling switch:
     sample_shots=True (default: N=1000 shots) vs. sample_shots=False (exact expectation).
"""

from typing import Tuple, Optional
import pennylane as qml
import numpy as np


def map_base_to_pennylane_p(p_base: float) -> float:
    """
    Converts base-paper depolarizing parameter to PennyLane DepolarizingChannel parameter.
    p_pl = (3/4) * p_base
    """
    return (3.0 / 4.0) * float(p_base)


def map_pennylane_to_base_p(p_pl: float) -> float:
    """
    Converts PennyLane DepolarizingChannel parameter to base-paper parameter.
    p_base = (4/3) * p_pl
    """
    return (4.0 / 3.0) * float(p_pl)


def apply_base_depolarizing_channel_matrix(rho: np.ndarray, p: float) -> np.ndarray:
    """
    Applies the base-paper single-qubit depolarizing channel analytically to density matrix rho:
      D_p(rho) = (1 - p) * rho + p * (I / 2)
    """
    I = np.eye(2, dtype=complex)
    return (1.0 - p) * rho + p * (I / 2.0)


def apply_pennylane_depolarizing_channel_matrix(rho: np.ndarray, p_pl: float) -> np.ndarray:
    """
    Applies the PennyLane single-qubit depolarizing channel analytically to density matrix rho:
      E_p(rho) = (1 - p_pl) * rho + (p_pl / 3) * (X rho X + Y rho Y + Z rho Z)
    """
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return (1.0 - p_pl) * rho + (p_pl / 3.0) * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)


def create_quantum_devices(
    n_wires: int,
    sample_shots: bool = True,
    shots: int = 1000
) -> Tuple[qml.Device, qml.Device]:
    """
    Creates and returns (dev_noisy, dev_ideal).
    - dev_noisy: samples shots if sample_shots=True, else operates in exact analytic expectation mode (shots=None).
    - dev_ideal: always analytic (shots=None).
    """
    if sample_shots:
        dev_noisy = qml.device("default.mixed", wires=n_wires, shots=shots)
    else:
        dev_noisy = qml.device("default.mixed", wires=n_wires)
        
    dev_ideal = qml.device("default.mixed", wires=n_wires)
    return dev_noisy, dev_ideal


def apply_cnot_noise(
    wire_control: int,
    wire_target: int,
    p_cnot: float,
    noise_style: str = 'base_paper',
    channel_type: int = 1
):
    """
    Applies two-qubit CNOT gate followed by open-system channel noise on both qubits.
    
    noise_style:
      - 'base_paper': applies depolarizing with parameter mapped so that
                      each qubit experiences D_p(rho) = (1 - p) rho + p * (I / 2).
      - 'pennylane':  applies raw qml.DepolarizingChannel(p_cnot) directly.
    """
    qml.CNOT(wires=[wire_control, wire_target])
    
    if p_cnot <= 0.0:
        return
        
    if channel_type == 1:  # Depolarizing
        if noise_style == 'base_paper':
            p_effective = map_base_to_pennylane_p(p_cnot)
        else:
            p_effective = p_cnot
            
        qml.DepolarizingChannel(p_effective, wires=wire_control)
        qml.DepolarizingChannel(p_effective, wires=wire_target)
        
    elif channel_type == 2:  # Amplitude Damping
        qml.AmplitudeDamping(p_cnot, wires=wire_control)
        qml.AmplitudeDamping(p_cnot, wires=wire_target)
        
    elif channel_type == 3:  # Phase Damping
        qml.PhaseDamping(p_cnot, wires=wire_control)
        qml.PhaseDamping(p_cnot, wires=wire_target)
