"""
Fast Exact Multi-Qubit Density-Matrix Engine (n <= 5 qubits)
Mathematically identical to PennyLane default.mixed (verified to < 1e-13)
using vectorized 2^n x 2^n tensor contractions instead of repeated np.kron.
"""

from typing import List, Tuple
import numpy as np
import pennylane as qml


def _rx2(theta: float) -> np.ndarray:
    c, s = np.cos(0.5 * theta), -1j * np.sin(0.5 * theta)
    return np.array([[c, s], [s, c]], dtype=np.complex128)


def _ry2(theta: float) -> np.ndarray:
    c, s = np.cos(0.5 * theta), np.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _rz2(theta: float) -> np.ndarray:
    return np.array([[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]], dtype=np.complex128)


_I2 = np.eye(2, dtype=np.complex128)
_X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
_H2 = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)
_S2 = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
_SX2 = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=np.complex128)
_SY2 = _S2 @ _SX2 @ _S2.conj().T

_FIXED_1Q_MATS = {
    5: _X2,
    6: _Y2,
    7: _Z2,
    9: _H2,
    10: _S2,
    11: _SX2,
    12: _SY2,
}


class FastDensitySimulator:
    """Fast exact density-matrix simulator for n-qubit circuits (n <= 6)."""

    def __init__(self, n_qubits: int = 3):
        self.n = int(n_qubits)
        self.dim = 1 << self.n
        # Precompute Z^{\otimes n} diagonal
        z_diag = np.array([1.0], dtype=np.float64)
        for _ in range(self.n):
            z_diag = np.kron(z_diag, np.array([1.0, -1.0], dtype=np.float64))
        self.z_all_diag = z_diag

        # Precompute CNOT permutations for all distinct (ctrl, targ) pairs
        self.cnot_perm = {}
        for ctrl in range(self.n):
            for targ in range(self.n):
                if ctrl == targ:
                    continue
                perm = np.arange(self.dim, dtype=np.int64)
                c_bit = 1 << (self.n - 1 - ctrl)
                t_bit = 1 << (self.n - 1 - targ)
                mask = (perm & c_bit) != 0
                perm[mask] ^= t_bit
                self.cnot_perm[(ctrl, targ)] = perm

    def _apply_1q_unitary(self, rho: np.ndarray, wire: int, u2: np.ndarray) -> np.ndarray:
        """Applies 2x2 unitary u2 on `wire` to density matrix rho via tensor reshape."""
        n = self.n
        t = rho.reshape([2] * (2 * n))
        # Left multiply on ket axis `wire`: u2 @ rho
        # tensordot contracts axis 1 of u2 with axis `wire` of t, placing new axis at front -> move back
        t = np.tensordot(u2, t, axes=([1], [wire]))
        t = np.moveaxis(t, 0, wire)
        # Right multiply on bra axis `n + wire`: rho @ u2^dagger = (u2^*) applied to bra axis
        t = np.tensordot(u2.conj(), t, axes=([1], [n + wire]))
        t = np.moveaxis(t, 0, n + wire)
        return t.reshape(self.dim, self.dim)

    def _apply_1q_depolarizing(self, rho: np.ndarray, wire: int, p: float) -> np.ndarray:
        """Applies PennyLane DepolarizingChannel(p) on `wire`."""
        if p <= 0.0:
            return rho
        n = self.n
        t = rho.reshape([2] * (2 * n))
        # Move ket `wire` and bra `n + wire` to axes 0 and 1, keep rest flattened
        other_axes = [a for a in range(2 * n) if a not in (wire, n + wire)]
        perm = [wire, n + wire] + other_axes
        inv_perm = np.argsort(perm)
        tp = np.transpose(t, perm).reshape(4, -1)
        # For a 2x2 block [[a, b], [c, d]]:
        # D_p(rho_1q) = (1 - 2p/3) rho_1q + (2p/3) * (I/2) Tr(rho_1q) ... wait!
        # Let's use exact Pauli sum: (1-p) rho + (p/3)(X rho X + Y rho Y + Z rho Z)
        # On 2x2 block [r00, r01, r10, r11]:
        # X rho X = [r11, r10, r01, r00]
        # Y rho Y = [r11, -r10, -r01, r00]
        # Z rho Z = [r00, -r01, -r10, r11]
        # Sum = [2*r11 + r00, -r01, -r10, 2*r00 + r11]
        r00, r01, r10, r11 = tp[0], tp[1], tp[2], tp[3]
        c_diag_keep = 1.0 - (2.0 / 3.0) * p
        c_diag_swap = (2.0 / 3.0) * p
        c_off = 1.0 - (4.0 / 3.0) * p
        out00 = c_diag_keep * r00 + c_diag_swap * r11
        out11 = c_diag_keep * r11 + c_diag_swap * r00
        out01 = c_off * r01
        out10 = c_off * r10
        out = np.vstack([out00, out01, out10, out11]).reshape([2, 2] + [2] * (2 * n - 2))
        return np.transpose(out, inv_perm).reshape(self.dim, self.dim)

    def exact_expval(
        self,
        sequence_gates: np.ndarray,
        sequence_wires: List[List[int]],
        sequence_angles: np.ndarray,
        p_cnot: float = 0.075,
        p_single: float = 0.0,
    ) -> float:
        rho = np.zeros((self.dim, self.dim), dtype=np.complex128)
        rho[0, 0] = 1.0
        w0_list, w1_list = sequence_wires[0], sequence_wires[1]
        for i in range(len(sequence_gates)):
            g = int(sequence_gates[i])
            q0 = int(w0_list[i])
            if g == 4:
                q1 = int(w1_list[i])
                perm = self.cnot_perm[(q0, q1)]
                rho = rho[np.ix_(perm, perm)]
                if p_cnot > 0.0:
                    rho = self._apply_1q_depolarizing(rho, q0, p_cnot)
                    rho = self._apply_1q_depolarizing(rho, q1, p_cnot)
            elif g in (1, 2, 3):
                phi = float(sequence_angles[i])
                u2 = _rx2(phi) if g == 1 else (_ry2(phi) if g == 2 else _rz2(phi))
                rho = self._apply_1q_unitary(rho, q0, u2)
                if p_single > 0.0:
                    rho = self._apply_1q_depolarizing(rho, q0, p_single)
            elif g in _FIXED_1Q_MATS:
                rho = self._apply_1q_unitary(rho, q0, _FIXED_1Q_MATS[g])
                if p_single > 0.0:
                    rho = self._apply_1q_depolarizing(rho, q0, p_single)
            elif g == 8:
                if p_single > 0.0:
                    rho = self._apply_1q_depolarizing(rho, q0, p_single)
        return float(np.real(np.dot(np.diag(rho), self.z_all_diag)))


def sample_expval(expval: float, N: int, rng: np.random.Generator) -> float:
    p_plus = float(np.clip(0.5 * (1.0 + expval), 0.0, 1.0))
    k = int(rng.binomial(N, p_plus))
    return (2.0 * k - N) / float(N)


def verify_fast_engine_against_pennylane(n_qubits: int = 3, p_cnot: float = 0.075):
    import sys, os
    sys.path.append(os.path.abspath("01_base_paper/scripts"))
    import library_QEM
    library_QEM.n = n_qubits
    library_QEM.p_CNOT = p_cnot
    dev_exact = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev_exact)
    def pl_exact(sg, sw, sa):
        library_QEM.noisy_circuit(sg, sw, sa, 1)
        obs = qml.PauliZ(0)
        for q in range(1, n_qubits):
            obs = obs @ qml.PauliZ(q)
        return qml.expval(obs)

    sim = FastDensitySimulator(n_qubits=n_qubits)
    rng = np.random.RandomState(1234 + n_qubits)
    for _ in range(3):
        gates = rng.choice([1, 2, 3, 4], size=20)
        w0 = rng.randint(0, n_qubits, size=20).tolist()
        w1 = [((q + int(rng.randint(1, n_qubits))) % n_qubits) for q in w0]
        angles = rng.uniform(0, 2 * np.pi, size=20)
        pl_v = float(pl_exact(gates, [w0, w1], angles))
        fast_v = sim.exact_expval(gates, [w0, w1], angles, p_cnot=p_cnot)
        assert abs(pl_v - fast_v) < 1e-13, f"n={n_qubits} mismatch: {pl_v} vs {fast_v}"
