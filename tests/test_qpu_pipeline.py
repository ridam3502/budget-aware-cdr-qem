"""
Phase 2.2 Verification Tests for Remaining IBM QPU Benchmark Pipeline:
(a) Corrected 21-gate QFT circuit has exact gate count 21 and exact ideal <ZZZ> = +1.0.
(b) Barrier-protected ZNE-CNOT, Geometric, 1D Insertion, and Standalone Insertion
    survive generate_preset_pass_manager(optimization_level=1) without gate cancellation:
    2Q gate count strictly increases with J for ZNE-CNOT, Geometric, and 1D Insertion,
    and remains constant with J for Standalone Insertion.
(c) Dry-run execution on AerSimulator completes end-to-end and writes valid CSV schemas
    with zero NaNs.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "02_novel_contribution", "qpu"))
import run_remaining_qpu_benchmarks as qpu_pipe


def _count_2q_gates(qc) -> int:
    return sum(1 for instr in qc.data if instr.operation.num_qubits == 2)


def _count_rx_gates(qc) -> int:
    return sum(1 for instr in qc.data if instr.operation.name == "rx")


class TestCorrectedQFTCircuit:
    def test_qft_exact_gate_count_and_ideal_zzz(self):
        ops = qpu_pipe.generate_qft_21gate_ops()
        assert len(ops) == 21, f"Expected 21 gates, got {len(ops)}"
        # Verify initial 3 gates are Hadamards H(0), H(1), H(2)
        assert ops[0] == ("h", [0], None)
        assert ops[1] == ("h", [1], None)
        assert ops[2] == ("h", [2], None)

        ideal_zzz = qpu_pipe.compute_ideal_zzz(ops, n_qubits=3)
        assert abs(ideal_zzz - 1.0) < 1e-9, f"Expected ideal <ZZZ> = +1.0, got {ideal_zzz}"


class TestBarrierProtectedTranspilation:
    @pytest.mark.parametrize("backend_cls", [AerSimulator, FakeSherbrooke])
    def test_folding_survives_opt_level_1(self, backend_cls):
        backend = backend_cls()
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
        ops = qpu_pipe.generate_random_target_ops(n_qubits=3, num_gates=30, seed=500)

        for map_name in ["zne_cnot", "geometric", "insertion_1d"]:
            two_q_counts = []
            for j in [1, 2, 3]:
                qc = qpu_pipe.build_folded_circuit(ops, map_name, j, n_qubits=3)
                isa_qc = pm.run(qc)
                two_q_counts.append(_count_2q_gates(isa_qc))
            assert two_q_counts[0] < two_q_counts[1] < two_q_counts[2], (
                f"{map_name} 2Q gate counts failed strict increase on {backend}: {two_q_counts}"
            )

        # Standalone Insertion: 2Q gate count stays constant across J, while midpoint RX stays intact
        stand_2q = []
        for j in [1, 2, 3]:
            qc = qpu_pipe.build_folded_circuit(ops, "insertion_standalone", j, n_qubits=3)
            isa_qc = pm.run(qc)
            stand_2q.append(_count_2q_gates(isa_qc))
            if isinstance(backend, AerSimulator):
                # Check that V^{t_j} = RX((j-1)*pi/8) is present for j >= 2
                base_rx = _count_rx_gates(qpu_pipe.build_folded_circuit(ops, "base", 1, n_qubits=3))
                if j == 1:
                    assert _count_rx_gates(qc) == base_rx
                else:
                    assert _count_rx_gates(qc) == base_rx + 1
        assert stand_2q[0] == stand_2q[1] == stand_2q[2], (
            f"insertion_standalone 2Q count changed across J on {backend}: {stand_2q}"
        )


class TestScalingCircuits:
    @pytest.mark.parametrize("n_q", [4, 5, 6, 8])
    def test_scaling_circuits_nontrivial_expectation(self, n_q):
        ops, y_id, _ = qpu_pipe.generate_scaling_target_ops(n_qubits=n_q, seed_offset=0)
        assert abs(y_id) > 0.25, f"Trivial scaling expectation for n={n_q}: {y_id}"


class TestAerDryRunEndToEnd:
    def test_aer_dry_run_all_batches(self, tmp_path):
        out_dir = str(tmp_path)
        qpu_pipe.run_remaining_benchmarks(
            batch="all",
            use_real_qpu=False,
            dry_run_backend="aer",
            multiplex=4,
            shots=200,
            seeds_per_circuit=3,
            output_dir=out_dir,
            fast_smoke=True,
        )

        expected_files = {
            "qpu_qft_benchmark_verified.csv": ["Backend", "Mode", "Budget_B", "Feature_Map", "Ideal_ZZZ", "Arm_C_RMSE", "Arm_D_RMSE", "Arm_E_Oracle_RMSE"],
            "qpu_high_budget_100k.csv": ["Backend", "Mode", "Budget_B", "Feature_Map", "Unmitigated_RMSE", "Arm_C_RMSE", "Arm_D_RMSE"],
            "qpu_scaling_n4_to_8.csv": ["Backend", "n_qubits", "Observable", "Mode", "Budget_B", "Feature_Map", "Arm_C_RMSE", "Arm_D_RMSE"],
        }
        for fname, req_cols in expected_files.items():
            fpath = os.path.join(out_dir, fname)
            assert os.path.exists(fpath), f"Missing output CSV: {fpath}"
            df = pd.read_csv(fpath)
            assert len(df) > 0, f"Empty CSV: {fname}"
            assert not df.isna().any().any(), f"NaN values in {fname}"
            for col in req_cols:
                assert col in df.columns, f"Missing column {col} in {fname}"
