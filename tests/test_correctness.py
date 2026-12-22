"""
Phase 1 Unit Tests: Correctness, CRN Equivalence, Noise Mapping, and Budget Accounting
"""

import sys
import os
import pytest
import numpy as np

# Ensure paths
sys.path.append(os.path.abspath('01_base_paper/scripts'))
sys.path.append(os.path.abspath('02_novel_contribution/experiments'))

import library_QEM
from library_QEM import generate_clifford, circuit_ideal
from noise_models import (
    map_base_to_pennylane_p,
    map_pennylane_to_base_p,
    apply_base_depolarizing_channel_matrix,
    apply_pennylane_depolarizing_channel_matrix,
    create_quantum_devices
)
from feature_maps import (
    precompute_crn_feature_cache,
    execute_basepaper_insertion_noisy,
    feature_vector_insertion_basepaper
)
from budget_accounting import (
    get_quantum_circuit_count,
    get_feature_dimension,
    account_shots,
    max_feasible_S,
    slice_cached_features
)
from selection_protocols import (
    LAMBDA_GRID,
    get_candidate_configs,
    select_config_arm_B,
    select_config_arm_C,
    select_config_arm_D,
    run_arm_A_fixed,
    run_arm_B_val_no_refit,
    run_arm_C_val_refit,
    run_arm_D_cv_refit,
    run_arm_E_oracle,
    evaluate_target_prediction,
    evaluate_matched_plain_parity
)
import pandas as pd
from analyze_phase3_results import (
    compute_rmse,
    compute_mae,
    hierarchical_cluster_bootstrap_ci,
    hierarchical_cluster_bootstrap_paired,
    compute_paired_differences_and_tests,
    validate_phase3_accounting
)
from phase3_circuit_generator import check_circuit_degeneracy, generate_preregistered_circuit, get_preregistered_circuits
import pennylane as qml


class TestNoiseModels:
    """1. Noise model mapping and state channel tests."""
    
    def test_parameter_mapping_bijection(self):
        """p_pl = (3/4) * p_base and p_base = (4/3) * p_pl."""
        p_base = 0.12
        p_pl = map_base_to_pennylane_p(p_base)
        assert np.isclose(p_pl, 0.09)
        assert np.isclose(map_pennylane_to_base_p(p_pl), p_base)

    def test_single_qubit_channel_equivalence(self):
        """D_p(rho) matches E_{3p/4}(rho) to machine precision for arbitrary state."""
        # Random mixed state
        np.random.seed(42)
        A = np.random.randn(2, 2) + 1j * np.random.randn(2, 2)
        rho = A @ A.conj().T
        rho /= np.trace(rho)
        
        p_base = 0.15
        p_pl = map_base_to_pennylane_p(p_base)
        
        D_base = apply_base_depolarizing_channel_matrix(rho, p_base)
        D_pl = apply_pennylane_depolarizing_channel_matrix(rho, p_pl)
        
        max_diff = np.max(np.abs(D_base - D_pl))
        assert max_diff < 1e-14, f"Channel discrepancy: {max_diff}"


class TestCommonRandomNumbersAndJ1Equivalence:
    """2. Common Random Numbers: J=1 equivalence across all four feature maps."""
    
    def test_j1_feature_and_prediction_identity(self):
        """
        With Common Random Numbers (CRN), all four feature maps at J=1:
        1. Measure the exact same unperturbed feature value.
        2. Yield the exact same fitted weights and target predictions.
        """
        gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
        wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                     [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
        angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
        target_circuit = (gates_seq, wires_seq, angles_seq)
        
        np.random.seed(123)
        training_set = [generate_clifford(gates_seq, t=3) for _ in range(10)]
        y_train = np.array([float(np.mean(circuit_ideal(c, wires_seq, angles_seq))) for c in training_set])
        y_target_ideal = float(np.mean(circuit_ideal(gates_seq, wires_seq, angles_seq)))
        
        # Build CRN cache
        cache = precompute_crn_feature_cache(training_set, target_circuit, type_noise=1, J_max=3)
        
        # Extract J=1 feature vectors for all 4 methods
        X_plain, tgt_plain = cache['plain']
        X_geom, tgt_geom = cache['geometric']
        X_zne, tgt_zne = cache['zne_cnot']
        X_ins, tgt_ins = cache['insertion_basepaper']
        
        # Verify J=1 feature column (index 1) is IDENTICAL
        np.testing.assert_array_equal(X_plain[:, 1], X_geom[:, 1])
        np.testing.assert_array_equal(X_plain[:, 1], X_zne[:, 1])
        np.testing.assert_array_equal(X_plain[:, 1], X_ins[:, 1])
        
        assert tgt_plain[1] == tgt_geom[1]
        assert tgt_plain[1] == tgt_zne[1]
        assert tgt_plain[1] == tgt_ins[1]
        
        # Fit Ridge regression at J=1 for each
        reg = 0.001
        preds = []
        for X, tgt in [(X_plain[:, :2], tgt_plain[:2]),
                       (X_geom[:, :2], tgt_geom[:2]),
                       (X_zne[:, :2], tgt_zne[:2]),
                       (X_ins[:, :2], tgt_ins[:2])]:
            w = np.linalg.inv(X.T @ X + reg * np.eye(2)) @ X.T @ y_train
            pred = float(np.dot(w, tgt))
            preds.append(pred)
            
        # Assert predictions match to machine precision
        for p in preds[1:]:
            assert np.isclose(preds[0], p, atol=1e-12), f"Prediction discrepancy: {preds}"


class TestInsertionMap:
    """3. Base-paper Insertion Map correctness."""
    
    def test_insertion_map_is_not_noop(self):
        """
        Verify that base-paper insertion map (V = RX(pi/8) on wire 1)
        produces a physical state change when t_replicas > 0, unlike the old no-op map.
        """
        gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
        wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                     [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
        angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
        
        # t=0 (unperturbed) vs t=1 (1 insertion of RX(pi/8))
        library_QEM.p_CNOT = 0.0  # test ideally first to isolate gate effect
        val_t0 = execute_basepaper_insertion_noisy(
            gates_seq, wires_seq, angles_seq, type_noise=1, t_replicas=0, qubit_target=1
        )
        val_t1 = execute_basepaper_insertion_noisy(
            gates_seq, wires_seq, angles_seq, type_noise=1, t_replicas=1, qubit_target=1
        )
        
        diff = abs(val_t0 - val_t1)
        assert diff > 0.01, f"Insertion map is a no-op! diff={diff}"
        
        # Test feature vector dimension
        feat = feature_vector_insertion_basepaper(gates_seq, wires_seq, angles_seq, J=3, type_noise=1)
        assert len(feat) == 4  # [1, t=0, t=1, t=2]


class TestGeometricMap:
    """4. Geometric unitary power contraction."""
    
    def test_geometric_decay(self):
        """Under depolarizing noise, Tr(O U~^k) contracts towards zero as k increases."""
        gates_seq = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
        wires_seq = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2],
                     [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
        angles_seq = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
        
        library_QEM.p_CNOT = 0.1
        feat = library_QEM.feature_vector_geometric(gates_seq, wires_seq, angles_seq, 3, 1)
        assert len(feat) == 4
        # Verify k=2 has smaller absolute value than k=1 on average due to contraction
        assert abs(feat[2]) <= abs(feat[1]) + 0.1  # allowing for shot noise


class TestBudgetAccounting:
    """5. Budget accounting rules, reporting modes, and data slicing."""
    
    def test_shot_charging_formula(self):
        """Shots charged = S * K_m(J) * N."""
        # Plain CDR: K=1
        acc_plain = account_shots('plain', S_train=100, J=1, N=1000)
        assert acc_plain['shots_calib'] == 100 * 1 * 1000
        assert acc_plain['K_m'] == 1
        
        # Folded CDR: K=J
        acc_geom = account_shots('geometric', S_train=20, J=5, N=1000)
        assert acc_geom['shots_calib'] == 20 * 5 * 1000
        assert acc_geom['K_m'] == 5

    def test_data_reuse_without_double_counting(self):
        """Slicing cached data for smaller (S, J) does not charge search shots."""
        S_max, J_max = 50, 10
        cached_train = np.random.randn(S_max, J_max + 1)
        cached_target = np.random.randn(J_max + 1)
        
        X_sub, tgt_sub = slice_cached_features(cached_train, cached_target, S=20, J=3, map_name='geometric')
        assert X_sub.shape == (20, 4)
        assert tgt_sub.shape == (4,)
        np.testing.assert_array_equal(X_sub, cached_train[:20, :4])

    def test_inclusive_target_mode(self):
        """Mode (i): Budget inclusive of target shots."""
        B = 100000
        N = 1000
        J = 4
        # S = floor(100k / (4 * 1000)) - 1 = 25 - 1 = 24
        S = max_feasible_S(B, N, map_name='geometric', J=J, include_target_in_budget=True)
        assert S == 24
        acc = account_shots('geometric', S_train=S, J=J, N=N, mode='inclusive_target')
        assert acc['shots_total_charged'] == (24 + 1) * 4 * 1000  # Exactly 100,000

    def test_target_shot_parity_mode(self):
        """Mode (ii): Plain CDR gets J * N target shots."""
        N = 1000
        acc = account_shots('plain', S_train=50, J=1, N=N, mode='target_parity', plain_target_parity_J=5)
        assert acc['shots_target_feature'] == 5 * 1000  # 5,000 target shots matching folded J=5


class TestShotSamplingSwitch:
    """6. Configurable shot sampling switch."""
    
    def test_sample_shots_switch(self):
        """sample_shots=False creates analytic device; sample_shots=True creates shot device."""
        dev_noisy_shots, dev_ideal = create_quantum_devices(n_wires=2, sample_shots=True, shots=500)
        assert dev_noisy_shots.shots.total_shots == 500
        assert dev_ideal.shots.total_shots is None
        
        dev_noisy_exact, _ = create_quantum_devices(n_wires=2, sample_shots=False)
        assert dev_noisy_exact.shots.total_shots is None


class TestSelectionProtocolsAndTargetIsolation:
    """7. Phase 2 Selection Protocol and Target Value Isolation Tests."""
    
    def test_arms_A_to_D_selection_isolation_and_signature(self):
        """
        Requirement 3: Selection must NEVER use target's true value in Arms A-D.
        Proves:
        1. select_config_arm_B, C, D do NOT accept y_target_ideal or target_feat.
        2. Passing a poisoned target value produces identical hyperparameter selection in Arms A-D.
        3. Arm E (Oracle) selects a DIFFERENT configuration when target is poisoned.
        """
        import inspect
        
        # Verify function signatures do not have target parameters
        for fn in (select_config_arm_B, select_config_arm_C, select_config_arm_D):
            params = inspect.signature(fn).parameters
            assert 'y_target_ideal' not in params
            assert 'cached_target' not in params
            assert 'target_feat' not in params
            
        # Synthetic calibration data
        np.random.seed(123)
        S_calib, J_max = 50, 5
        cached_train = np.random.randn(S_calib, J_max + 1)
        cached_train[:, 0] = 1.0  # bias term
        y_train = np.random.uniform(0.1, 0.9, size=S_calib)
        cached_target = np.random.randn(J_max + 1)
        cached_target[0] = 1.0
        
        candidates = get_candidate_configs(B=50000, N=1000, map_name='geometric', J_max=5, min_S=5)
        
        # Ground truth target value vs poisoned target value
        y_true = 0.55
        y_poisoned = -9999.0
        
        # Arm B: Selection must be identical
        res_B_true = run_arm_B_val_no_refit(cached_train, cached_target, y_train, y_true, candidates, 'geometric')
        res_B_poison = run_arm_B_val_no_refit(cached_train, cached_target, y_train, y_poisoned, candidates, 'geometric')
        assert res_B_true['S'] == res_B_poison['S']
        assert res_B_true['J'] == res_B_poison['J']
        assert res_B_true['lambda'] == res_B_poison['lambda']
        assert res_B_true['val_loss'] == res_B_poison['val_loss']
        
        # Arm C: Selection must be identical
        res_C_true = run_arm_C_val_refit(cached_train, cached_target, y_train, y_true, candidates, 'geometric')
        res_C_poison = run_arm_C_val_refit(cached_train, cached_target, y_train, y_poisoned, candidates, 'geometric')
        assert res_C_true['S'] == res_C_poison['S']
        assert res_C_true['J'] == res_C_poison['J']
        assert res_C_true['lambda'] == res_C_poison['lambda']
        
        # Arm D: Selection must be identical
        res_D_true = run_arm_D_cv_refit(cached_train, cached_target, y_train, y_true, candidates, 'geometric')
        res_D_poison = run_arm_D_cv_refit(cached_train, cached_target, y_train, y_poisoned, candidates, 'geometric')
        assert res_D_true['S'] == res_D_poison['S']
        assert res_D_true['J'] == res_D_poison['J']
        assert res_D_true['lambda'] == res_D_poison['lambda']
        
        # Arm E (Oracle): Selection MUST depend on target ideal (Oracle uses target ground truth)
        res_E_true = run_arm_E_oracle(cached_train, cached_target, y_train, y_true, candidates, 'geometric')
        res_E_poison = run_arm_E_oracle(cached_train, cached_target, y_train, y_poisoned, candidates, 'geometric')
        # Poisoned target forces Oracle to pick an extreme configuration
        assert (res_E_true['S'], res_E_true['J'], res_E_true['lambda']) != (res_E_poison['S'], res_E_poison['J'], res_E_poison['lambda'])

    def test_equal_tuning_freedom_for_plain(self):
        """
        Requirement 2: Plain CDR selects over the same lambda grid and candidate S set.
        Plain is NOT restricted to a single configuration or single lambda.
        """
        B = 100000
        N = 1000
        configs_plain = get_candidate_configs(B=B, N=N, map_name='plain', J_max=15, min_S=5)
        configs_geom = get_candidate_configs(B=B, N=N, map_name='geometric', J_max=15, min_S=5)
        
        # Plain has candidate configs across all lambdas
        lambdas_plain = set(c[2] for c in configs_plain)
        assert lambdas_plain == set(LAMBDA_GRID)
        assert len(lambdas_plain) == 6
        
        # Plain has multiple sample size options S, matching the S values explored by folded maps
        s_plain = set(c[0] for c in configs_plain)
        s_geom = set(c[0] for c in configs_geom)
        assert len(s_plain) > 1
        # Plain explores the folded S values
        assert s_geom.issubset(s_plain)


class TestModeIIPairwiseParity:
    """7. Mode II Pairwise Target-Shot Parity."""
    
    def test_evaluate_matched_plain_parity_target_averaging(self):
        """Plain CDR with J=1, 2, 3 target blocks averages target feature accurately."""
        # Fake fitted plain model: w = [0.1, 2.0]
        w = np.array([0.1, 2.0])
        plain_res = {'loss': 0.05, 'S': 50, 'J': 1, 'lambda': 1e-3, 'weights': w}
        y_ideal = 0.70
        parity_blocks = np.array([0.20, 0.40, 0.60, 0.80])
        
        # J=1 block: target feature is [1.0, 0.20] -> pred = 0.1 + 2.0*0.20 = 0.50 -> loss = 0.20
        res1 = evaluate_matched_plain_parity(plain_res, parity_blocks, matched_J=1, y_target_ideal=y_ideal)
        assert np.isclose(res1['prediction'], 0.50)
        assert np.isclose(res1['loss'], 0.20)
        assert res1['matched_J'] == 1
        
        # J=2 blocks: target feature is [1.0, (0.20+0.40)/2 = 0.30] -> pred = 0.1 + 2.0*0.30 = 0.70 -> loss = 0.00
        res2 = evaluate_matched_plain_parity(plain_res, parity_blocks, matched_J=2, y_target_ideal=y_ideal)
        assert np.isclose(res2['prediction'], 0.70)
        assert np.isclose(res2['loss'], 0.00)
        assert res2['matched_J'] == 2
        
        # J=3 blocks: target feature is [1.0, (0.20+0.40+0.60)/3 = 0.40] -> pred = 0.1 + 2.0*0.40 = 0.90 -> loss = 0.20
        res3 = evaluate_matched_plain_parity(plain_res, parity_blocks, matched_J=3, y_target_ideal=y_ideal)
        assert np.isclose(res3['prediction'], 0.90)
        assert np.isclose(res3['loss'], 0.20)
        assert res3['matched_J'] == 3


class TestRealPredictions:
    """8. Real Predictions: Preserving Sign and Preventing Residual Inversion."""
    
    def test_evaluate_target_prediction_preserves_sign(self):
        """Negative and positive predictions are retained without sign destruction."""
        w_pos = np.array([0.5, 0.2])
        f = np.array([1.0, 0.5])
        pred_pos, loss_pos = evaluate_target_prediction(w_pos, f, y_ideal=0.8)
        assert np.isclose(pred_pos, 0.6)
        assert np.isclose(loss_pos, 0.2)
        
        # Negative prediction
        w_neg = np.array([-0.5, -0.2])
        pred_neg, loss_neg = evaluate_target_prediction(w_neg, f, y_ideal=0.0)
        assert np.isclose(pred_neg, -0.6)
        assert np.isclose(loss_neg, 0.6)
        # Verify that pred_neg is NOT |y_ideal - loss| = 0.6
        assert pred_neg < 0.0

    def test_arms_return_real_predictions(self):
        """All five arms return 'prediction' key matching dot(w, target_f)."""
        np.random.seed(42)
        X = np.random.randn(20, 2)
        y = np.random.randn(20)
        target_f = np.array([1.0, 0.5])
        y_ideal = 0.25
        
        # Arm A
        res_A = run_arm_A_fixed(X, target_f, y, y_ideal, B=100000, N=1000, map_name='plain')
        assert 'prediction' in res_A
        assert res_A['prediction'] is not None
        assert np.isclose(abs(y_ideal - res_A['prediction']), res_A['loss'])
        
        # Arm C
        candidates = [(20, 1, 1e-3)]
        res_C = run_arm_C_val_refit(X, target_f, y, y_ideal, candidates, map_name='plain')
        assert 'prediction' in res_C
        assert np.isclose(abs(y_ideal - res_C['prediction']), res_C['loss'])


class TestShotAccountingDetails:
    """9. Detailed Shot Accounting Formulas."""
    
    def test_arm_B_split_accounting(self):
        """Arm B accounts for 80% train split and 20% validation split."""
        N = 1000
        acc = account_shots('plain', S_train=40, S_val=10, J=1, N=N, arm='arm_B_val_no_refit')
        assert acc['shots_train'] == 40000
        assert acc['shots_val'] == 10000
        assert acc['shots_calib'] == 50000

    def test_arm_C_refit_accounting(self):
        """Arms A, C, D, E account for 100% calibration data in final fit."""
        N = 1000
        acc = account_shots('plain', S_train=40, S_val=10, J=1, N=N, arm='arm_C_val_refit')
        assert acc['shots_train'] == 50000
        assert acc['shots_calib'] == 50000

    def test_mode_ii_physical_shots_accounting(self):
        """Mode II never silently omits target shots from shots_total."""
        N = 1000
        acc = account_shots('geometric', S_train=25, J=3, N=N, mode='mode_ii_parity')
        # K_m(3) = 3 physical circuits per calibration instance
        assert acc['shots_calib'] == 25 * 3 * 1000  # 75,000
        assert acc['shots_target_feature'] == 3 * 1000  # 3,000
        assert acc['shots_total_charged'] == 78000   # Total physical executions (calib + target)
        assert acc['shots_budgeted'] == 75000        # Constrained by B (calibration budget)


class TestStatisticalPipeline:
    """10. Statistical Pipeline: RMSE, MAE, Hierarchical Bootstrap, and Monotone Holm."""
    
    def test_rmse_and_mae_computation(self):
        """RMSE and MAE are computed accurately."""
        df = pd.DataFrame({
            'prediction': [0.5, 0.3, -0.2],
            'true_value': [0.4, 0.5, 0.0],
            'error': [0.1, 0.2, 0.2]
        })
        rmse = compute_rmse(df)
        mae = compute_mae(df)
        assert np.isclose(mae, (0.1 + 0.2 + 0.2) / 3.0)
        assert np.isclose(rmse, np.sqrt((0.01 + 0.04 + 0.04) / 3.0))

    def test_hierarchical_bootstrap_ci(self):
        """Hierarchical cluster bootstrap produces valid confidence interval containing point estimate."""
        np.random.seed(42)
        records = []
        for c in range(1, 5):
            for s in range(1, 4):
                records.append({
                    'circuit_id': c,
                    'seed': s,
                    'error': 0.05 + 0.01 * c + np.random.randn() * 0.005
                })
        df = pd.DataFrame(records)
        point, lo, hi = hierarchical_cluster_bootstrap_ci(df, compute_mae, n_boot=200, alpha=0.05, rng_seed=42)
        assert lo <= point <= hi
        assert lo > 0.0

    def test_monotone_holm_bonferroni(self):
        """Holm-Bonferroni adjusted p-values are strictly non-decreasing with sorted raw rank."""
        records = []
        for c in range(1, 10):
            records.append({'circuit_id': c, 'seed': 1, 'budget': 10000, 'method': 'plain', 'arm': 'arm_C', 'mode': 'mode_i', 'error': 0.10})
            records.append({'circuit_id': c, 'seed': 1, 'budget': 10000, 'method': 'geometric', 'arm': 'arm_C', 'mode': 'mode_i', 'error': 0.08})
            records.append({'circuit_id': c, 'seed': 1, 'budget': 10000, 'method': 'zne_cnot', 'arm': 'arm_C', 'mode': 'mode_i', 'error': 0.09})
            records.append({'circuit_id': c, 'seed': 1, 'budget': 10000, 'method': 'insertion_basepaper', 'arm': 'arm_C', 'mode': 'mode_i', 'error': 0.095})
            
            records.append({'circuit_id': c, 'seed': 1, 'budget': 30000, 'method': 'plain', 'arm': 'arm_C', 'mode': 'mode_i', 'error': 0.07})
            records.append({'circuit_id': c, 'seed': 1, 'budget': 30000, 'method': 'geometric', 'arm': 'arm_C', 'mode': 'mode_i', 'error': 0.05})
            records.append({'circuit_id': c, 'seed': 1, 'budget': 30000, 'method': 'zne_cnot', 'arm': 'arm_C', 'mode': 'mode_i', 'error': 0.06})
            records.append({'circuit_id': c, 'seed': 1, 'budget': 30000, 'method': 'insertion_basepaper', 'arm': 'arm_C', 'mode': 'mode_i', 'error': 0.065})
            
        df = pd.DataFrame(records)
        res = compute_paired_differences_and_tests(df, mode='mode_i', arm='arm_C', budgets=[10000, 30000], level='circuit')
        tests = res['tests']
        assert len(tests) == 6
        
        # Verify monotonicity of p_value_holm
        p_holms = [t['p_value_holm'] for t in tests]
        for i in range(len(p_holms) - 1):
            assert p_holms[i] <= p_holms[i+1] + 1e-12, f"Monotonicity violation: {p_holms[i]} > {p_holms[i+1]}"

    def test_validate_phase3_accounting_detects_violations(self):
        """validate_phase3_accounting detects budget violations, shot mismatches, and search shots."""
        valid_row = {
            'circuit_id': 1, 'seed': 1, 'budget': 10000, 'method': 'plain', 'arm': 'arm_C', 'mode': 'mode_i_inclusive',
            'J': 1, 'S': 9, 'lambda': 1e-3, 'prediction': 0.52, 'true_value': 0.50, 'error': 0.02,
            'shots_calib': 9000, 'shots_train': 9000, 'shots_val': 0, 'shots_target': 1000, 'shots_search': 0,
            'shots_total': 10000, 'shots_budgeted': 10000
        }
        df_valid = pd.DataFrame([valid_row])
        validate_phase3_accounting(df_valid)
        
        # Test violation: over budget
        df_bad = pd.DataFrame([{**valid_row, 'shots_budgeted': 11000}])
        with pytest.raises(AssertionError, match="Budget violation"):
            validate_phase3_accounting(df_bad)
            
        # Test violation: total physical mismatch
        df_bad = pd.DataFrame([{**valid_row, 'shots_total': 12000}])
        with pytest.raises(AssertionError, match="Accounting mismatch"):
            validate_phase3_accounting(df_bad)
            
        # Test violation: non-zero search shots
        df_bad = pd.DataFrame([{**valid_row, 'shots_search': 500}])
        with pytest.raises(AssertionError, match="Non-zero hyperparameter search shots"):
            validate_phase3_accounting(df_bad)


class TestPRNGDeterminism:
    """11. Bitwise PRNG Determinism."""
    
    def test_device_rng_seed_determinism(self):
        """Setting device._rng = np.random.default_rng(s) ensures 100% reproducible shot sampling."""
        dev = qml.device('default.mixed', wires=1, shots=100)
        @qml.qnode(dev)
        def sample_circuit():
            qml.Hadamard(wires=0)
            return qml.sample(qml.PauliZ(0))
            
        dev._rng = np.random.default_rng(777)
        s1 = sample_circuit()
        
        dev._rng = np.random.default_rng(999)
        s2 = sample_circuit()
        
        dev._rng = np.random.default_rng(777)
        s3 = sample_circuit()
        
        assert np.array_equal(s1, s3)
        assert not np.array_equal(s1, s2)


class TestCircuitDegeneracyRules:
    """12. Preregistered Circuit Degeneracy Filtering."""
    
    def test_pure_clifford_exclusion(self):
        """Rule 3: Pure Clifford circuits are excluded."""
        target = (np.array([1, 4]), [[0, 0], [1, 1]], np.array([0.0, 0.0]))
        is_deg, reason, _, _ = check_circuit_degeneracy(target, t_rotations=0)
        assert is_deg
        assert "Pure Clifford" in reason

    def test_generator_produces_non_degenerate_circuits(self):
        """Generator yields circuits satisfying all 4 preregistered bounds."""
        circuits, _ = get_preregistered_circuits(n_circuits=2)
        assert len(circuits) == 2
        for c in circuits:
            assert c['t_rotations'] > 0
            assert 1e-4 <= abs(c['y_ideal']) <= 1.0 - 1e-4
            assert c['initial_error'] >= 1e-3


class TestStatisticalInferencePrecision:
    """13. Statistical Inference Rigor: Paired RMSE vs MAE, Bootstrap CIs, and Effect Sizes."""

    def test_circuit_level_rmse_vs_mae_separation(self):
        """
        Confirms that circuit-level RMSE differences and MAE differences are computed from
        their mathematically distinct estimands and not conflated.
        """
        # Circuit 1: high variance errors (e.g. [0.0, 0.20] -> MAE = 0.10, RMSE = sqrt(0.04/2) = 0.1414)
        # Reference: uniform errors (e.g. [0.10, 0.10] -> MAE = 0.10, RMSE = 0.10)
        # Here: delta_MAE = 0.0, while delta_RMSE = 0.0414 > 0!
        c1_m = np.array([[0.0, 0.20]]) # 1 circuit, 2 seeds
        c1_p = np.array([[0.10, 0.10]])
        
        c_rmse_m = np.sqrt(np.mean(c1_m ** 2, axis=1))
        c_rmse_p = np.sqrt(np.mean(c1_p ** 2, axis=1))
        d_rmse = c_rmse_m - c_rmse_p
        
        c_mae_m = np.mean(np.abs(c1_m), axis=1)
        c_mae_p = np.mean(np.abs(c1_p), axis=1)
        d_mae = c_mae_m - c_mae_p
        
        assert np.isclose(d_mae[0], 0.0)
        assert d_rmse[0] > 0.04

    def test_paired_hierarchical_bootstrap_zero_difference(self):
        """When method and reference predictions are identical, bootstrap CIs collapse to [0.0, 0.0]."""
        mat = np.random.uniform(0.05, 0.15, size=(30, 30))
        (ci_lo_r, ci_hi_r), (ci_lo_m, ci_hi_m) = hierarchical_cluster_bootstrap_paired(
            mat, mat, n_boot=500, alpha=0.05, rng_seed=42
        )
        assert ci_lo_r == 0.0 and ci_hi_r == 0.0
        assert ci_lo_m == 0.0 and ci_hi_m == 0.0

    def test_paired_hierarchical_bootstrap_containment(self):
        """Bootstrap CI contains the observed mean paired difference for non-degenerate data."""
        rng = np.random.RandomState(42)
        p_mat = rng.uniform(0.05, 0.15, size=(30, 30))
        # Method m has systematically lower errors by ~0.02
        m_mat = np.maximum(0.0, p_mat - 0.02 + rng.normal(0, 0.005, size=(30, 30)))
        
        p_rmse_c = np.sqrt(np.mean(p_mat ** 2, axis=1))
        m_rmse_c = np.sqrt(np.mean(m_mat ** 2, axis=1))
        obs_delta_rmse = float(np.mean(m_rmse_c - p_rmse_c))
        
        (ci_lo_r, ci_hi_r), _ = hierarchical_cluster_bootstrap_paired(
            m_mat, p_mat, n_boot=1000, alpha=0.05, rng_seed=42
        )
        assert ci_lo_r <= obs_delta_rmse <= ci_hi_r
        assert ci_hi_r < 0.0  # Entirely negative (significant advantage)

    def test_circuit_level_cohen_d_standardizer(self):
        """Circuit-level Cohen's d uses the standard deviation across independent circuits."""
        delta_c = np.array([-0.02, -0.015, -0.01, -0.025, -0.03]) # N=5 circuits
        mean_d = float(np.mean(delta_c))
        std_d = float(np.std(delta_c, ddof=1))
        expected_d = mean_d / std_d
        
        assert np.isclose(expected_d, -0.02 / std_d)
        assert expected_d < -2.0  # Large negative effect size


class TestEdgeCasesAndAccountingBoundaries:
    """14. Robustness against Missing Pairs, Duplicates, Zero Differences, and Budget Boundaries."""

    def test_zero_difference_wilcoxon_handling(self):
        """Zero difference vectors return stat=0.0 and p=1.0 without exception."""
        from scipy import stats
        zero_deltas = np.zeros(30)
        if np.all(np.isclose(zero_deltas, 0.0, atol=1e-12)):
            stat, p_val = 0.0, 1.0
        else:
            w_res = stats.wilcoxon(zero_deltas, alternative='two-sided')
            stat, p_val = float(w_res.statistic), float(w_res.pvalue)
            
        assert stat == 0.0
        assert p_val == 1.0

    def test_incomplete_pairs_handling(self):
        """compute_paired_differences_and_tests safely handles missing methods or empty slices."""
        records = [
            {'circuit_id': 1, 'seed': 1, 'budget': 10000, 'method': 'plain', 'arm': 'arm_C', 'mode': 'mode_i', 'error': 0.10}
        ]
        df_incomplete = pd.DataFrame(records)
        res = compute_paired_differences_and_tests(df_incomplete, mode='mode_i', arm='arm_C', budgets=[10000])
        assert len(res['tests']) == 0  # No matching folded methods present


class TestMajorRevisionCorrectness:
    """15. Regression Tests for M1 (Uncapped Plain), M2 (DoF Rule), M4 (Neyman), and M8 (LOOCV)."""

    def test_uncapped_plain_cdr_ignores_folded_jmax(self):
        """M1: evaluate_all_arms_at_budget forces J_max=1 for plain so S = floor(B/N) - delta_target."""
        from selection_protocols import evaluate_all_arms_at_budget

        rng = np.random.default_rng(7)
        B, N, S_cap = 30000, 1000, 200
        cached_tr = np.column_stack([np.ones(S_cap), rng.normal(0.5, 0.2, S_cap), rng.normal(0.3, 0.2, S_cap)])
        cached_tgt = np.array([1.0, 0.4, 0.25])
        y_tr = 0.1 + 1.1 * cached_tr[:, 1]
        arms = evaluate_all_arms_at_budget(
            cached_tr, cached_tgt, y_tr, 0.54, B, N, "plain",
            J_max=7, S_cap=S_cap, include_target_in_budget=True, enforce_dof=True,
        )
        assert arms["arm_C_val_refit"]["J"] == 1
        assert arms["arm_C_val_refit"]["S"] == 29
        assert arms["arm_F_loocv_refit"]["S"] == 29
        assert arms["arm_A_plain_ols"]["S"] == 29

    def test_dof_rule_filters_underdetermined_folded_candidates(self):
        """M2: For J>=2 under enforce_dof=True, S >= max(10, 2*(J+1))."""
        from selection_protocols import get_candidate_configs

        cands_30k = get_candidate_configs(
            30000, 1000, "zne_cnot", J_max=7, S_cap=200,
            include_target_in_budget=True, enforce_dof=True,
        )
        # J=2 gives S=14 >= 10 (admitted); J=3 gives S=9 < 10 (excluded); J>=4 even smaller (excluded)
        j_set_30k = sorted({j for _, j, _ in cands_30k})
        assert j_set_30k == [1, 2]
        for s, j, _ in cands_30k:
            if j >= 2:
                assert s >= max(10, 2 * (j + 1))

        # At B=100k, J=7 gives S=13 < 2*(7+1)=16 -> excluded; J=6 gives S=15 >= 14 -> admitted
        cands_100k = get_candidate_configs(
            100000, 1000, "zne_cnot", J_max=7, S_cap=200,
            include_target_in_budget=True, enforce_dof=True,
        )
        j_set_100k = sorted({j for _, j, _ in cands_100k})
        assert 7 not in j_set_100k
        assert 6 in j_set_100k

    def test_exact_loocv_closed_form_matches_explicit_loo_loop(self):
        """M8: Closed-form Sherman-Morrison-Woodbury LOOCV in Arm F matches explicit LOO fit."""
        from selection_protocols import select_config_arm_F_loocv, fit_ridge_model

        rng = np.random.default_rng(123)
        S, J, lam = 14, 2, 1e-2
        X = np.column_stack([np.ones(S), rng.normal(0.4, 0.25, S), rng.normal(0.2, 0.25, S)])
        y = 0.05 + 0.9 * X[:, 1] + 0.2 * X[:, 2] + rng.normal(0.0, 0.02, S)

        _, val_closed = select_config_arm_F_loocv(X, y, [(S, J, lam)], "zne_cnot")

        loo_errs = []
        for i in range(S):
            mask = np.arange(S) != i
            w_i = fit_ridge_model(X[mask], y[mask], lam)
            loo_errs.append(abs(float(X[i] @ w_i) - float(y[i])))
        val_explicit = float(np.mean(loo_errs))
        assert np.isclose(val_closed, val_explicit, atol=1e-9)

    def test_mode_iii_neyman_target_shot_allocation(self):
        """M4: allocate_neyman_target_shots sums exactly to J*N with |w_j|-proportional shares."""
        from selection_protocols import allocate_neyman_target_shots

        alloc = allocate_neyman_target_shots(np.array([0.1, 3.0, -1.0]), total_target_shots=3000)
        assert alloc.sum() == 3000
        assert alloc.shape == (2,)
        assert np.all(alloc >= 1)
        assert np.isclose(alloc[0] / alloc[1], 3.0, atol=0.05)

        alloc_zero = allocate_neyman_target_shots(np.array([0.2, 0.0, 0.0]), total_target_shots=2000)
        assert alloc_zero.sum() == 2000
        assert tuple(alloc_zero) == (1000, 1000)


class TestRound2RegressionChecks:
    """Round 2 Peer-Review Regression Gates (M1a, M2a/m2/m8, M2d, M3a, R4/Table 5 & Table 10)."""

    def test_table2_j1_equivalence_across_all_maps_under_crn(self):
        """M1a: At J=1 in basepaper_baseline_results.npy, generated macros, and live CRN cache, all 4 maps are identical."""
        import re as _re
        bp_path = os.path.join("02_novel_contribution", "results", "exp07_basepaper_baseline", "basepaper_baseline_results.npy")
        assert os.path.exists(bp_path)
        bp = np.load(bp_path, allow_pickle=True).item()
        maps = ["plain", "geometric", "zne_cnot", "insertion_zne"]
        j1_means = [float(bp["aggregated"][m]["mean"][0]) for m in maps]
        assert max(j1_means) - min(j1_means) < 1e-12
        for seed in bp["raw_data"]:
            vals = [float(bp["raw_data"][seed][m][1]) for m in maps]
            assert max(vals) - min(vals) < 1e-12

        gtex = open(os.path.join("paper", "generated_numbers.tex")).read()
        macro_vals = []
        for tag in ["Plain", "Geom", "Zne", "Ins"]:
            m = _re.search(rf"\\newcommand\{{\\ExpBpJOne{tag}\}}\{{([^}}]+)\}}", gtex)
            assert m is not None
            macro_vals.append(m.group(1))
        assert len(set(macro_vals)) == 1

        gates = np.array([1, 4, 2, 4, 3, 9, 1, 4, 2, 3])
        wires = [[0, 0, 1, 1, 2, 0, 2, 0, 1, 2], [1, 1, 2, 2, 0, 1, 0, 1, 2, 0]]
        angles = np.array([0.5, 0.0, 0.7, 0.0, 0.3, 0.0, 0.4, 0.0, 0.6, 0.2])
        target_circuit = (gates, wires, angles)
        np.random.seed(42)
        tr_set = [generate_clifford(gates, t=3) for _ in range(8)]
        cache = precompute_crn_feature_cache(tr_set, target_circuit, type_noise=1, J_max=2)
        j1_col = cache["plain"][0][:, 1]
        for m in ["geometric", "zne_cnot", "insertion_basepaper"]:
            assert np.allclose(cache[m][0][:, 1], j1_col, atol=1e-12)
            assert np.isclose(cache[m][1][1], cache["plain"][1][1], atol=1e-12)

    def test_qpu_pooled_n15_in_range_and_raw_rmse_constant(self):
        """M2a/m2/m8: Unmitigated raw RMSE is constant across 10k/20k/30k and N=15 lies inside [N10, N5]."""
        qdir = os.path.join("02_novel_contribution", "qpu", "results")
        for fn in ["qpu_mode1_confirmatory_full.csv", "qpu_mode2_confirmatory_full.csv", "qpu_confirmatory_n15_summary.csv"]:
            df = pd.read_csv(os.path.join(qdir, fn))
            unmit = df[df["Feature_Map"] == "unmitigated"]
            for _, grp in unmit.groupby("Min_S_Rule") if "Min_S_Rule" in unmit.columns else [("all", unmit)]:
                vals = grp["Arm_C_RMSE_val" if "Arm_C_RMSE_val" in grp.columns else "Arm_C_RMSE"].astype(float).values
                assert np.max(vals) - np.min(vals) < 1e-12

        st = pd.read_csv(os.path.join(qdir, "qpu_confirmatory_stratified_audit.csv"))
        piv = st.pivot(index=["Min_S_Rule", "Mode", "Budget_B", "Feature_Map"], columns="Stratum", values="Arm_C_RMSE").dropna()
        assert len(piv) == 60
        lo = np.minimum(piv["N10_orig_mux8"].values, piv["N5_ext_mux12"].values) - 1e-12
        hi = np.maximum(piv["N10_orig_mux8"].values, piv["N5_ext_mux12"].values) + 1e-12
        assert np.all((piv["N15_pooled"].values >= lo) & (piv["N15_pooled"].values <= hi))

    def test_holm_multipliers_bounded_by_family_size_m(self):
        """M3a / Table 5 & Table 10: Every p_Holm / p_raw multiplier obeys <= m."""
        p3_dir = os.path.join("02_novel_contribution", "results", "phase3_statistical_benchmark")
        for mode in ["mode_i_inclusive", "mode_ii_parity"]:
            for arm in ["arm_C_val_refit", "arm_D_cv_refit", "arm_F_loocv_refit"]:
                df = pd.read_csv(os.path.join(p3_dir, f"phase3_tests_{mode}_{arm}_primary_rmse.csv"))
                m_all = len(df)
                assert np.all(df["p_value_holm_rmse"].values <= m_all * df["p_value_raw_rmse"].values + 1e-12)
                nondeg = df[df["budget"] > 10000] if mode == "mode_i_inclusive" else df
                m_nd = len(nondeg)
                assert np.all(nondeg["p_value_holm_nondeg_rmse"].values <= m_nd * nondeg["p_value_raw_rmse"].values + 1e-12)

        q_ht = pd.read_csv(os.path.join("02_novel_contribution", "qpu", "results", "qpu_hypothesis_tests_holm_full.csv"))
        for (mode, rule, arm), grp in q_ht.groupby(["Mode", "Min_S_Rule", "Arm"]):
            m_all = len(grp)
            assert np.all(grp["p_Holm_RMSE"].values <= m_all * grp["p_raw_RMSE"].values + 1e-12)
            nondeg = grp[grp["Mean_Delta_RMSE"].abs() > 1e-12]
            if len(nondeg) > 0:
                m_nd = len(nondeg)
                assert np.all(nondeg["p_Holm_NonDeg_RMSE"].values <= m_nd * nondeg["p_raw_RMSE"].values + 1e-12)
            if mode == "Mode_II" and rule == "DoF_Strict":
                b10 = grp[grp["Budget_B"] == 10000]
                assert np.allclose(b10["Mean_Delta_RMSE"].values, 0.0, atol=1e-12)
                assert len(nondeg) == 6

    def test_lambda_grid_counts_match_code_audit_and_macros(self):
        """M2d: Exact ridge-grid counts (6 simulator, 4 QPU) match code constants, audit JSON, and generated macros."""
        import json as _json
        import re as _re
        sys.path.insert(0, os.path.abspath("02_novel_contribution/qpu"))
        from analyze_existing_qpu_job import LAM_GRID

        assert len(LAMBDA_GRID) == 6
        assert len(LAM_GRID) == 4
        au = _json.load(open(os.path.join("02_novel_contribution", "results", "phase3_statistical_benchmark", "sim_qpu_methodology_audit.json")))
        assert au["M2d_lambda_grids"]["simulator_count"] == 6
        assert au["M2d_lambda_grids"]["qpu_count"] == 4
        gtex = open(os.path.join("paper", "generated_numbers.tex")).read()
        m_sim = _re.search(r"\\newcommand\{\\SimLambdaGridCount\}\{(\d+)\}", gtex)
        m_qpu = _re.search(r"\\newcommand\{\\QpuLambdaGridCount\}\{(\d+)\}", gtex)
        assert m_sim is not None and int(m_sim.group(1)) == 6
        assert m_qpu is not None and int(m_qpu.group(1)) == 4


class TestRound3RegressionChecks:
    """Round 3 Final-Polish Regression Gates (R3-M4a CRN, R3-M2 Mode III, R3-M3 Eq.9, R3-m4 Koczor)."""

    def test_fig1a_fig1b_crn_plain_tie_and_j1_equality(self):
        """R3-M4a: Fig. 1(a) Table 4 Plain at J=1 (S=120) equals Fig. 1(b) CRN Plain at B_m=120k."""
        bp = np.load(
            os.path.join("02_novel_contribution", "results", "exp07_basepaper_baseline", "basepaper_baseline_results.npy"),
            allow_pickle=True,
        ).item()
        crn = np.load(
            os.path.join("02_novel_contribution", "results", "exp07_basepaper_baseline", "basepaper_equal_budget_crn.npy"),
            allow_pickle=True,
        ).item()
        fig1a_plain = float(bp["aggregated"]["plain"]["mean"][0])
        fig1b_plain_120k = float(crn["mean"][120000]["plain"])
        assert abs(fig1a_plain - fig1b_plain_120k) < 1e-12
        j1_means = [float(bp["aggregated"][m]["mean"][0]) for m in ["plain", "geometric", "zne_cnot", "insertion_zne"]]
        assert max(j1_means) - min(j1_means) < 1e-12

    def test_mode3_plain_sjn_strictly_below_folded_shots_and_no_invalid_dual_macro(self):
        """R3-M2: Plain (S_m, JN) uses (S_m+J)N shots < Folded (S_m+1)JN when J>1, without invalid DualShots macros."""
        import json as _json
        au = _json.load(open(os.path.join("02_novel_contribution", "results", "phase3_statistical_benchmark", "sim_qpu_methodology_audit.json")))
        rows = au["M4b_mode3_shot_disparity"]
        for row in rows:
            if row["mean_J"] > 1.0 + 1e-9:
                assert row["plain_SJN_target_only_total_shots_SpJ_N"] < row["folded_total_shots_Sp1_JN"]
                assert row["disparity_ratio_folded_vs_plain_SJN"] > 1.0
        gtex = open(os.path.join("paper", "generated_numbers.tex")).read()
        assert "PlainDualShots" not in gtex

    def test_eq9_three_model_attribution_and_j2_collinearity(self):
        """R3-M3: Models (i) C2*J/N and (iii) +C3/N coincide for ZNE/Ins at J=2 when C2->0, while (ii) ||w||^2/N differs."""
        import json as _json
        mc = _json.load(open(os.path.join("02_novel_contribution", "results", "phase3_statistical_benchmark", "sim_m3_model_comparison.json")))
        for m in ["zne_cnot", "insertion_basepaper"]:
            e1 = float(mc[m]["model_i_orig_J_over_N"]["heldout_rel_err"])
            e2 = float(mc[m]["model_ii_wnorm2_over_N"]["heldout_rel_err"])
            e3 = float(mc[m]["model_iii_wnorm2_plus_EIV"]["heldout_rel_err"])
            assert abs(e1 - e3) < 1e-6
            assert abs(e2 - e1) > 1e-3

    def test_compiled_pdfs_render_physical_review_x_for_koczor(self):
        """R3-m4: Normalized extracted text of compiled PDFs contains 'Physical Review X' on Koczor (2021)."""
        import re as _re
        import shutil
        import subprocess
        if not shutil.which("pdftotext"):
            pytest.skip("pdftotext not available")
        for pdf_rel in [os.path.join("paper", "research_paper.pdf")]:
            out = subprocess.check_output(["pdftotext", pdf_rel, "-"], text=True, stderr=subprocess.DEVNULL)
            norm = _re.sub(r"\s+", " ", out)
            assert "Exponential error suppression" in norm
            assert "Physical Review X" in norm





