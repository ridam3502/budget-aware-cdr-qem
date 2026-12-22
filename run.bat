@echo off
REM ==============================================================================
REM Master Execution Pipeline for Budget-Aware Clifford Data Regression (CDR)
REM Reference: Perez-Guijarro et al., IEEE TQE 2026
REM Evaluates CDR feature maps under an equal quantum execution budget:
REM   B_m(S, J, N) = S * K_m(J) * N  (K_plain = 1, K_folded = J)
REM ==============================================================================

echo ================================================================================
echo Starting Budget-Aware CDR Full Experimental Suite
echo ================================================================================

IF EXIST ".\venv\Scripts\python.exe" (
    SET PYTHON=.\venv\Scripts\python.exe
) ELSE (
    SET PYTHON=python
)

echo Using Python executable: %PYTHON%
%PYTHON% --version

echo.
echo [Stage 1/14] Foundation Budget Sweep (B in [10k, 50k, 100k])
%PYTHON% 02_novel_contribution\experiments\budget_experiments.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 2/14] Noise Level Sweep across 5 Seeds (p_CNOT in [0.01, 0.05, 0.1])
%PYTHON% 02_novel_contribution\experiments\experiment_2_noise_levels.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 3/14] Extended Denser Noise Sweep (p_CNOT in [0.001, 0.005, 0.2])
%PYTHON% 02_novel_contribution\experiments\experiment_2b_dense_noise.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 4/14] Noise Channel Sweep (Depolarizing, Amp Damping, Phase Damping)
%PYTHON% 02_novel_contribution\experiments\experiment_3_noise_types.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 5/14] Practical Validation Selector vs Oracle (80/20 Train/Val Split)
%PYTHON% 02_novel_contribution\experiments\experiment_4_validation_selector.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 6/14] Validation Split Sensitivity (70/30, 80/20, 90/10 Splits)
%PYTHON% 02_novel_contribution\experiments\validation_split_sensitivity.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 7/14] Crossover Budget B* Analysis & Empirical Scaling
%PYTHON% 02_novel_contribution\experiments\experiment_5_crossover_analysis.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 8/14] Base-Paper Baseline Replication (Fixed S = 120, Varying J)
%PYTHON% 02_novel_contribution\experiments\basepaper_baseline.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 9/14] Multi-Circuit Generalization (5 Distinct Target Circuits)
%PYTHON% 02_novel_contribution\experiments\multi_circuit_experiment.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 10/14] System Size Scaling (n = 3, 4, 5 Qubits)
%PYTHON% 02_novel_contribution\experiments\n_scaling_experiment.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 11/14] QFT Algorithm Benchmark (Structured 3-Qubit Circuit, 21 Gates)
%PYTHON% 02_novel_contribution\experiments\qft_budget_experiment.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 12/14] Formal Statistical Analysis (Hypothesis Tests, 95%% CIs, Cohen's d)
%PYTHON% 02_novel_contribution\experiments\statistical_analysis.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 13/14] Publication-Quality Figures Generation (Figures A-H, PNG and PDF)
%PYTHON% 02_novel_contribution\experiments\plot_final_figures.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo [Stage 14/14] Academic Report Synthesis (docs/reports/REPORT.md)
%PYTHON% 02_novel_contribution\experiments\generate_report.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo ================================================================================
echo ALL EXPERIMENTAL WORKFLOWS COMPLETED SUCCESSFULLY!
echo ================================================================================
EXIT /B 0

:ERROR
echo.
echo ################################################################################
echo ERROR: Execution failed with exit code %ERRORLEVEL%
echo ################################################################################
EXIT /B %ERRORLEVEL%
