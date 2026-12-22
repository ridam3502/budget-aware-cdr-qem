@echo off
REM ==============================================================================
REM Base Paper Runner: Fixed-S Protocol Baseline Replication
REM Reference: Perez-Guijarro et al., IEEE TQE 2026
REM Reproduces the baseline fixed S=120 protocol across J=1..15
REM ==============================================================================

echo ================================================================================
echo Running Section 1: Base Paper Implementation and Baseline Replication
echo ================================================================================

IF EXIST ".\venv\Scripts\python.exe" (
    SET PYTHON=.\venv\Scripts\python.exe
) ELSE (
    SET PYTHON=python
)

echo Using Python executable: %PYTHON%
%PYTHON% --version

echo.
echo Running Base-Paper Fixed S=120 Baseline Replication...
%PYTHON% 02_novel_contribution\experiments\basepaper_baseline.py
IF %ERRORLEVEL% NEQ 0 GOTO ERROR

echo.
echo ================================================================================
echo BASE PAPER BASELINE REPLICATION COMPLETED SUCCESSFULLY!
echo Results saved in: 02_novel_contribution\results\exp07_basepaper_baseline\
echo ================================================================================
EXIT /B 0

:ERROR
echo.
echo ################################################################################
echo ERROR: Execution failed with exit code %ERRORLEVEL%
echo ################################################################################
EXIT /B %ERRORLEVEL%
