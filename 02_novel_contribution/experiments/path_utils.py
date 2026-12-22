import os
import sys

EXPERIMENTS_DIR = os.path.dirname(os.path.abspath(__file__))

def _find_repo_root():
    cur = EXPERIMENTS_DIR
    while cur and os.path.dirname(cur) != cur:
        if os.path.exists(os.path.join(cur, "01_base_paper")) or os.path.exists(os.path.join(cur, "PROJECT.md")):
            return cur
        cur = os.path.dirname(cur)
    return os.path.dirname(os.path.dirname(EXPERIMENTS_DIR))

ROOT_DIR = _find_repo_root()
BASE_PAPER_DIR = os.path.join(ROOT_DIR, '01_base_paper')
NOVEL_DIR = os.path.join(ROOT_DIR, '02_novel_contribution')

BASE_SCRIPTS_DIR = os.path.join(BASE_PAPER_DIR, 'scripts')
BASE_DATA_DIR = os.path.join(BASE_PAPER_DIR, 'data')

RESULTS_DIR = os.path.join(NOVEL_DIR, 'results')
FIGURES_DIR = os.path.join(NOVEL_DIR, 'figures')
STATISTICS_DIR = os.path.join(NOVEL_DIR, 'statistics')
SCRIPTS_CDR_DIR = BASE_SCRIPTS_DIR

# Ensure standard import paths are available across both sections
for p in [ROOT_DIR, EXPERIMENTS_DIR, BASE_SCRIPTS_DIR, SCRIPTS_CDR_DIR, NOVEL_DIR, BASE_PAPER_DIR]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

FILE_MAPPING = {
    'results.npy': os.path.join(RESULTS_DIR, 'exp01_budget_sweep', 'results.npy'),
    'noise_results.npy': os.path.join(RESULTS_DIR, 'exp02_noise_levels', 'noise_results.npy'),
    'type_results.npy': os.path.join(RESULTS_DIR, 'exp03_noise_types', 'type_results.npy'),
    'selector_results.npy': os.path.join(RESULTS_DIR, 'exp04_validation_selector', 'selector_results.npy'),
    'validation_split_sensitivity.npy': os.path.join(RESULTS_DIR, 'exp05_split_sensitivity', 'validation_split_sensitivity.npy'),
    'crossover_results.npy': os.path.join(RESULTS_DIR, 'exp06_crossover_analysis', 'crossover_results.npy'),
    'basepaper_baseline_results.npy': os.path.join(RESULTS_DIR, 'exp07_basepaper_baseline', 'basepaper_baseline_results.npy'),
    'multi_circuit_results.npy': os.path.join(RESULTS_DIR, 'exp08_multi_circuit', 'multi_circuit_results.npy'),
    'n_scaling_results.npy': os.path.join(RESULTS_DIR, 'exp09_system_scaling', 'n_scaling_results.npy'),
    'qft_results.npy': os.path.join(RESULTS_DIR, 'exp10_qft_benchmark', 'qft_results.npy'),
    'stats_results.txt': os.path.join(STATISTICS_DIR, 'stats_results.txt'),
    'stats_table.csv': os.path.join(STATISTICS_DIR, 'stats_table.csv'),
}

def resolve_path(filename):
    """
    Resolve file path across organized results, figures, statistics, or root.
    Returns the absolute path if found, or default fallback.
    """
    if filename in FILE_MAPPING and os.path.exists(FILE_MAPPING[filename]):
        return FILE_MAPPING[filename]
    if os.path.exists(filename):
        return filename
    root_cand = os.path.join(ROOT_DIR, filename)
    if os.path.exists(root_cand):
        return root_cand
    for folder in [RESULTS_DIR, FIGURES_DIR, STATISTICS_DIR]:
        if os.path.exists(folder):
            for r, _, files in os.walk(folder):
                if filename in files:
                    return os.path.join(r, filename)
    # Default to mapping if registered
    return FILE_MAPPING.get(filename, filename)

def save_result(filename, data):
    """
    Save numpy results payload to the organized results directory.
    """
    import numpy as np
    target = FILE_MAPPING.get(filename, os.path.join(RESULTS_DIR, filename))
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    np.save(target, data, allow_pickle=True)
    return target

def get_figures_dir():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    return FIGURES_DIR

def get_statistics_dir():
    os.makedirs(STATISTICS_DIR, exist_ok=True)
    return STATISTICS_DIR

def get_results_dir(exp_folder=None):
    if exp_folder:
        d = os.path.join(RESULTS_DIR, exp_folder)
    else:
        d = RESULTS_DIR
    os.makedirs(d, exist_ok=True)
    return d
