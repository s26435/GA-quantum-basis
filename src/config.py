import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from .globals import BASE_DIR, BLOCKS, DEFAULT_REFERENCE_DIR, DEFAULT_WORK_ROOT


@dataclass
class GA_cfg:
    ground_truth: float | None = None
    error_ground_truth: float | None = None
    population_size: int = 30
    device: str = "cpu"
    generations: int = 1000
    genome_size: int = sum(BLOCKS)
    blocks: tuple[int, ...] | None = None
    input_path: str = str(BASE_DIR / "INPUT")

    min_mask_size: int = 19

    start_lambda: float = 5e-2
    end_lambda: float = 5e-3
    error_start: float = 5e-1
    error_end: float = 3e-4

    error_threshold_early_stopping: float = 1e-6
    early_stopping_patience: int = 500

    # Genetic operators
    elite_frac: float = 0.2
    tournament_k: int = 3
    crossover_p: float = 0.9
    mutation_p: float = 0.6
    mutation_sigma: float = 10
    mask_flip_p: float = 0.01

    # Population generator
    zdim: int = 16
    gen_percent: float = 0.3

    lr: float = 1e-3
    weight_decay: float = 1e-4

    # Execution
    local_max_workers: int = int(os.environ.get("GA_LOCAL_WORKERS", "15"))
    min_free_gib: float = float(os.environ.get("GA_MIN_FREE_GIB", "150"))

    work_root: str = str(DEFAULT_WORK_ROOT)
    python_bin: str = sys.executable
    molcas_cmd: str = os.environ.get("GA_MOLCAS_CMD", "molcas")
    molcas_root: str = os.environ.get("MOLCAS", "")
    molcas_dir: str = molcas_root

    cmocorr_enabled: bool = True
    cmocorr_ref_orb: str | None = None
    cmocorr_bootstrap_from_seed: bool = True
    cmocorr_reference_dir: str = str(DEFAULT_REFERENCE_DIR)
    include_orginal_seed: bool = False

    cmocorr_t1: float = 0.90
    cmocorr_t2: float = 0.95
    cmocorr_lambda: float = 1e-6
    cmocorr_fail_penalty: float = 1e4

    log_level: int = 1

    db_path: str = os.environ.get("GA_DB_PATH", "cache/energy.sqlite")

    model_from_file: bool = False
    model_load_path: str = "model_be.ckpt"
    model_save_path: str = "model_be.ckpt"

    energy_run_timeout: int = 60 * 5


def save_config(config, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=4)


def load_config(path: str | Path) -> GA_cfg:
    with open(path, "r") as f:
        data = json.load(f)
    return GA_cfg(**data)
