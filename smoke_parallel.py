"""Run locally or under mpiexec from the project directory on a shared filesystem."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.execution import execution_pool


def check(pool):
    import torch

    from src.config import GA_cfg
    from src.ga import GA

    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        root = Path(tmp)
        stub = root / "molcas"
        stub.write_text("#!/bin/sh\necho ':: CASPT2 Root 1 Total energy: -50.0'\n")
        stub.chmod(0o700)
        cfg = GA_cfg(
            work_root=tmp,
            db_path=str(root / "test.sqlite"),
            molcas_cmd=str(stub),
            cmocorr_enabled=False,
            local_max_workers=2,
            error_ground_truth=-100,
        )
        ga = GA(cfg, executor=pool)
        pop = torch.arange(cfg.genome_size).remainder(12).float().repeat(4, 1)
        pop += torch.arange(4).reshape(-1, 1) * 0.1
        for gen in range(2):
            ga._gen_idx = gen
            scores = ga.fitness(pop, torch.ones_like(pop), "pop")
            expected = -50 + cfg.start_lambda * ga._last_sanitized_masks.sum(1)
            torch.testing.assert_close(scores, expected)
        print("OK", scores.tolist())


if __name__ == "__main__":
    mpi = "--mpi" in sys.argv
    with execution_pool(mpi) as executor:
        if not mpi or executor is not None:
            check(executor)
