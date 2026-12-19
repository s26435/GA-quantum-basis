import argparse
import os
import warnings
from pathlib import Path

from src.execution import execution_pool


def configure(input_path, seed_path=None):
    import json
    from hashlib import sha256

    from src.build_input import load_params, parse_basis, resolve_seed
    from src.config import GA_cfg
    from src.globals import BASE_DIR

    text = input_path.read_text(encoding="utf-8")
    blocks = parse_basis(text.splitlines(True))
    if seed_path is None and blocks[0].exponents is None:
        for name in ("BE", "CA", "CS", "RU", "SE", "SI", "TH", "TH_BIG"):
            template = BASE_DIR / "templates" / f"INPUT_{name}"
            if template.is_file() and text == template.read_text(encoding="utf-8"):
                element = name.split("_")[0]
                seed_path = BASE_DIR / "seeds" / f"{element}.json"
                break
    supplied = None
    if seed_path is not None:
        supplied, mask = load_params(seed_path)
        if mask is not None and not all(mask):
            raise ValueError("Initial seed must contain the complete unmasked basis")
    seed = resolve_seed(blocks, supplied)
    sizes = tuple(b.size for b in blocks)
    cfg = GA_cfg(input_path=str(input_path.resolve()), blocks=sizes, genome_size=sum(sizes))
    key = sha256((text + json.dumps(seed)).encode()).hexdigest()[:20]
    cfg.cmocorr_reference_dir = str(Path(cfg.cmocorr_reference_dir) / key)
    return cfg, seed


def run(executor, cfg, seed):
    import torch

    from src.config import save_config
    from src.ga import GA
    from src.util import lg

    warnings.filterwarnings("ignore", category=FutureWarning)
    ga = GA(cfg, executor=executor)
    best_genome, best_mask, best_fit, best_energy, best_input = ga.run(seed)
    lg("BEST_FIT:" + str(best_fit), 1)
    lg("BEST_energy:" + str(best_energy), 1)
    lg("BEST_ALPHA:" + str(torch.exp(best_genome).tolist()), 1)
    lg("MASK: " + str(best_mask.tolist()), 1)
    lg("Best path" + str(best_input), 1)

    save_config(cfg, "config.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mpi", action="store_true", help="Distribute MOLCAS cases across MPI ranks"
    )
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().with_name("INPUT"))
    parser.add_argument("--seed", type=Path, help="Exponent list (JSON or whitespace-separated)")
    parser.add_argument(
        "--check-input", action="store_true", help="Validate the basis without running GA"
    )
    parser.add_argument(
        "--min-mask-size", type=int, help="Override the minimum number of active exponents"
    )
    args = parser.parse_args()
    if not args.mpi and any(
        int(os.getenv(k, "1")) > 1
        for k in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_STEP_NUM_TASKS")
    ):
        parser.error("Use --mpi when launching multiple tasks")
    with execution_pool(args.mpi) as executor:
        if not args.mpi or executor is not None:
            try:
                cfg, seed = configure(args.input, args.seed)
            except (ValueError, OSError) as exc:
                parser.error(str(exc))
            if args.min_mask_size is not None:
                cfg.min_mask_size = args.min_mask_size
            if args.check_input:
                print(f"INPUT: {cfg.input_path} | blocks: {cfg.blocks} | seed: {seed}")
            elif not 1 <= cfg.min_mask_size <= cfg.genome_size:
                parser.error(f"Set --min-mask-size between 1 and {cfg.genome_size}")
            else:
                run(executor, cfg, seed)
