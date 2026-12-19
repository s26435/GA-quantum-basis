import csv
import math
import shutil
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch

from src.build_input import parse_basis
from src.cache import CacheDatabase, CaseResult, hash_case_context
from src.config import GA_cfg
from src.energy import run_energy_case
from src.globals import BLOCKS, population_handle
from src.model import GaussianPolicy, PopGenerator
from src.parse_energy import main_with_return
from src.util import (
    clear_molcas_work,
    lg,
    make_initial_population_from_seed,
    sanitize_blocks,
)


@dataclass
class Candidate:
    base_loss: float
    energy: float
    genome: torch.Tensor
    mask: torch.Tensor
    target: tuple[int, int]


def update_best(archive, base_losses, energies, genomes, masks, generation, weight, floor):
    # Equal lengths have the same slope. Keep separate candidates near the
    # rejection floor, where a smaller weight can disqualify the leader.
    for i, base in enumerate(base_losses):
        if base is None:
            continue
        length = int(masks[i].sum().item())
        key = (length, base if base <= floor else None)
        if key not in archive or base < archive[key].base_loss:
            archive[key] = Candidate(
                base,
                float(energies[i]),
                genomes[i].detach().clone(),
                masks[i].detach().clone(),
                (generation, i),
            )

    scores = ((c.base_loss + weight * n, c) for (n, _), c in archive.items())
    eligible = ((score, c) for score, c in scores if score > floor)
    return min(eligible, key=lambda pair: pair[0], default=None)


class GA:
    def __init__(self, config: GA_cfg, *, executor: Executor | None = None):
        self.executor = executor
        self.cfg = config
        self.template = Path(config.input_path).read_text(encoding="utf-8")
        sizes = [b.size for b in parse_basis(self.template.splitlines(True))]
        if sizes != list(config.blocks or BLOCKS) or sum(sizes) != config.genome_size:
            raise ValueError(f"INPUT blocks {sizes} differ from configured GA dimensions")
        self.device = config.device

        self.baseline = None
        self.baseline_beta = 0.9

        self._last_sanitized_population: torch.Tensor | None = None
        self._last_sanitized_masks: torch.Tensor | None = None

        self.energy_cache = CacheDatabase(config.db_path)
        self.n_elite = max(1, int(self.cfg.elite_frac * self.cfg.population_size))
        self.n_gen = max(
            0,
            min(
                int(self.cfg.population_size * self.cfg.gen_percent),
                self.cfg.population_size - self.n_elite,
            ),
        )

        if self.n_gen <= 0:
            raise ValueError(
                f"Number of generated genomes must be greater then 0 but is {self.n_gen}"
            )

        self.current_sigma = self.cfg.mutation_sigma

        self.n_offspring = max(0, self.cfg.population_size - self.n_elite - self.n_gen)

        self.generator = PopGenerator(
            population_size=self.n_gen,
            genome_size=config.genome_size,
            zdim=config.zdim,
        ).to(self.device)

        self.policy = GaussianPolicy(self.n_gen, self.cfg.zdim).to(self.device)

        self.opt = torch.optim.AdamW(
            self.policy.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )

        self.opt_g = torch.optim.AdamW(
            self.generator.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )

        if not Path(self.cfg.model_load_path).exists() and self.cfg.model_from_file:
            raise FileNotFoundError(f"Model checkpoint file not found: {self.cfg.model_load_path}")

        if self.cfg.model_from_file:
            ckpt = torch.load(self.cfg.model_load_path, map_location=self.cfg.device)

            self.generator.load_state_dict(ckpt["generator"])
            self.policy.load_state_dict(ckpt["policy"])

            self.opt.load_state_dict(ckpt["opt"])
            self.opt_g.load_state_dict(ckpt["opt_g"])

        self.err_ema = None
        self.err_ema_beta = 0.9

        self._cmocorr_refs_by_sig: dict[str, str] = {}
        self._resolved_cmocorr_ref_orb: str | None = None
        self._last_raw_energies: torch.Tensor | None = None

    def _mask_signature(self, mask: list[bool] | torch.Tensor) -> str:
        """Sanitized masks pack active orbitals at the start of each block."""
        if isinstance(mask, torch.Tensor):
            mask = (mask.detach().cpu() > 0.5).to(torch.uint8).tolist()

        return "".join("1" if bool(x) else "0" for x in mask)

    def _reference_file_for_signature(self, sig: str) -> Path:
        ref_dir = Path(self.cfg.cmocorr_reference_dir).resolve()
        ref_dir.mkdir(parents=True, exist_ok=True)
        return ref_dir / f"reference_sig_{sig}.orb"

    def _load_persisted_references(self):
        ref_dir = Path(self.cfg.cmocorr_reference_dir).resolve()
        if not ref_dir.exists():
            return

        for p in ref_dir.glob("reference_sig_*.orb"):
            name = p.stem  # reference_sig_101110...
            sig = name[len("reference_sig_") :]
            if sig:
                self._cmocorr_refs_by_sig[sig] = str(p.resolve())

    def _update_mutation_sigma(self, generation):
        self.current_sigma = self.cfg.mutation_sigma * (
            1 - (math.log(1 + generation)) / (math.log(1 + self.cfg.generations))
        )

    def _register_reference_for_signature(
        self,
        sig: str,
        orbital_file: str | Path,
        overwrite: bool = False,
    ):
        src = Path(orbital_file).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Reference source orbital does not exist: {src}")

        dst = self._reference_file_for_signature(sig)

        if dst.exists() and not overwrite:
            self._cmocorr_refs_by_sig[sig] = str(dst.resolve())
            return

        shutil.copy2(src, dst)
        self._cmocorr_refs_by_sig[sig] = str(dst.resolve())

    def _pick_reference_for_signature(self, sig: str) -> str | None:
        if not self.cfg.cmocorr_enabled:
            return None
        return self._cmocorr_refs_by_sig.get(sig)

    def _prepare_case_files(self, target_dir: Path):
        target_dir.mkdir(parents=True, exist_ok=True)
        base = Path(__file__).resolve().parent

        (target_dir / "INPUT.template").write_text(self.template, encoding="utf-8")
        shutil.copy2(base / "build_input.py", target_dir / "build_input.py")
        shutil.copy2(base / "parse_energy.py", target_dir / "parse_energy.py")

        if self.cfg.cmocorr_enabled:
            shutil.copy2(base / "parse_cmocorr.py", target_dir / "parse_cmocorr.py")

    def _resolve_cmocorr_reference(self, seed_alphas: list[float]):
        if not self.cfg.cmocorr_enabled:
            self._cmocorr_refs_by_sig = {}
            self._resolved_cmocorr_ref_orb = None
            return

        self._load_persisted_references()

        full_mask = [True] * len(seed_alphas)
        seed_sig = self._mask_signature(full_mask)

        if self.cfg.cmocorr_ref_orb is not None:
            p = Path(self.cfg.cmocorr_ref_orb).expanduser().resolve()
            if not p.exists():
                raise FileNotFoundError(f"CMOCORR reference orbital file not found: {p}")

            self._cmocorr_refs_by_sig[seed_sig] = str(p)
            self._resolved_cmocorr_ref_orb = str(p)

            lg(
                f"Using external CMOCORR reference for signature={seed_sig}: {p}",
                self.cfg.log_level,
            )
            return

        cached_ref = self._reference_file_for_signature(seed_sig)
        if cached_ref.exists():
            self._cmocorr_refs_by_sig[seed_sig] = str(cached_ref.resolve())
            self._resolved_cmocorr_ref_orb = str(cached_ref.resolve())

            lg(
                f"Using cached bootstrap CMOCORR reference for signature={seed_sig}: {cached_ref}",
                self.cfg.log_level,
            )
            return

        if not self.cfg.cmocorr_bootstrap_from_seed:
            raise RuntimeError(
                "CMOCORR is enabled, but no cmocorr_ref_orb was given and bootstrap is disabled."
            )

        ref_dir = Path(self.cfg.cmocorr_reference_dir).resolve()
        self._prepare_case_files(ref_dir)

        molcas_cmd = getattr(self.cfg, "molcas_cmd", self.cfg.molcas_dir)

        lg(
            f"Building bootstrap CMOCORR reference from original seed for signature={seed_sig}...",
            self.cfg.log_level,
        )

        result = run_energy_case(
            i=0,
            alphas=list(seed_alphas),
            mask=full_mask,
            gen_dir_str=str(ref_dir),
            python_bin=self.cfg.python_bin,
            molcas_cmd=molcas_cmd,
            molcas_root=self.cfg.molcas_root,
            case="reference",
            mask_lambda=0.0,
            cmocorr_enabled=False,
            cmocorr_ref_orb=None,
            cmocorr_t1=self.cfg.cmocorr_t1,
            cmocorr_t2=self.cfg.cmocorr_t2,
            cmocorr_lambda=0.0,
            cmocorr_fail_penalty=self.cfg.cmocorr_fail_penalty,
            time_out=self.cfg.energy_run_timeout,
        )

        if result.valid != 1 or not math.isfinite(result.energy):
            raise RuntimeError(
                "Bootstrap reference calculation failed:\n"
                f"reason: {result.failure_reason}\n"
                f"run_out: {result.run_out_path}\n"
                f"orbital_file: {result.orbital_file}\n"
            )

        if result.orbital_file is None:
            raise RuntimeError(
                "Bootstrap reference calculation finished, but no orbital file was found.\n"
                f"run_out: {result.run_out_path}\n"
                f"failure_reason: {result.failure_reason}\n"
            )

        self._register_reference_for_signature(
            sig=seed_sig,
            orbital_file=result.orbital_file,
            overwrite=True,
        )

        self._resolved_cmocorr_ref_orb = self._cmocorr_refs_by_sig[seed_sig]

        lg(
            f"Bootstrap CMOCORR reference created for signature={seed_sig}: \n{self._resolved_cmocorr_ref_orb}",
            self.cfg.log_level,
        )

    def fitness(self, population: torch.Tensor, pop_mask: torch.Tensor, case: str) -> torch.Tensor:
        """Evaluate a batch using the same penalty weights for fresh and cached energies."""

        size = population.size(0)
        gen_dir = Path(self.cfg.work_root) / f"gen_{self._gen_idx:04d}"
        self._prepare_case_files(gen_dir)
        pop_cpu = population.detach().cpu()
        mask_cpu = pop_mask.detach().cpu()
        mask_lambda = float(getattr(self, "_current_lambda", self.cfg.start_lambda))
        penalty = 1e4
        losses = [penalty] * size
        raw_energies = [float("nan")] * size
        base_losses = [None] * size
        alphas_all, mask_all = [], []
        pending = []

        def record(idx, energy, orbital_penalty):
            base = energy + self.cfg.cmocorr_lambda * orbital_penalty
            total = base + mask_lambda * sum(mask_all[idx])
            if math.isfinite(total):
                base_losses[idx] = base
                if total > self.cfg.error_ground_truth:
                    losses[idx] = total
            if math.isfinite(energy):
                raw_energies[idx] = energy

        # Resolve all references before any worker can register new orbitals.
        for i in range(size):
            alphas, mask = sanitize_blocks(
                torch.exp(pop_cpu[i]),
                (mask_cpu[i] > 0.5).float(),
                blocks=self.cfg.blocks or BLOCKS,
                lo=1e-6,
                hi=1e12,
                min_ratio=1.2,
            )
            alphas_all.append(alphas.tolist())
            mask_all.append(mask.bool().tolist())
            if sum(mask_all[i]) < self.cfg.min_mask_size:
                losses[i] = penalty * 10.0
                continue
            signature = self._mask_signature(mask_all[i])
            reference = self._pick_reference_for_signature(signature)
            key = hash_case_context(
                alphas=alphas,
                mask=mask,
                template_path=gen_dir / "INPUT.template",
                ref_orb_path=reference,
                cmocorr_t1=self.cfg.cmocorr_t1,
                cmocorr_t2=self.cfg.cmocorr_t2,
                cmocorr_enabled=reference is not None,
            )
            hit = self.energy_cache.check(key)
            if hit is not None and hit["valid"]:
                record(i, hit["energy"], hit["orbital_penalty"])
            else:
                pending.append((i, key, signature, reference))

        if pending:
            python_bin = self.cfg.python_bin
            molcas_cmd = getattr(self.cfg, "molcas_cmd", self.cfg.molcas_dir)
            max_workers = max(1, int(self.cfg.local_max_workers))

            futures = {}
            # The MPI pool belongs to the launcher and spans all generations.
            pool = (
                nullcontext(self.executor)
                if self.executor is not None
                else ProcessPoolExecutor(max_workers=max_workers)
            )
            with pool as ex:
                for idx, key, signature, reference in pending:
                    lg(f"Calculating fitness for {idx}...")
                    fut = ex.submit(
                        run_energy_case,
                        idx,
                        alphas_all[idx],
                        mask_all[idx],
                        str(gen_dir),
                        python_bin,
                        molcas_cmd,
                        self.cfg.molcas_root,
                        case,
                        mask_lambda,
                        reference is not None,
                        reference,
                        self.cfg.cmocorr_t1,
                        self.cfg.cmocorr_t2,
                        self.cfg.cmocorr_lambda,
                        self.cfg.cmocorr_fail_penalty,
                        self.cfg.energy_run_timeout,
                    )
                    futures[fut] = key, signature, reference
                for fut in as_completed(futures):
                    cache_key, signature, reference = futures[fut]
                    try:
                        result: CaseResult = fut.result()
                    except Exception as e:
                        lg(
                            f"Worker future crashed for signature={signature}: {e!r}",
                            self.cfg.log_level,
                        )
                        continue
                    idx = result.idx
                    if not result.valid:
                        continue
                    record(idx, result.energy, result.orbital_penalty)
                    self.energy_cache.load(cache_key, result)
                    if (
                        self.cfg.cmocorr_enabled
                        and reference is None
                        and result.valid == 1
                        and math.isfinite(float(result.energy))
                        and result.orbital_file is not None
                        and signature not in self._cmocorr_refs_by_sig
                    ):
                        try:
                            self._register_reference_for_signature(
                                sig=signature,
                                orbital_file=result.orbital_file,
                                overwrite=False,
                            )
                            lg(
                                f"Registered new CMOCORR reference for signature={signature} "
                                f"(mask_len={sum(mask_all[idx])}) from {result.orbital_file}",
                                self.cfg.log_level,
                            )
                        except Exception as e:
                            lg(
                                f"Failed to register CMOCORR reference for signature={signature}: {e!r}",
                                self.cfg.log_level,
                            )

        self._last_base_losses = base_losses
        self._last_raw_energies = torch.tensor(
            raw_energies, dtype=torch.float32, device=population.device
        )

        self._last_sanitized_population = torch.log(
            torch.tensor(
                alphas_all,
                dtype=torch.float32,
                device=population.device,
            ).clamp_min(1e-30)
        )

        self._last_sanitized_masks = torch.tensor(
            mask_all,
            dtype=torch.float32,
            device=population.device,
        )

        return torch.tensor(losses, dtype=torch.float32, device=population.device)

    def lambda_from_error(self, err_abs):
        cfg = self.cfg
        progress = (err_abs - cfg.error_end) / (cfg.error_start - cfg.error_end)
        weight = max(0.0, min(1.0, progress))
        return cfg.end_lambda + (cfg.start_lambda - cfg.end_lambda) * weight

    def _tournament_select(self, fit: torch.Tensor, n_select: int) -> torch.Tensor:
        B = fit.size(0)
        k = self.cfg.tournament_k
        idx = torch.randint(0, B, (n_select, k), device=fit.device)
        cand_fit = fit[idx]
        winners = idx[torch.arange(n_select, device=fit.device), torch.argmin(cand_fit, dim=1)]
        return winners

    def _uniform_crossover(
        self, p1: torch.Tensor, m1: torch.Tensor, p2: torch.Tensor, m2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.rand(()) > self.cfg.crossover_p:
            return p1.clone(), m1.clone()

        from_first = torch.rand_like(p1) < 0.5
        child_p = torch.where(from_first, p1, p2)
        child_m = torch.where(from_first, m1, m2)
        return child_p, child_m

    def _ensure_block_nonempty(self, a_row: torch.Tensor, m_row: torch.Tensor) -> torch.Tensor:
        off = 0
        m = m_row.clone()
        for n in self.cfg.blocks or BLOCKS:
            mb = m[off : off + n]
            if mb.sum() < 0.5:
                ab = a_row[off : off + n]
                j = torch.argmax(ab)
                m[off + j] = 1.0
            off += n
        return m

    def _mutate(self, x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _ = x.shape
        if self.cfg.mutation_p > 0:
            do_mut = (torch.rand(B, 1, device=x.device) < self.cfg.mutation_p).float()
            noise = torch.randn_like(x) * self.current_sigma
            x = x + do_mut * noise
        m = (m > 0.5).float()
        if self.cfg.mask_flip_p > 0:
            flip = (torch.rand_like(m) < self.cfg.mask_flip_p).float()
            m = torch.abs(m - flip)  # xor

        for i in range(B):
            m[i] = self._ensure_block_nonempty(torch.exp(x[i]), m[i])

        return x, m

    def _breed(self, pop, pop_mask, fit):
        elite_idx = torch.argsort(fit)[: self.n_elite]
        lg(f"Choosen elites: {elite_idx}", self.cfg.log_level)
        elite = pop[elite_idx].detach()
        elite_mask = pop_mask[elite_idx].detach()
        lg("Cross and mutating...", self.cfg.log_level)
        if self.n_offspring == 0:
            return elite, elite_mask

        indices = self._tournament_select(fit, self.n_offspring * 2)
        parents, masks = pop[indices], pop_mask[indices]
        children, child_masks = [elite], [elite_mask]
        # Draw crossover and mutation noise per pair to preserve the RNG sequence.
        for i in range(0, len(indices), 2):
            child, mask = self._uniform_crossover(
                parents[i], masks[i], parents[i + 1], masks[i + 1]
            )
            child, mask = self._mutate(child.unsqueeze(0), mask.unsqueeze(0))
            children.append(child)
            child_masks.append(mask)
        return torch.cat(children), torch.cat(child_masks)

    def run(self, seed_alphas: list[float]):
        """Evolve the population and return the best genome, mask, fitness, energy and case path."""

        lg("Initializing population...", self.cfg.log_level)
        pop, pop_mask = make_initial_population_from_seed(
            seed_alphas,
            self.cfg.population_size,
            device=self.device,
            include_orginal=self.cfg.include_orginal_seed,
            blocks=self.cfg.blocks or BLOCKS,
        )

        lg("Initializing policy model...", self.cfg.log_level)

        archive = {}
        best_err_seen = float("inf")
        best_mask_len_seen = float("inf")
        patience_counter = 0

        curr_lambda = self.cfg.start_lambda
        self._current_lambda = curr_lambda
        self._resolve_cmocorr_reference(seed_alphas)

        if self.cfg.ground_truth is None:
            self.cfg.ground_truth = main_with_return(
                Path(self.cfg.cmocorr_reference_dir) / "reference_case_0000/run.out"
            )
            lg(f"Ground truth:{self.cfg.ground_truth}", self.cfg.log_level)

        if self.cfg.error_ground_truth is None:
            self.cfg.error_ground_truth = self.cfg.ground_truth + self.cfg.ground_truth * 0.1
            lg(f"Error ground truth:{self.cfg.error_ground_truth}", self.cfg.log_level)

        lg("Starting GA...", self.cfg.log_level)
        handle = Path("metrics.csv")
        handle.touch(exist_ok=True)
        with open(handle, "a") as f:
            f.write(
                "generation,generator_loss,gen_non_penalty_rate,ga_non_penalty_rate,best_fit,mean_fit,average_length,best_len,best_energy,error,current_lambda,current_sigma\n"
            )

        for gen in range(self.cfg.generations):
            lg(f"Starting Gen: {gen}", self.cfg.log_level)

            self._gen_idx = gen
            self._current_lambda = curr_lambda
            lg("Starting calculationg fitness...", self.cfg.log_level)
            fit = self.fitness(pop, pop_mask, "pop")
            lg("Fitness calculated...", self.cfg.log_level)
            raw_energy_pop = self._last_raw_energies
            sanitized_pop = self._last_sanitized_population
            sanitized_mask = self._last_sanitized_masks

            lg(
                f"=======================\nFitness\n=======================\n{fit}\n=======================\n",
                self.cfg.log_level,
            )
            with open(population_handle, "a") as file:
                writer = csv.writer(file)
                for genome, mask, score in zip(
                    sanitized_pop.cpu(), sanitized_mask.cpu(), fit.tolist()
                ):
                    # Keep both fitness columns for existing population CSV readers.
                    writer.writerow(
                        [torch.exp(genome.double()).tolist(), mask.tolist(), score, score]
                    )

            winner = update_best(
                archive,
                self._last_base_losses,
                raw_energy_pop,
                sanitized_pop,
                sanitized_mask,
                gen,
                curr_lambda,
                self.cfg.error_ground_truth,
            )
            if winner is None:
                raise RuntimeError("No valid population candidate for the current mask weight")
            best_fit, best = winner
            best_energy, best_genome = best.energy, best.genome
            best_mask, best_targ = best.mask, best.target

            next_base, next_base_mask = self._breed(pop, pop_mask, fit)

            lg("Sampling...", self.cfg.log_level)
            z, logp_z = self.policy.sample()
            z = z.to(self.device)
            logp_z = logp_z.to(self.device)

            lg(
                "Generating population using generation model...",
                self.cfg.log_level,
            )
            gen_part, logp_g, g_log_std, mask = self.generator.sample(z.detach())
            mask = (mask > 0.5).float()

            lg(f"Generated {len(gen_part)}", self.cfg.log_level)
            lg(f"Generated {len(mask)}", self.cfg.log_level)
            lg("Caltulationg loss for generated population...", self.cfg.log_level)
            self._current_lambda = curr_lambda
            if self.cfg.mask_flip_p <= 0:
                mask = torch.ones_like(mask)
            gen_energy = self.fitness(gen_part, mask, "gen")

            lg(
                f"=======================\nGen E\n=======================\n{gen_energy}\n=======================\n",
                self.cfg.log_level,
            )

            reward = -gen_energy

            r_mean = reward.mean()

            if self.baseline is None:
                self.baseline = r_mean
            else:
                self.baseline = (
                    self.baseline_beta * self.baseline + (1 - self.baseline_beta) * r_mean
                )

            adv = reward - self.baseline
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            logp_total = logp_z + logp_g
            loss = -(adv.detach() * logp_total).mean()
            entropy_g = (0.5 * (1.0 + math.log(2.0 * math.pi)) + g_log_std).sum(dim=1).mean()
            loss = loss - 1e-3 * entropy_g

            err = abs(best_energy - self.cfg.ground_truth)
            if self.err_ema is None:
                self.err_ema = err
            else:
                self.err_ema = self.err_ema_beta * self.err_ema + (1 - self.err_ema_beta) * err

            generator_rate = (gen_energy < (1e4 * 0.999)).float().mean().item()
            population_rate = (fit < (1e4 * 0.999)).float().mean().item()
            mean_length = pop_mask.sum(dim=1).mean().item()
            best_length = best_mask.sum().item()
            lg(
                f"gen {gen:04d} | "
                f"loss(gen) {float(loss.detach()):.6f} | "
                f"% of correct Generator Population {generator_rate:.3} | "
                f"% of correct in whole population {population_rate:.3} | "
                f"best(pop) fitness {best_fit:.6f} | "
                f"average num. of exp {mean_length:.3} | "
                f"num. of exp in best genome {best_length:.3} | "
                f"energy of best genome {best_energy} | "
                f"abs error of best genome {abs(err)} | "
                f"current lambda {curr_lambda:.2e}\n",
                self.cfg.log_level,
            )

            with open(handle, "a") as f:
                f.write(
                    f"{gen},{loss},{generator_rate:.3},{population_rate:.3},"
                    f"{best_fit},{fit.mean().item():.3},{mean_length:.3},{best_length:.3},"
                    f"{best_energy},{abs(err)},{curr_lambda:.2e}, {self.current_sigma}\n"
                )

            curr_lambda = self.lambda_from_error(self.err_ema)
            self.opt.zero_grad()
            self.opt_g.zero_grad()
            loss.backward()
            self.opt.step()
            self.opt_g.step()

            pop = torch.cat([next_base, gen_part], dim=0)
            pop_mask = torch.cat([next_base_mask, mask], dim=0)

            self._update_mutation_sigma(gen)
            if err < best_err_seen - 1e-8 or best_length < best_mask_len_seen:
                best_err_seen = err
                best_mask_len_seen = best_length
                patience_counter = 0
            else:
                patience_counter += 1

            lg(
                f"Patience: {patience_counter}/{self.cfg.early_stopping_patience}",
                self.cfg.log_level,
            )

            if patience_counter >= self.cfg.early_stopping_patience:
                lg(
                    f"Calculation stopped becouse patiente was hit: {self.cfg.early_stopping_patience}",
                    self.cfg.log_level,
                )
                break

            if (self.cfg.ground_truth is not None) and (
                abs(err) <= self.cfg.error_threshold_early_stopping
            ):
                lg(
                    f"Calculation stopped becouse error {abs(err)} < {self.cfg.error_threshold_early_stopping}",
                    self.cfg.log_level,
                )
                break

            _, _, free = shutil.disk_usage(self.cfg.work_root)

            clear_molcas_work(gen, self.cfg.work_root)
            if free <= self.cfg.min_free_gib * 1024**3:
                raise RuntimeError("Workspace free space below configured limit")

        torch.save(
            {
                "generator": self.generator.state_dict(),
                "opt_g": self.opt_g.state_dict(),
                "opt": self.opt.state_dict(),
                "policy": self.policy.state_dict(),
            },
            self.cfg.model_save_path,
        )

        out_path = Path(f"{self.cfg.work_root}/gen_{best_targ[0]:04d}/pop_case_{best_targ[1]:04d}")

        return best_genome, best_mask, best_fit, best_energy, out_path
