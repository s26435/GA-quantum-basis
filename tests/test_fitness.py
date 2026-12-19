import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from src.cache import CaseResult
from src.config import GA_cfg
from src.ga import GA, update_best


class FitnessTests(unittest.TestCase):
    def setUp(self):
        logger = patch("src.ga.lg")
        logger.start()
        self.addCleanup(logger.stop)

    def test_reweight_cached_result(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = GA_cfg(work_root=root, db_path=str(Path(root) / "cache.sqlite"),
                         cmocorr_reference_dir=root, cmocorr_enabled=False,
                         error_ground_truth=-100, cmocorr_lambda=0.25)
            ga = GA(cfg)
            ga._gen_idx = 0
            pop = torch.arange(cfg.genome_size).remainder(12).float()[None, :]
            mask = torch.ones_like(pop)
            future = Future()
            future.set_result(CaseResult(0, -50, 1, 2, 999, cfg.genome_size, None, "", None))
            with patch("src.ga.ProcessPoolExecutor") as pool:
                submit = pool.return_value.__enter__.return_value.submit
                submit.return_value = future
                first = ga.fitness(pop, mask, "pop").item()
                n = ga._last_sanitized_masks.sum().item()
                self.assertAlmostEqual(first, -50 + 0.5 + cfg.start_lambda * n, places=5)
                ga._current_lambda = 0.01
                cfg.cmocorr_lambda = 0.5
                second = ga.fitness(pop, mask, "pop").item()
                self.assertAlmostEqual(second, -50 + 1 + 0.01 * n, places=5)
                submit.assert_called_once()

    def test_previous_runner_up_wins_after_weight_change(self):
        archive = {}
        masks = torch.tensor([[1, 0], [1, 1]])
        energies = [-10, -10.25]
        score, best = update_best(archive, energies, energies, masks, masks, 0, 0.5, -20)
        self.assertEqual((score, best.target), (-9.5, (0, 0)))
        score, best = update_best(archive, [-9], [-9], masks, masks, 1, 0.1, -20)
        self.assertEqual((score, best.target), (-10.05, (0, 1)))
        self.assertEqual(best.energy, -10.25)

    def test_weight_change_disqualifies_leader_at_floor(self):
        archive = {}
        masks = torch.ones(2, 1)
        energies = [-10.25, -9.9]
        _, best = update_best(archive, energies, energies, masks, masks, 0, 0.5, -10)
        self.assertEqual(best.target, (0, 0))
        _, best = update_best(archive, [], [], masks, masks, 1, 0.1, -10)
        self.assertEqual(best.target, (0, 1))

    def test_external_pool_preserves_order_and_stays_open(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = GA_cfg(work_root=root, db_path=str(Path(root) / "cache.sqlite"),
                         cmocorr_enabled=False, error_ground_truth=-100)
            pool = Mock()
            ga = GA(cfg, executor=pool)
            ga._gen_idx = 0
            pop = torch.arange(cfg.genome_size).remainder(12).float().repeat(2, 1)
            pop[1] += 0.25
            tasks = [Future(), Future()]
            for i, task in enumerate(tasks):
                task.set_result(CaseResult(i, -50 - i, 1, 0, 0, cfg.genome_size,
                                           None, "", None))
            pool.submit.side_effect = tasks
            with patch("src.ga.as_completed", return_value=reversed(tasks)), \
                    patch("src.ga.ProcessPoolExecutor") as local:
                ga.fitness(pop, torch.ones_like(pop), "pop")
            self.assertEqual(ga._last_raw_energies.tolist(), [-50, -51])
            self.assertEqual(pool.submit.call_count, 2)
            pool.shutdown.assert_not_called()
            local.assert_not_called()
