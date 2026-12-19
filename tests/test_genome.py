import unittest
from unittest.mock import patch

import torch

from src.config import GA_cfg
from src.ga import GA
from src.util import sanitize_block_with_mask


class GenomeTests(unittest.TestCase):
    def setUp(self):
        self.ga = GA.__new__(GA)
        self.ga.cfg = GA_cfg()

    def test_active_values_sorted_packed_and_spaced(self):
        values, mask = sanitize_block_with_mask(
            torch.tensor([7., 90., 8., 1.]), torch.tensor([1, 0, 1, 1]), 0.1, 100, 2
        )
        self.assertEqual(values.tolist(), [8, 4, 1, 0])
        self.assertEqual(mask.tolist(), [1, 1, 1, 0])

    def test_empty_block_retains_largest_exponent(self):
        values, mask = sanitize_block_with_mask(
            torch.tensor([2., 9., 4.]), torch.zeros(3), 0.1, 100, 2
        )
        self.assertEqual(values.tolist(), [9, 0, 0])
        self.assertEqual(mask.tolist(), [1, 0, 0])

    @patch("src.ga.BLOCKS", [2, 3])
    def test_mutation_repairs_each_empty_block(self):
        self.ga.cfg.mutation_p = 0
        self.ga.cfg.mask_flip_p = 1
        x = torch.tensor([[2., 1., 3., 5., 4.]])
        child, mask = self.ga._mutate(x, torch.ones_like(x))
        torch.testing.assert_close(child, x)
        self.assertEqual(mask.tolist(), [[1, 0, 0, 1, 0]])

    def test_crossover_keeps_mask_and_exponent_together(self):
        self.ga.cfg.crossover_p = 1
        with patch("src.ga.torch.rand_like", return_value=torch.tensor([0.1, 0.9])):
            child, mask = self.ga._uniform_crossover(
                torch.tensor([2., 4.]), torch.ones(2),
                torch.tensor([3., 5.]), torch.zeros(2),
            )
        self.assertEqual(child.tolist(), [2, 5])
        self.assertEqual(mask.tolist(), [1, 0])

    def test_tournament_minimizes_loss(self):
        self.ga.cfg.tournament_k = 2
        with patch("src.ga.torch.randint", return_value=torch.tensor([[2, 0], [1, 2]])):
            winners = self.ga._tournament_select(torch.tensor([-2., -9., -5.]), 2)
        self.assertEqual(winners.tolist(), [2, 1])

    def test_lambda_clamps_and_interpolates(self):
        cfg = self.ga.cfg
        self.assertAlmostEqual(self.ga.lambda_from_error(0), cfg.end_lambda)
        self.assertAlmostEqual(self.ga.lambda_from_error(2), cfg.start_lambda)
        midpoint = (cfg.error_start + cfg.error_end) / 2
        self.assertAlmostEqual(self.ga.lambda_from_error(midpoint),
                               (cfg.start_lambda + cfg.end_lambda) / 2)
