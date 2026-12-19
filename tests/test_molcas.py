import tempfile
import unittest
from pathlib import Path

from src.build_input import load_params, submatrix_or_identity
from src.parse_cmocorr import parse_cmocorr_text
from src.parse_energy import main_with_return


class MolcasTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "case"

    def test_masked_parameters(self):
        self.path.write_text('{"alphas":[2,0.5],"mask":[1,0]}')
        self.assertEqual(load_params(self.path), ([2., 0.5], [True, False]))

    def test_missing_exponents_rejected(self):
        self.path.write_text('{"mask":[1]}')
        with self.assertRaises(ValueError):
            load_params(self.path)

    def test_selected_matrix_rows_and_columns(self):
        matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        self.assertEqual(submatrix_or_identity(matrix, [0, 2]), [[1, 3], [7, 9]])

    def test_missing_matrix_uses_identity(self):
        self.assertEqual(submatrix_or_identity(None, [1, 3]), [[1, 0], [0, 1]])

    def test_caspt2_preferred_and_roots_averaged(self):
        self.path.write_text(":: RASSCF Root 1 Total energy: -9\n"
                             ":: CASPT2 Root 1 Total energy: -1.2D+01\n"
                             ":: CASPT2 Root 2 Total energy: -10\n")
        self.assertEqual(main_with_return(self.path), -11)

    def test_rasscf_fallback(self):
        self.path.write_text(":: RASSCF Root number 1 Total energy: -8.75")
        self.assertEqual(main_with_return(self.path), -8.75)

    def test_unreliable_output_rejected(self):
        for error in ("Program aborted", "Reference weight: 0.59", "_INTERNAL_ERROR_"):
            with self.subTest(error=error):
                self.path.write_text(":: CASPT2 Root 1 Total energy: -12\n" + error)
                self.assertIsNone(main_with_return(self.path))

    def test_cmocorr_uses_minimum_overlap_and_warnings(self):
        result = parse_cmocorr_text("Overlap: 0.95\nSmall overlap: 0.85", 0.9)
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["penalty"], 5.25)

    def test_missing_overlap_penalized(self):
        result = parse_cmocorr_text("No data", 0.9)
        self.assertFalse(result["ok"])
        self.assertEqual(result["penalty"], 1e4)
