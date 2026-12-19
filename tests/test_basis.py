from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from main import configure
from src.build_input import inject, load_params, parse_basis, resolve_seed
from src.globals import BASE_DIR

BASIS = """&GATEWAY
Basis set
Be..... / inline
4.0 1
* s
3 2
8.0D+00
4 2
1D0 0
0.25 0.75
0 1
* p
1 1
0.5
1
Be 0 0 0
End of basis
&RASSCF
Inactive
3 3
"""


class BasisTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "INPUT"
        self.path.write_text(BASIS)
        self.seed = self.path.with_name("seed.json")

    def test_auto_seed_and_dimensions(self):
        cfg, seed = configure(self.path)
        self.assertEqual(cfg.blocks, (3, 1))
        self.assertEqual(cfg.genome_size, 4)
        self.assertEqual(seed, [8, 4, 2, 0.5])

    def test_override_and_reference_isolation(self):
        auto, _ = configure(self.path)
        self.seed.write_text("10 5 2 1")
        cfg, seed = configure(self.path, self.seed)
        self.assertEqual(seed, [10, 5, 2, 1])
        self.assertNotEqual(auto.cmocorr_reference_dir, cfg.cmocorr_reference_dir)

    def test_mask_preserves_contractions_and_tail(self):
        out = inject(BASIS.splitlines(True), [10, 5, 2, 1], [1, 1, 0, 1], True, 1e-12)
        blocks = parse_basis(out)
        self.assertEqual(blocks[0].matrix, [[1, 0], [0.25, 0.75]])
        self.assertEqual(resolve_seed(blocks), [10, 5, 1])
        self.assertTrue("".join(out).endswith("Be 0 0 0\nEnd of basis\n&RASSCF\nInactive\n3 3\n"))

    def test_same_total_different_blocks(self):
        with self.assertRaises(ValueError):
            inject(BASIS.splitlines(True), [1]*4, None, False, 1e-12, [2, 2])

    def test_corrupt_inputs(self):
        for text in ("2 2\nNEW1\n1 0\nEnd of basis\n",
                     "1 1\nNEW1\n1\n1 1\nNEW1\n1\n",
                     "1 1\nNEW2\n1\n", "1 1\nNEW1\nBAD\n",
                     BASIS.replace("0.5\n", "NEW2\n"),
                     BASIS.replace("0.5\n", "-1\n"),
                     BASIS.replace("0.5\n", "NaN\n")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_basis(text.splitlines(True))

    def test_unknown_template_needs_seed(self):
        self.path.write_text("2 1\nNEW1\n0.5 0.4\nEnd of basis\n")
        with self.assertRaisesRegex(ValueError, "seed"):
            configure(self.path)
        self.seed.write_text("[4, 2]")
        self.assertEqual(configure(self.path, self.seed)[1], [4, 2])

    def test_invalid_mask_values(self):
        for mask in ('"0"', '"false"', '-1', '2'):
            self.seed.write_text('{"alphas":[1],"mask":[' + mask + ']}')
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                load_params(self.seed)

    def test_bundled_templates_round_trip(self):
        for path in (BASE_DIR / "templates").glob("INPUT_*"):
            with self.subTest(path=path):
                cfg, seed = configure(path)
                lines = path.read_text().splitlines(True)
                out = inject(lines, seed, None, False, 1e-12)
                self.path.write_text("".join(out))
                parsed, actual = configure(self.path)
                self.assertEqual(parsed.blocks, cfg.blocks)
                self.assertEqual(actual, seed)
