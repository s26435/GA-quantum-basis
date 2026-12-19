import tempfile
import unittest
from pathlib import Path

import torch

from src.cache import CacheDatabase, CaseResult, hash_case_context


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.template = self.root / "INPUT"
        self.template.write_text("Si")
        self.ref = self.root / "ref"
        self.ref.write_text("orbital")

    def key(self, mask=(1, 1)):
        return hash_case_context(torch.tensor([2., 1.]), torch.tensor(mask),
                                 self.template, self.ref, 0.9, 0.95, True)

    def test_mask_affects_key(self):
        self.assertNotEqual(self.key(), self.key((1, 0)))

    def test_changed_files_invalidate_key(self):
        for path in (self.template, self.ref):
            with self.subTest(path=path):
                before = self.key()
                path.write_text("changed")
                self.assertNotEqual(before, self.key())

    def test_sqlite_persists_raw_values(self):
        path = self.root / "cache.sqlite"
        cache = CacheDatabase(path)
        key = self.key()
        self.assertIsNone(cache.check(key))
        cache.load(key, CaseResult(0, -12.5, 1, 0.25, -12, 2, None, "", None))
        hit = CacheDatabase(path).check(key)
        self.assertEqual(hit["energy"], -12.5)
        self.assertEqual(hit["orbital_penalty"], 0.25)
        self.assertEqual(hit["valid"], 1)
