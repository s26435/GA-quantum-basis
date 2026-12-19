import sys
import unittest
from unittest.mock import MagicMock, patch

from src.execution import execution_pool


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.mpi = MagicMock()
        self.futures = MagicMock()
        modules = patch.dict(sys.modules, {
            "mpi4py": self.mpi,
            "mpi4py.futures": self.futures,
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.world = self.mpi.MPI.COMM_WORLD
        self.world.Get_size.return_value = 3

    def test_local_without_mpi_installed(self):
        with patch.dict(sys.modules, {"mpi4py": None}):
            with execution_pool(False) as pool:
                self.assertIsNone(pool)

    def test_single_rank_rejected(self):
        self.world.Get_size.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "at least two"):
            with execution_pool(True):
                self.fail("Single rank accepted")
        self.futures.MPICommExecutor.assert_not_called()

    def test_coordinator_releases_pool_on_error(self):
        context = self.futures.MPICommExecutor.return_value
        with self.assertRaisesRegex(ValueError, "failed"):
            with execution_pool(True) as pool:
                self.assertIs(pool, context.__enter__.return_value)
                raise ValueError("failed")
        self.futures.MPICommExecutor.assert_called_once_with(self.world, root=0)
        context.__exit__.assert_called_once()

    def test_worker_does_not_receive_executor(self):
        self.futures.MPICommExecutor.return_value.__enter__.return_value = None
        with execution_pool(True) as pool:
            self.assertIsNone(pool)
