import os
import socket
from collections import Counter
from contextlib import contextmanager


@contextmanager
def execution_pool(use_mpi):
    """Use the existing MPI ranks. Only rank zero receives an executor."""
    if not use_mpi:
        yield None
        return

    from mpi4py import MPI
    from mpi4py.futures import MPICommExecutor

    if MPI.COMM_WORLD.Get_size() < 2:
        raise RuntimeError("--mpi requires at least two MPI ranks (mpiexec -n 2)")
    if "GA_MPI_TASKS" in os.environ:
        hosts = MPI.COMM_WORLD.allgather(socket.gethostname())
        counts = Counter(hosts)
        if MPI.COMM_WORLD.Get_rank() == 0:
            print(f"MPI ranks per node: {dict(counts)}", flush=True)
        if len(hosts) != int(os.environ["GA_MPI_TASKS"]) or len(counts) != int(os.environ["GA_MPI_NODES"]):
            raise RuntimeError(f"MPI placement differs from the SLURM allocation: {dict(counts)}")
        if hosts[0] != os.environ["GA_BATCH_HOST"]:
            raise RuntimeError("Rank zero must run on the batch host for local cache transfer")

    with MPICommExecutor(MPI.COMM_WORLD, root=0) as executor:
        yield executor
