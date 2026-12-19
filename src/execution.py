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
    with MPICommExecutor(MPI.COMM_WORLD, root=0) as executor:
        yield executor
