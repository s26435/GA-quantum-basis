import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "run.slurm"


@unittest.skipUnless(shutil.which("rsync") and shutil.which("bash"), "Requires rsync and bash")
class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scratch = self.root / "scratch"
        self.results = self.root / "results"
        for directory in ("src", "templates", "seeds", "scratch", "bin"):
            (self.root / directory).mkdir(parents=True)
        for file in ("INPUT", "requirements.txt", "bin/cmocorr.exe"):
            (self.root / file).touch()
        driver = self.root / "bin/molcas"
        driver.write_text("#!/bin/sh\necho driver:$1\n")
        driver.chmod(0o700)
        (self.root / "metrics.csv").write_text("previous")
        (self.root / "main.py").write_text("""
import os
import subprocess
from pathlib import Path
for name in ("INPUT", "cmocorr.input"):
    output = subprocess.check_output([os.environ["GA_MOLCAS_CMD"], name], text=True)
    assert output.strip() == os.environ.get("EXPECTED_DRIVER", "driver") + ":" + name
assert os.environ["GA_LOCAL_WORKERS"] == "2"
assert Path(os.environ["GA_WORK_ROOT"]) == Path.cwd() / "workspace"
assert not Path("metrics.csv").exists()
Path("metrics.csv").write_text(os.environ["TOKEN"])
Path("model.ckpt").write_bytes(b"weights")
Path("workspace").mkdir()
Path("workspace/energy.txt").write_text("-50")
raise SystemExit(int(os.getenv("PROGRAM_RC", 0)))
""")
        self.env = dict(os.environ, SLURM_SUBMIT_DIR=str(self.root), SNIC_TMP=str(self.scratch),
                        SLURM_JOB_ID="42", SLURM_CPUS_PER_TASK="2", SLURM_NNODES="1", SLURM_JOB_NUM_NODES="1",
                        SLURM_NTASKS="1", GA_RESULT_ROOT=str(self.results),
                        GA_MOLCAS_ROOT=str(self.root), GA_MOLCAS_CMD="", GA_PYTHON=sys.executable)

    def launch(self, token, **extra):
        return subprocess.Popen(
            ["bash", "-c", 'module() { echo "module $*"; }; source "$0"', str(SCRIPT)],
            env={**self.env, "TOKEN": token, **extra}, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        )

    def test_sbin_molcas_driver(self):
        driver = self.root / "sbin/molcas.driver"
        driver.parent.mkdir()
        (self.root / "bin/molcas").rename(driver)
        job = self.launch("sbin")
        output, _ = job.communicate(timeout=10)
        self.assertEqual(job.returncode, 0, output)
        self.assertIn(f"MOLCAS driver: {driver}", output)

    def test_explicit_molcas_driver(self):
        driver = self.root / "custom molcas"
        driver.write_text("#!/bin/sh\necho custom:$1\n")
        driver.chmod(0o700)
        job = self.launch("test", GA_MOLCAS_CMD=str(driver), EXPECTED_DRIVER="custom")
        output, _ = job.communicate(timeout=10)
        self.assertEqual(job.returncode, 0, output)
        self.assertIn(f"MOLCAS driver: {driver}", output)

    def test_missing_explicit_driver_stops_before_calculations(self):
        job = self.launch("test", GA_MOLCAS_CMD=str(self.root / "missing"))
        output, _ = job.communicate(timeout=10)
        self.assertEqual(job.returncode, 23, output)
        self.assertFalse(self.results.exists())

    def test_cosmos_module_order(self):
        job = self.launch("modules", GA_GCC_MODULE="", GA_MPI_MODULE="", GA_HDF5_MODULE="")
        output, _ = job.communicate(timeout=10)
        self.assertEqual(job.returncode, 0, output)
        loads = [line for line in output.splitlines() if line.startswith("module load ")]
        self.assertEqual(loads, ["module load GCC/12.2.0 OpenMPI/4.1.4 HDF5"])

    def test_unsupported_allocation_reports_counts(self):
        for nodes, tasks in (("2", "1"), ("3", "2")):
            with self.subTest(nodes=nodes, tasks=tasks):
                job = self.launch("unused", SLURM_JOB_NUM_NODES=nodes, SLURM_NTASKS=tasks)
                output, _ = job.communicate(timeout=10)
                self.assertEqual(job.returncode, 2, output)
                self.assertIn(f"nodes={nodes} tasks={tasks}", output)
                self.assertFalse(self.results.exists())

    def test_mpi_uses_shared_workspace_and_local_cache(self):
        launcher = self.root / "bin/mpirun"
        launcher.write_text("""#!/bin/bash
set -eu
[[ $1 == -np && $2 == 32 && $7 == main.py && $8 == --mpi ]]
[[ $PWD == "$GA_RESULT_ROOT"/*/.partial && $GA_DB_PATH == "$SNIC_TMP"/* ]]
echo energy > "$GA_DB_PATH"
echo scores > metrics.csv
""")
        launcher.chmod(0o700)
        job = self.launch("mpi", PATH=f"{self.root}/bin:{os.environ['PATH']}",
                          SLURM_JOB_NUM_NODES="2", SLURM_NTASKS="32", SLURM_CPUS_PER_TASK="1")
        output, _ = job.communicate(timeout=10)
        self.assertEqual(job.returncode, 0, output)
        run = next(self.results.glob("*/results"))
        self.assertEqual((run / "cache/energy.sqlite").read_text().strip(), "energy")
        self.assertEqual((run / "metrics.csv").read_text().strip(), "scores")
        self.assertFalse(list(self.scratch.glob("ga_*")))

    def test_concurrent_jobs_and_cleanup(self):
        jobs = [self.launch(token) for token in ("one", "two")]
        for job in jobs:
            output, _ = job.communicate(timeout=30)
            self.assertEqual(job.returncode, 0, output)
        runs = list(self.results.glob("*/results"))
        self.assertEqual(len(runs), 2)
        self.assertEqual({(run / "metrics.csv").read_text() for run in runs}, {"one", "two"})
        for run in runs:
            self.assertEqual((run / "model.ckpt").read_bytes(), b"weights")
            self.assertEqual((run / "workspace/energy.txt").read_text(), "-50")
        self.assertFalse(list(self.scratch.glob("ga_*")))
        self.assertEqual((self.root / "metrics.csv").read_text(), "previous")

    def test_corrupt_copy_retains_scratch(self):
        wrapper = self.root / "bin/rsync"
        wrapper.write_text(f"""#!/bin/bash
set -e
{shutil.which("rsync")} "$@"
if [[ $1 == -a ]]; then printf bad > "${{!#}}metrics.csv"; fi
""")
        wrapper.chmod(0o700)
        job = self.launch("abc", PATH=f"{self.root}/bin:{os.environ['PATH']}")
        output, _ = job.communicate(timeout=30)
        self.assertEqual(job.returncode, 74, output)
        self.assertFalse(list(self.results.glob("*/results")))
        self.assertEqual(next(self.scratch.glob("ga_*/metrics.csv")).read_text(), "abc")

    def test_program_failure_preserves_exit_code_and_data(self):
        job = self.launch("failed", PROGRAM_RC="17")
        output, _ = job.communicate(timeout=30)
        self.assertEqual(job.returncode, 17, output)
        self.assertTrue(list(self.scratch.glob("ga_*/metrics.csv")))
        self.assertIn("exit_code=17", next(self.results.glob("*/results/job_info.txt")).read_text())
