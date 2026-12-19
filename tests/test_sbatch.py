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
        for directory in ("src", "templates", "seeds", "scratch", "bin", "Tools/pymolcas"):
            (self.root / directory).mkdir(parents=True)
        for file in ("INPUT", "requirements.txt", "bin/cmocorr.exe", "Tools/pymolcas/pymolcas.py"):
            (self.root / file).touch()
        (self.root / "metrics.csv").write_text("previous")
        (self.root / "main.py").write_text("""
import os
from pathlib import Path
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
                        SLURM_JOB_ID="42", SLURM_CPUS_PER_TASK="2", SLURM_NNODES="1",
                        SLURM_NTASKS="1", GA_RESULT_ROOT=str(self.results),
                        GA_MOLCAS_ROOT=str(self.root), GA_PYTHON=sys.executable)

    def launch(self, token, **extra):
        return subprocess.Popen(
            ["bash", "-c", 'module() { :; }; source "$0"', str(SCRIPT)],
            env={**self.env, "TOKEN": token, **extra}, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        )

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
