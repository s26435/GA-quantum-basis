import json
import os
import shutil
import subprocess
from pathlib import Path

from src.util import lg


def _molcas_env(workdir: Path, molcas_root: str) -> dict[str, str]:
    env = os.environ.copy()
    if molcas_root:
        env["MOLCAS"] = str(Path(molcas_root).resolve())
    else:
        env.pop("MOLCAS", None)
    # Parallelism is across cases. Each case owns a single MOLCAS work directory.
    env.update(
        WorkDir=str(workdir),
        MOLCAS_WORKDIR=str(workdir),
        MOLCAS_NEW_WORKDIR="YES",
        MOLCAS_OUTPUT="WORKDIR",
        MOLCAS_PROJECT="NAME",
        MOLCAS_NPROCS="1",
    )
    return env


def run_cmocorr(
    wd: Path,
    molcas_cmd: str,
    molcas_root: str,
    python_bin: str,
    ref_orb: str | Path,
    chk_orb: str | Path,
    t1: float,
    t2: float,
    fail_penalty: float,
) -> tuple[float, Path | None, str | None]:

    wd = Path(wd).resolve()
    cmowd = (wd / "molcas_work").resolve()
    cmowd.mkdir(parents=True, exist_ok=True)

    ref_orb = Path(ref_orb).resolve()
    chk_orb = Path(chk_orb).resolve()

    if not ref_orb.exists():
        return fail_penalty, None, f"CMOCORR ref orbital file not found: {ref_orb}"
    if not chk_orb.exists():
        return fail_penalty, None, f"CMOCORR chk orbital file not found: {chk_orb}"

    cmoref = cmowd / "CMOREF"
    cmochk = cmowd / "CMOCHK"
    inp = cmowd / "cmocorr.input"
    log = cmowd / "cmocorr.log"

    for p in (cmoref, cmochk, inp, log):
        try:
            if p.exists() or p.is_symlink():
                p.unlink()
        except IsADirectoryError:
            shutil.rmtree(p)

    shutil.copy2(ref_orb, cmoref)
    shutil.copy2(chk_orb, cmochk)

    inp.write_text(
        f"&CMOCORR\nDoOrbitals\nThresholds\n {t1} {t2}\n",
        encoding="utf-8",
    )

    env = _molcas_env(cmowd, molcas_root)

    assert (cmowd / "CMOREF").exists(), f"Missing {cmowd / 'CMOREF'}"
    assert (cmowd / "CMOCHK").exists(), f"Missing {cmowd / 'CMOCHK'}"

    with log.open("w", encoding="utf-8") as f:
        f.write(f"[DEBUG] cwd={cmowd}\n")
        f.write(f"[DEBUG] CMOREF exists={(cmowd / 'CMOREF').exists()}\n")
        f.write(f"[DEBUG] CMOCHK exists={(cmowd / 'CMOCHK').exists()}\n")
        f.write(f"[DEBUG] files={sorted(p.name for p in cmowd.iterdir())}\n\n")
        proc = subprocess.run(
            [molcas_cmd, "cmocorr.input"],
            cwd=str(cmowd),
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )

    if proc.returncode != 0:
        debug = sorted([p.name for p in cmowd.iterdir()])
        return (
            fail_penalty,
            log,
            f"CMOCORR failed, rc={proc.returncode}, files_in_cmowd={debug}",
        )

    parse_cmd = [
        python_bin,
        str(wd.parent / "parse_cmocorr.py"),
        str(log),
        "--t1",
        str(t1),
    ]
    p = subprocess.run(parse_cmd, capture_output=True, text=True)

    if p.returncode != 0:
        return (
            fail_penalty,
            log,
            f"parse_cmocorr failed, rc={p.returncode}, stderr={p.stderr}",
        )

    try:
        data = json.loads(p.stdout)
        penalty = float(data.get("penalty", fail_penalty))
        lg(f"Cmocor penalty for {wd}: {penalty}", 1)
        return penalty, log, None
    except Exception as e:
        return fail_penalty, log, f"parse_cmocorr json decode failed: {e!r}"


def copy_runfile_as_cmocorr(cmowd: str | Path) -> Path:
    cmowd = Path(cmowd).resolve()
    cmowd.mkdir(parents=True, exist_ok=True)

    dst = cmowd / "cmocorr.RunFile"
    target = Path("../molcas_work/INPUT.RunFile")

    shutil.copy2(target, dst)
    return dst
