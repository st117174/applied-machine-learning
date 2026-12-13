"""Recalculate the study, verify saved evidence, or regenerate both reports."""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True
for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[k] = "1"
os.environ.update(
    PYTHONDONTWRITEBYTECODE="1", SOURCE_DATE_EPOCH="1797033600", MPLBACKEND="Agg"
)


def run(*args, cwd=ROOT):
    subprocess.run(args, cwd=cwd, check=True)


def train():
    start = time.perf_counter()
    import assess
    import core
    import develop
    import diagnose
    import ensemble
    import freeze
    import refine
    import search

    assert core.digest("PROTOCOL.md") == Path("PROTOCOL.sha256").read_text().split()[0]
    develop.start()
    develop.screen()
    search.compare()
    refine.extend()
    refine.choose()
    freeze.prepare()
    ensemble.train()
    assess.assess()
    ensemble.assess()
    diagnose.diagnose()
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    core.save(
        "runtime.json",
        dict(
            cpu=cpu,
            architecture=platform.machine(),
            platform=platform.system(),
            threads=1,
            python=platform.python_version(),
            seconds=time.perf_counter() - start,
        ),
    )


def reports():
    run(sys.executable, "src/figures.py")
    run(sys.executable, "src/tables.py")
    run(sys.executable, "src/training_panels.py")
    for lang in ["ru", "en"]:
        run("tectonic", "-o", "..", f"report_{lang}.tex", cwd=ROOT / "report")
    shutil.copyfile("report_ru.pdf", "report.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=["all", "train", "evaluate", "check", "report", "temporal"],
        nargs="?",
        default="all",
    )
    step = parser.parse_args().step
    if step in ["all", "train"]:
        train()
    if step in ["all", "train", "temporal"]:
        run(sys.executable, "src/temporal.py", "train")
    if step == "evaluate":
        import ensemble

        ensemble.assess()
    if step in ["all", "evaluate", "check"]:
        run(sys.executable, "src/check.py")
        run(sys.executable, "src/verify_ensemble.py")
    if step == "evaluate":
        run(sys.executable, "src/temporal.py", "evaluate")
    if step in ["all", "evaluate", "check", "temporal"]:
        run(sys.executable, "src/temporal.py", "check")
    if step in ["all", "evaluate", "report"]:
        reports()


if __name__ == "__main__":
    main()
