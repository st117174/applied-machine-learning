"""Compare fresh command-line predictions with the archived answer sheets."""

import csv
import json
import subprocess
import sys

from resources import OUT, ROOT, practice_pdf


def replay(sheet, model="adapted", method=None, paper=None):
    command = [sys.executable, str(ROOT / "src/solve.py")]
    if paper:
        command.extend(["--pdf", str(practice_pdf(paper))])
    else:
        command.append("--new")
    if method:
        command.append(method)
    if model == "base":
        command.append("--base")
    output = subprocess.check_output(command, text=True)
    records = [json.loads(line) for line in output.splitlines()]
    with (OUT / sheet).open(encoding="utf-8", newline="") as stream:
        expected = {
            r["code"]: r
            for r in csv.DictReader(stream)
            if r["model"] == model and r.get("year") == paper
        }
    assert len(records) == len(expected) == (28 if paper else 3)
    assert set(expected) == {row["code"] for row in records}
    for actual in records:
        saved = expected[actual["code"]]
        for field in ("raw", "question_hash", "prompt_hash", "solution_hash", "context_hash"):
            if field in saved:
                if actual[field] != saved[field]:
                    raise ValueError(f"{sheet}, {model}, {actual['code']}: {field} differs")
    print(sheet, paper or "examples", model, len(records), "verified", flush=True)


if __name__ == "__main__":
    replay("new.csv", method="--original")
    for version in ("base", "adapted"):
        replay("chemistry_new.csv", version, "--previous")
        replay("block_new.csv", version)
        replay("block_outputs.csv", version, paper="K1")
