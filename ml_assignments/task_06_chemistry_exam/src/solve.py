"""Generate answers without reading the answer keys."""

import argparse
import hashlib
import json
from pathlib import Path

from extract import identify, parse
from language import Chemistry
from resources import OUT, ROOT


def generate(engine, items, base=False):
    selected = json.loads((OUT / "selection.json").read_text())
    adapter = None if base else engine.adapter(OUT / "adapter.safetensors")
    for code, q in items.items():
        raw, n = engine.generate(q, selected["version"], adapter)
        yield dict(
            code=code,
            model="base" if base else "adapted",
            raw=raw,
            tokens=n,
            question_hash=hashlib.sha256(q.encode()).hexdigest(),
        )


def new_questions():
    return {
        str(k): x["question"]
        for k, x in enumerate(json.loads((ROOT / "data/examples.json").read_text()))
        if x["split"] == "new"
    }


def main():
    arg = argparse.ArgumentParser()
    group = arg.add_mutually_exclusive_group(required=True)
    group.add_argument("--pdf", type=Path)
    group.add_argument("--new", action="store_true")
    arg.add_argument("--base", action="store_true")
    method = arg.add_mutually_exclusive_group()
    method.add_argument(
        "--original", action="store_true", help="Run the original 16-token experiment"
    )
    method.add_argument(
        "--previous", action="store_true", help="Run the second, answer-only adaptation"
    )
    opts = arg.parse_args()
    items = new_questions() if opts.new else parse(opts.pdf)
    if opts.pdf and identify(opts.pdf) in (2025, 2026):
        items.pop("16", None)
    if not items:
        raise ValueError("No questions identified in PDF text layer")
    if opts.original:
        stream = generate(Chemistry(), items, opts.base)
    elif opts.previous:
        from decoder import Solver, load_delta
        from decoder import generate as paired

        cfg = json.loads((OUT / "chemistry_selection.json").read_text())
        model = {"base": None} if opts.base else {"adapted": load_delta()}
        stream = paired(Solver(Chemistry()), items, cfg["mode"], model, cfg["by_row"])
    else:
        from worked import saved

        stream = saved(items, opts.base)
    for row in stream:
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
