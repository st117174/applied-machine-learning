"""Generate answers without reading the answer keys."""

import argparse, hashlib, json
from pathlib import Path
from extract import parse, identify
from language import Chemistry
from resources import ROOT, OUT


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
    opts = arg.parse_args()
    items = new_questions() if opts.new else parse(opts.pdf)
    if opts.pdf and identify(opts.pdf) == 2026:
        items.pop("16", None)
    if not items:
        raise ValueError("No questions identified in PDF text layer")
    for row in generate(Chemistry(), items, opts.base):
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
