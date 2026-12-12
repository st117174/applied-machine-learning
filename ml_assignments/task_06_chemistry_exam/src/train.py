"""Select prompt and adapter using validation examples only."""

import json, time
import pandas as pd
from language import Chemistry, tune, MAX, PROMPTS, mx
from resources import ROOT, OUT, REVISION
from grade import grade, valid


def main():
    start = time.perf_counter()
    data = json.loads((ROOT / "data/examples.json").read_text())
    e = Chemistry()
    rows = []

    def evaluate(version, epoch, net=None):
        batch = []
        for i, r in enumerate(data):
            if r["split"] != "valid":
                continue
            raw, count = e.generate(r["question"], version, net)
            batch.append(
                dict(
                    index=i,
                    kind=r["kind"],
                    version=version,
                    epoch=epoch,
                    raw=raw,
                    tokens=count,
                    key=r["key"],
                    score=grade(raw, r["key"]),
                    valid=valid(raw),
                )
            )
        rows.extend(batch)
        pd.DataFrame(rows).to_csv(OUT / "validation.csv", index=False)
        score = (sum(x["score"] for x in batch), sum(x["valid"] for x in batch))
        print("validation", version, epoch, score, flush=True)
        return score

    version = max((evaluate(v, 0), v) for v in range(len(PROMPTS)))[1]
    best = None
    for epoch, net, history in tune(e, [x for x in data if x["split"] == "train"], version):
        pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)
        score = evaluate(version, epoch, net)
        if best is None or score > best:
            best = score
            chosen = epoch
            net.save_weights(str(OUT / "adapter.safetensors"))
    d = dict(
        version=version,
        epoch=chosen,
        validation=list(best),
        revision=REVISION,
        max_tokens=MAX,
        seconds=time.perf_counter() - start,
        peak_mib=mx.get_peak_memory() / 2**20,
        device=str(mx.default_device()),
    )
    (OUT / "selection.json").write_text(json.dumps(d, indent=2) + "\n")
    print(d)


if __name__ == "__main__":
    main()
