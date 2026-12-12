"""Validation curves and paired scores from the recorded language-model runs."""

import json

import pandas as pd

from reporting import OUT, ROOT, build, panels, read
from study_report import supplement


def render(e):
    supplement(e)
    f, t = e.fmt, e.tr
    refinement = read("chemistry_history")
    whole = read("sequence_history")
    fig, ax = panels(2, height=2.48)
    for axis, history, title in zip(
        ax,
        [whole, refinement],
        [t("Целая последовательность", "Whole sequence"), t("По одной букве", "Row by row")],
    ):
        axis.plot(history.epoch, history.train, "k-o", ms=3, label=t("Обучение", "Training"))
        axis.plot(history.epoch, history.valid, "k--s", ms=3, label=t("Проверка", "Validation"))
        axis.set(xlabel=t("Эпоха", "Epoch"), title=title, xticks=history.epoch, ylim=(0.25, 2.1))
        axis.legend(loc="lower left", ncol=2, fontsize=7)
    ax[0].set_ylabel(t("Потери на токен", "Loss per token"))
    e.save(fig, "adaptation")
    cfg = json.loads((OUT / "selection.json").read_text())
    val = read("validation")
    scores = read("scores")
    h = read("history")
    raw = pd.read_csv(OUT / "answers.csv", dtype=str, keep_default_na=False)
    examples = json.loads((ROOT / "data/examples.json").read_text())
    new = pd.read_csv(OUT / "new.csv", dtype=str, keep_default_na=False)
    e.values.update(
        Encode=f(h.encoding_seconds.iloc[-1], 2),
        Tune=f(h.training_seconds.iloc[-1], 3),
        Total=f(cfg["seconds"], 1),
        Peak=f(cfg["peak_mib"], 1),
        Size=(OUT / "adapter.safetensors").stat().st_size,
        Distinct=raw.question_hash.nunique(),
        Common=sum((raw.model == "adapted") & (raw.raw == "25")),
    )
    names = dict(base=t("Исходная", "Base"), adapted=t("С адаптером", "Adapted"))
    opts = ["A", "B", "C"]
    rows = []
    for (v, k), d in val.groupby(["version", "epoch"], sort=False):
        rows.append(
            [opts[v], k, d.score.sum(), d.valid.sum()]
            + [d[d.kind == key].score.sum() for key in ["number", "choice", "match"]]
        )
    e.rows("validation", rows)
    e.rows(
        "scores",
        [
            [
                t("Все", "All") if r.scope == "all" else t("Первые", "First"),
                r.year,
                names[r.model],
                r.count,
                r.valid,
                r.full,
                r.points,
                r.maximum,
            ]
            for r in scores.sort_values(
                ["scope", "year", "model"], ascending=[True, True, False]
            ).itertuples()
        ],
    )
    e.rows(
        "new", [[int(r.code) - 113, examples[int(r.code)]["key"], r.raw] for r in new.itertuples()]
    )
    fig, ax = panels(height=2.35)
    ax[0].plot(h.epoch, h.loss, "ko-", ms=3)
    ax[0].set(
        xlabel=t("Эпоха", "Epoch"),
        ylabel=t("Потери на токен", "Loss per token"),
        xticks=list(h.epoch),
    )
    v = val.query("version==2").groupby("epoch")
    ax[1].plot(v.score.sum().index, v.score.sum(), "ko-", ms=4, label=t("Верно", "Correct"))
    ax[1].plot(
        v.valid.sum().index,
        v.valid.sum(),
        "ks--",
        mfc="white",
        ms=4,
        label=t("Числовая запись", "Numeric output"),
    )
    ax[1].legend(loc="center right")
    ax[1].set(
        xlabel=t("Эпоха", "Epoch"),
        ylabel=t("Из 18 заданий", "Out of 18 items"),
        xticks=[0, 1, 4, 8],
        yticks=[0, 6, 12, 18],
    )
    e.save(fig, "validation")


if __name__ == "__main__":
    build(render)
