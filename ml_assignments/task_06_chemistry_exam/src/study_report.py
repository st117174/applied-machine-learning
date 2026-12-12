"""Bilingual tables for paired, out-of-sample evaluation of worked solutions."""

import json

import pandas as pd

from reporting import OUT, ROOT, panels


def dataset(key):
    return pd.read_csv(
        OUT / ("block_" + key + ".csv"),
        dtype={"year": str, "raw": str, "key": str, "code": str},
        keep_default_na=False,
    )


def supplement(e):
    t = e.tr
    cfg = json.loads((OUT / "block_selection.json").read_text())
    hist = dataset("history")
    diag_cases = dataset("diagnostic")
    explanation_counts = []
    for group, desc in [
        ("pick", t("Два номера", "Two choices")),
        ("many", t("Все подходящие", "Select all")),
        ("order", t("Порядок", "Ordering")),
        ("xy", t("Пара X, Y", "Pair X, Y")),
        ("table", t("Соответствие", "Matching")),
        ("number", t("Число", "Number")),
    ]:
        part = diag_cases[diag_cases.kind == group]
        explanation_counts.append(
            [
                desc,
                len(part),
                int(part.exact_explanation.sum()),
                int(part.generated_full.sum()),
                int(part.provided_full.sum()),
            ]
        )
    e.rows("diagnostic", explanation_counts)
    diag = dataset("diagnostic")
    e.values.update(
        FreeAnswers=int(diag.generated_full.sum()),
        GivenAnswers=int(diag.provided_full.sum()),
        ExactReasons=int(diag.exact_explanation.sum()),
    )
    valid = dataset("validation")
    grouped = valid.groupby(["epoch", "mode"])
    names = dict(
        zip(
            ["direct", "explain", "reference"],
            t(["Цифры", "Решение", "Справка"], ["Digits", "Working", "Reference"]),
        )
    )
    policies = dict(
        zip(
            ["whole", "rows", "centered"],
            t(
                ["Целиком", "По строкам", "С поправкой"],
                ["Whole answer", "Row by row", "Corrected"],
            ),
        )
    )
    row_test = dataset("rows")
    e.rows(
        "grid",
        [
            [epoch]
            + [
                f"{sum(d.score)} / {sum(d.full)}"
                for d in [grouped.get_group((epoch, mode)) for mode in names]
            ]
            for epoch in range(4)
        ],
    )
    e.rows(
        "rowtest",
        [
            [name]
            + [
                f"{sum(d.score)} / {sum(d.full)}"
                for d in [
                    row_test[(row_test.model == m) & (row_test.policy == p)]
                    for m in ["base", "adapted"]
                ]
            ]
            for p, name in policies.items()
        ],
    )
    v = valid[
        (valid.epoch == cfg["epoch"])
        & (valid["mode"] == valid.kind.map(cfg["modes"]))
        & (valid.kind != "table")
    ]
    rows = row_test[(row_test.model == "adapted") & (row_test.policy == cfg["policy"])]
    splits = dataset("formats")
    e.rows(
        "formats",
        [
            [
                name,
                len(sub),
                int(sub.common_score.sum()),
                int(sub.held_score.sum()),
                int(sub.chosen_score.sum()),
                names[cfg["modes"][kind]],
            ]
            for group, kind, name in [
                ("number", "number", t("Числа", "Numbers")),
                ("ordered", "xy", t("Порядок и пары", "Ordering and pairs")),
                ("choice", "pick", t("Выбор", "Selection")),
            ]
            for sub in [splits[splits.group == group]]
        ],
    )
    scores = dataset("scores")
    c = dataset("comparison").set_index("group")
    a = dataset("answers")
    e.values.update(
        RecallFull=int(dataset("recall").full.sum()),
        ThirdEpoch=cfg["epoch"],
        ThirdMode=names[cfg["mode"]],
        ThirdPolicy=policies[cfg["policy"]],
        ThirdLoss=e.fmt(hist.mean_loss.iloc[-1]),
        StartLoss=e.fmt(hist.mean_loss.iloc[0]),
        ThirdTime=e.fmt(hist.training_seconds.iloc[-1], 1),
        ThirdPrep=e.fmt(hist.encoding_seconds.iloc[-1], 1),
        ThirdPeak=e.fmt(hist.peak_mib.max(), 0),
        ThirdSize=(OUT / "worked.safetensors").stat().st_size,
        ThirdVal=int(v.score.sum() + rows.score.sum()),
        ThirdFull=int(v.full.sum() + rows.full.sum()),
        ThirdTestTime=e.fmt(dataset("time").seconds.sum(), 1),
        OverallSolved=int(c.loc["all", "adapted_full"]),
        OverallScore=int(c.loc["all", "adapted"]),
        OverallMax=int(c.loc["all", "maximum"]),
        OverallBase=int(c.loc["all", "base"]),
        OverallPartial=int(c.loc["all", "partial"]),
        OldNewScore=int(c.loc["previous", "adapted"]),
        OldNewSolved=int(c.loc["previous", "adapted_full"]),
        OfficialSolved=int(c.loc["official", "adapted_full"]),
        OfficialScore=int(c.loc["official", "adapted"]),
        PracticeSolved=int(c.loc["practice", "adapted_full"]),
        PracticeScore=int(c.loc["practice", "adapted"]),
        OverallWin=int(c.loc["all", "gained"]),
        OverallLoss=int(c.loc["all", "lost"]),
        OverallDifferent=int(c.loc["all", "changed"]),
    )

    def comparison_row(label, x, y):
        return [
            label,
            int(x["count"]),
            int(x.maximum),
            int(x.full),
            int(y.full),
            int(x.points),
            int(y.points),
            f"{y.points - x.points:+d}",
        ]

    def form_table(scope):
        table = []
        for year, g in scores[scores.scope == scope].groupby("year", sort=False):
            pair = g.set_index("model")
            table.append(comparison_row(year, pair.loc["base"], pair.loc["adapted"]))
        return table

    e.rows("exam", form_table("all"))
    e.rows("first", form_table("first")[:6])
    scopes = {
        "previous": t("ФИПИ 2026--2027", "FIPI 2026--2027"),
        "additional": t("ФИПИ 2022--2025", "FIPI 2022--2025"),
        "official": t("Все ФИПИ", "All FIPI"),
        "distinct_official": t("ФИПИ без повторов", "Distinct FIPI"),
        "new_official": t("Новые тексты ФИПИ", "New FIPI texts"),
        "new_strict": t("Сходство ниже 0,8", "Similarity below 0.8"),
        "practice": t("Кельчевская", "Kelchevskaya"),
        "all": t("Все условия", "All items"),
        "distinct": t("Все без повторов", "All distinct texts"),
    }
    e.rows(
        "robust",
        [
            [name]
            + [
                int(c.loc[k, j])
                for j in ("count", "maximum", "base_full", "adapted_full", "base", "adapted")
            ]
            + [f"{int(c.loc[k, 'change']):+d}"]
            for k, name in scopes.items()
        ],
    )
    kinds = ["pick", "many", "order", "xy", "table", "number"]
    labels = t(
        ["Два номера", "Все подходящие", "Порядок", "Пара X, Y", "Соответствие", "Число"],
        ["Two choices", "Select all", "Ordering", "Pair X, Y", "Matching", "Number"],
    )
    table = []
    for k, name in zip(kinds, labels):
        pair = (
            a[a.kind == k]
            .groupby("model")
            .agg(
                count=("score", "size"),
                maximum=("maximum", "sum"),
                points=("score", "sum"),
                full=("full", "sum"),
            )
        )
        table.append(comparison_row(name, pair.loc["base"], pair.loc["adapted"]))
    e.rows("errorgroups", table)
    comparison = dataset("control")
    adjusted = a[a.model == "adapted"].merge(
        comparison, on=["year", "code", "kind"], validate="one_to_one"
    )
    chance_rows = []
    for name, sub in [
        (t("Все условия", "All items"), adjusted),
        (t("Без повторов", "Distinct texts"), adjusted[adjusted.distinct == 1]),
    ]:
        chance_rows.append(
            [
                name,
                int(sub.full.sum()),
                e.fmt(sub.expected_full.sum(), 2),
                int(sub.score.sum()),
                e.fmt(sub.expected_marks.sum(), 2),
            ]
        )
    e.rows("control", chance_rows)
    pick = adjusted[adjusted.kind == "pick"]
    three = adjusted[(adjusted.kind == "table") & (adjusted["size"] == 3)]
    e.values.update(
        StartsTwo=int(pick.raw.str.startswith("2").sum()),
        KeyStartsTwo=int(pick.key.str.startswith("2").sum()),
        InOrder=int((three.raw == "123").sum()),
        InOrderRight=int(three[three.raw == "123"].full.sum()),
        ThreeCount=len(three),
        FourCount=int(((adjusted.kind == "table") & (adjusted["size"] == 4)).sum()),
    )
    h = dataset("new").pivot(index="code", columns="model", values="raw")
    questions = json.loads((ROOT / "data/examples.json").read_text())
    e.rows(
        "fresh",
        [
            [i + 1, questions[int(code)]["key"], h.loc[code, "base"], h.loc[code, "adapted"]]
            for i, code in enumerate(h.index)
        ],
    )
    fig, ax = panels(height=2.45)
    ax[0].plot(hist.epoch, hist.mean_loss, "ko-", ms=3)
    ax[0].set(
        xlabel=t("Эпоха", "Epoch"),
        ylabel=t("Потери на токен", "Loss per token"),
        xticks=[1, 2, 3],
        ylim=(0, 1.12 * hist.mean_loss.max()),
    )
    for style, mode in zip(["ko-", "ks--", "k^:"], names):
        d = valid[valid["mode"] == mode].groupby("epoch").score.sum()
        ax[1].plot(
            d.index,
            d,
            style,
            ms=3.5,
            label=names[mode],
            mfc="white" if mode == "explain" else "black",
        )
    maximum = max(20, int(grouped.score.sum().max()) + 3)
    ax[1].set(
        xlabel=t("Эпоха", "Epoch"),
        ylabel=t("Баллы из 66", "Marks out of 66"),
        xticks=[0, 1, 2, 3],
        ylim=(0, maximum),
        yticks=range(0, maximum + 1, 5),
    )
    ax[1].legend(fontsize=7, loc="best")
    e.save(fig, "worked")
