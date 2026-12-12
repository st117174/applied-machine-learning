"""Build prompts for worked examples or an unlabelled PDF. No scoring inputs."""

import hashlib
import re

from decoder import infer, prepare
from reference import lookup

MODES = ("direct", "explain", "reference")
THOUGHT = 112
ANSWER = 12
MARK = "\nОтвет: "


def compact(q):
    text = prepare(q)
    text = re.sub(
        r"ко? ?каждой позиции,\s*обозначенной буквой,\s*подберите\s*соответствующую позицию,\s*обозначенную\s*цифрой\.",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"Запишите в таблицу (?:выбранные цифры|номера выбранных веществ) под соответствующими\s*буквами\.",
        "",
        text,
    )
    text = re.sub(r"(?:\s*\|\s*|\s+)(?=[1-9]\) )", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.replace(": \n", "\n").strip()


def spec(q):
    s = infer(prepare(q))
    return s


def prompt(e, q, mode):
    text = compact(q)
    form = spec(q)
    rule = form.instruction()
    if mode == "direct":
        request = "Химия. " + rule + " Без пояснений."
        lead = "Ответ: "
    else:
        request = (
            "Химия. В одной строке сопоставьте вещества со свойствами или покажите расчёт. На следующей строке напишите «Ответ: » и результат. "
            + rule
        )
        lead = "Решение: "
    ref = lookup(text) if mode == "reference" else ""
    payload = request + "\n" + ("Справка:\n" + ref + "\n" if ref else "") + "Задача:\n" + text
    chat = e.template.render(
        messages=[dict(role="user", content=payload)],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return e.encode(chat + lead)


def supervision(e, row, i):
    mode = "explain" if i % 5 == 0 else "reference"
    src = prompt(e, row["question"], mode)
    reason = e.encode(" ".join(row["basis"].split()))
    ans = e.encode(row["key"])
    label = reason + e.encode(MARK) + ans + [e.eos[0]]
    weight = [1.0] * (len(label) - len(ans) - 1) + [4.0] * len(ans) + [1.0]
    return src, label, weight


def identifier(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
