"""Generation for text-layer chemistry problems. No scoring data are loaded here."""

import gc
import hashlib
import json
import re
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from resources import OUT

DRAFT = 384
LIMIT = 12
ALPHABET = "0123456789,"
END = 11
RANK = 16


@dataclass(frozen=True)
class Format:
    kind: str
    size: int
    count: int

    def instruction(self):
        if self.kind == "number":
            return "Запишите одно число. Десятичный разделитель — запятая."
        if self.kind == "many":
            return "Запишите номера всех подходящих вариантов подряд без повторов."
        if self.kind == "table":
            return f"Дайте {self.size} цифры в порядке строк таблицы. Номер варианта может повторяться."
        if self.kind == "xy":
            return "Дайте два номера подряд, сначала для X, затем для Y."
        if self.kind == "order":
            return f"Дайте {self.size} разных номеров подряд в требуемом порядке."
        return (
            f"Выберите ровно {self.size} варианта. Запишите их номера подряд в порядке возрастания."
        )

    def allowed(self, p):
        if self.kind == "number":
            if not p:
                return list(range(10))
            if "," in p:
                digits = len(p.split(",")[1])
                if digits == self.size or (self.size < 0 and digits >= 5):
                    return []
                return list(range(10)) + ([END] if self.size < 0 and digits else [])
            if p == "0" and self.size != 0:
                return [10] + ([END] if self.size < 0 else [])
            if self.size > 0 and len(p) >= LIMIT - self.size - 1:
                return [10]
            result = [] if p == "0" or len(p) >= LIMIT - 1 else list(range(10))
            if self.size != 0 and len(p) < LIMIT - 1:
                result.append(10)
            if self.size <= 0:
                result.append(END)
            return result
        if self.size > 0 and len(p) >= self.size:
            return []
        valid = list(range(1, self.count + 1))
        if self.kind == "pick":
            low = int(p[-1]) if p else 0
            return list(range(low + 1, self.count - self.size + len(p) + 2))
        if self.kind in ["order", "many"]:
            valid = [i for i in valid if str(i) not in p]
        if self.kind == "many" and p:
            valid.append(END)
        return valid


def infer(q):
    text = q.lower()
    options = {int(k) for k in re.findall(r"(?:^|[\s|])([1-9])\)", q, re.M)}
    if "ячейк" in text:
        options.update(int(k) for k in re.findall(r"^([1-9]) ", q, re.M))
    count = 0
    while count + 1 in options:
        count += 1
    if count < 2:
        size = next(
            (
                k
                for word, k in [("тысячных", 3), ("сотых", 2), ("десятых", 1), ("целых", 0)]
                if word in text
            ),
            -1,
        )
        return Format("number", size, 0)
    if re.search(r"[XХ]\s+[YУ]\s*$", q):
        return Format("xy", 2, count)
    letters = re.search(r"(А Б В(?: Г)?)\s*$", q)
    if letters:
        return Format("table", len(letters[1].split()), count)
    marks = set(re.findall(r"(?:^|\s)([АБВГ])\)", q))
    if len(marks) >= 2:
        return Format("table", len(marks), count)
    if re.search(r"в порядке (?:убыв|возраст|уменьш|увелич)|расположите", text):
        return Format("order", 3 if "выберите три" in text else count, count)
    if re.search(r"\b(два|две|двух)\b", text):
        return Format("pick", 2, count)
    if "три цифры" in text:
        return Format("table", 3, count)
    return Format("many", -1, count)


def prepare(q):
    # Rejoin only known administrative boilerplate. Preserve chemistry and units.
    q = re.sub(r"^Ответом к заданиям 26.{1,2}28.*?(?=При проведении расчётов)", "", q, flags=re.S)
    q = re.sub(r"Ответом в заданиях 1.{1,2}3.*?в данном ряду\.", "", q, flags=re.S)
    q = q.replace("← →", "⇌")
    q = re.sub(r"(?<=\d) \| (?=\d\))", " ", q)
    return q.strip()


def prefix(e, q, mode):
    q = prepare(q)
    hint = infer(q).instruction()
    if mode == "direct":
        msg = "Решите задание по химии. " + hint + " Не пишите объяснений и единиц измерения.\n" + q
        start = "Ответ: "
    else:
        msg = (
            "Решите задание по химии. Кратко обоснуйте ответ. Для таблицы разберите каждую букву отдельно. Для расчёта подставьте числа. Не переписывайте условие. В конце укажите ответ цифрами без пробелов. "
            + hint
            + "\n"
            + q
        )
        start = ""
    text = e.template.render(
        messages=[dict(role="user", content=msg)], add_generation_prompt=True, enable_thinking=False
    )
    return e.encode(text + start)


def draft(e, ids):
    cache = e.model.make_cache()
    last = ids
    out = []
    for _ in range(DRAFT):
        h = e.model.model(mx.array([last]), cache=cache)[:, -1]
        token = mx.argmax(e.head(h), axis=-1).item()
        if token in e.eos:
            break
        out.append(token)
        last = [token]
    return out


class Delta(nn.Module):
    """LoRA on the output projection of the final feed-forward sublayer."""

    def __init__(self):
        super().__init__()
        self.A = mx.random.normal((6144, RANK)) * 0.012
        self.B = mx.zeros((RANK, 2048))

    def __call__(self, z):
        return z.astype(mx.float32) @ self.A @ self.B


class Capture(nn.Module):
    def __init__(self, layer, hook):
        super().__init__()
        self.layer = layer
        self.hook = hook

    def __call__(self, x):
        self.hook(x)
        return self.layer(x)


class Solver:
    def __init__(self, e):
        mx.set_cache_limit(128 * 2**20)
        self.e = e
        self.inputs = []
        self.pre = []
        model = e.model.model
        self.norm = model.norm
        self.embed = model.embed_tokens(e.ids).astype(mx.float32)
        last = model.layers[-1].mlp
        last.down_proj = Capture(
            last.down_proj, lambda x: self.inputs.__setitem__(slice(None), [x])
        )
        model.norm = Capture(model.norm, lambda x: self.pre.__setitem__(slice(None), [x]))

    def states(self, tokens, start, cache):
        self.inputs.clear()
        self.pre.clear()
        self.e.model.model(mx.array([tokens]), cache=cache)
        a, b = self.inputs.pop()[0, start:], self.pre.pop()[0, start:]
        return a.astype(mx.float32), b.astype(mx.float32)

    def scores(self, h, v, delta):
        z = v if delta is None else v + delta(h)
        return self.norm(z) @ self.embed.T

    def conditioned(self, q, mode, solution=None):
        ids = prefix(self.e, q, mode)
        if mode == "direct":
            return ids, 0
        if solution is None:
            self.inputs.clear()
            self.pre.clear()
            solution = draft(self.e, ids)
            self.inputs.clear()
            self.pre.clear()
        return ids + solution + self.e.encode(
            "\n\nКраткий ответ (только цифры, без единиц): "
        ), len(solution)

    def answer(self, ids, form, delta=None):
        cache = self.e.model.make_cache()
        out = ""
        for _ in range(LIMIT):
            legal = form.allowed(out)
            if not legal:
                break
            h, v = self.states(ids, -1, cache)
            scores = self.scores(h, v, delta)[0, mx.array(legal)]
            i = legal[mx.argmax(scores).item()]
            if i == END:
                break
            out += ALPHABET[i]
            ids = [self.e.rows[i]]
        return out


def load_delta():
    net = Delta()
    net.load_weights(str(OUT / "chemistry.safetensors"), strict=True)
    return net


def generate(solver, items, mode, models, by_row=False):
    for code, q in items.items():
        form = infer(prepare(q))
        ids, n = solver.conditioned(q, mode) if q else ([], 0)
        # The adapter changes only the final projection, downstream of all caches.
        # Row answers contain a single digit, so their prefill is identical for both fits.
        prompts = row_prompts(solver, q, ids) if by_row and q else []
        predictions = {name: "" for name in models}
        for seq in prompts:
            h, v = solver.states(seq, -1, solver.e.model.make_cache())
            for label, net in models.items():
                scores = solver.scores(h, v, net)[0, 1 : form.count + 1]
                predictions[label] += str(1 + mx.argmax(scores).item())
        for label, net in models.items():
            raw = predictions[label] if prompts else (solver.answer(ids, form, net) if q else "")
            yield dict(
                code=code,
                model=label,
                raw=raw,
                tokens=len(raw),
                draft_tokens=n,
                kind=form.kind,
                question_hash=hashlib.sha256(q.encode()).hexdigest(),
                context_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            )

        gc.collect()
        mx.clear_cache()


def row_prompts(solver, q, ids):
    """Ask for one option number per literal row, using the same model draft."""
    text = prepare(q)
    parts = re.findall(r"(?:^|\n)([АБВГ])\)\s*([^\n|]*)", text)
    form = infer(text)
    if form.kind != "table" or len(parts) != form.size:
        return []
    suffix = solver.e.encode("\n\nКраткий ответ (только цифры, без единиц): ")
    core = ids[: -len(suffix)] if ids[-len(suffix) :] == suffix else ids
    prompts = []
    for letter, subject in parts:
        subject = re.split(r"\s+[1-9]\)", subject)[0].strip()
        prompts.append(
            core + solver.e.encode(f"\n\nДля позиции {letter}) {subject} подходит вариант номер ")
        )
    return prompts


def respond(solver, q, ids, delta, by_row):
    form = infer(prepare(q))
    prompts = row_prompts(solver, q, ids) if by_row else []
    if not prompts:
        return solver.answer(ids, form, delta)
    one = Format("table", 1, form.count)
    return "".join(solver.answer(seq, one, delta) for seq in prompts)
