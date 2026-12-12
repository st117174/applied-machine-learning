"""Extract the text layer of Russian chemistry exam papers in the FIPI layout."""

from collections import defaultdict
import re
import pdfplumber
from resources import HASH, digest


def join_glyphs(chars):
    # Equations may overlay reaction conditions and the shaft of an arrow.
    chars = sorted(chars, key=lambda c: c["x0"])
    text = ""
    prev = None
    for ch in chars:
        v = ch["text"].translate(str.maketrans("\uf0ae\uf0ac\uf02b\uf0b0\uf0be", "→←+°⎯"))
        if not v.strip() or v == "⎯":
            continue
        if prev is not None:
            gap = ch["x0"] - prev["x1"]
            if gap > 20:
                text += " | "
            elif gap > 1.55:
                text += " "
        text += v
        prev = ch
    return text.strip()


def lines(chars):
    groups = []
    # For scripts the nearest adjacent full-size character anchors the line.
    arrows = [a for a in chars if a["text"] in "⎯\uf0be"]

    def reaction(c):
        for a in arrows:
            if a["x0"] - 1 <= c["x0"] <= a["x1"] + 1 and -8 <= c["top"] - a["top"] <= 4:
                return dict(c, top=a["top"] + 1, size=9)
        return c

    chars = [reaction(c) for c in chars]
    main = [c for c in chars if c["size"] >= 7.1 and c["text"].strip()]

    def position(c):
        if c["size"] >= 7.1 or not c["text"].strip():
            return c["top"]
        nearby = [
            a for a in main if abs(a["top"] - c["top"]) <= 6.6 and abs(a["x0"] - c["x0"]) < 23
        ]
        if not nearby:
            return c["top"]
        return min(nearby, key=lambda a: abs(a["x0"] - c["x0"]) + 0.8 * abs(a["top"] - c["top"]))[
            "top"
        ]

    chars = [dict(c, baseline=position(c)) for c in chars]
    for ch in sorted(chars, key=lambda c: c["baseline"]):
        if not ch["text"].strip():
            continue
        # Attach raised and lowered digits to the nearest text baseline.
        if not groups or ch["baseline"] - groups[-1][0]["baseline"] > 7.6:
            groups.append([])
        groups[-1].append(ch)
    for group in groups:
        yield min(c["x0"] for c in group), group[0]["top"], join_glyphs(group)


def read_panel(panel, left):
    chars = [c for c in panel.chars if c["size"] > 3.5 and 46 < c["top"] < panel.height - 46]
    blocks = []
    for table in panel.find_tables():
        if len(table.rows) != 3 or len(table.rows[0].cells) != 3:
            continue
        for row in table.rows:
            for box in row.cells:
                if not box:
                    continue
                cell = [
                    c for c in chars if box[0] <= c["x0"] < box[2] and box[1] <= c["top"] < box[3]
                ]
                value = " ".join(s for _, _, s in lines(cell))
                blocks.append((box[0] - left, box[1], value))
        x, y, X, Y = table.bbox
        chars = [c for c in chars if not (x <= c["x0"] < X and y <= c["top"] < Y)]
    blocks.extend((x - left, y, s) for x, y, s in lines(chars))
    return sorted(blocks, key=lambda b: (b[1], b[0]))


def identify(path):
    sha = digest(path)
    return next((y for y, h in HASH.items() if h == sha), None)


def parse(path):
    raw = defaultdict(list)
    with pdfplumber.open(path) as doc:
        current = 0
        for p in doc.pages:
            half = p.width / 2 if p.width > p.height else p.width
            for left in [0, half] if half != p.width else [0]:
                panel = p.crop((left, 0, left + half, p.height))
                blocks = read_panel(panel, left)
                text = "\n".join(v for _, _, v in blocks)
                if (
                    re.search(r"Система оценивания|Критерии оценивания|Часть\s*2\b", text, re.I)
                    and current >= 1
                ):
                    return finish(raw)
                if not current and not re.search(r"Для выполнения заданий 1|Часть\s*1\b", text):
                    continue
                prefix = []
                active = False
                pending = False
                for x, y, line in blocks:
                    m = re.match(r"^(\d{1,2})\s*(?:\|\s*)?([А-ЯЁ].*)?$", line)
                    if x < 45 and m and 1 <= int(m[1]) <= 29:
                        number = int(m[1])
                        if number >= 29:
                            return finish(raw)
                        if number < current:
                            continue
                        if number != current or not pending:
                            raw[number].append([])
                        current = number
                        if current == 1:
                            context = "\n".join(prefix)
                            raw["series"] = context[context.rfind("Для выполнения") :]
                        if current == 21:
                            raw["ph"] = "\n".join(prefix)
                        if current == 26:
                            raw["mass"] = "\n".join(prefix)
                        active = True
                        pending = False
                        line = m[2] or ""
                    elif line == "ИЛИ" and current:
                        raw[current].append([])
                        active = True
                        pending = True
                        continue
                    elif line.startswith("Ответ:") or line.startswith("Не забудьте"):
                        active = False
                    if active and line:
                        raw[current][-1].append(line)
                    elif not active:
                        prefix.append(line)
    return finish(raw)


def finish(raw):
    result = {}
    for n in range(1, 29):
        variants = raw.get(n, [])
        for j, body in enumerate(variants):
            stem = "series" if n < 4 else "ph" if n == 21 else "mass" if n >= 26 else None
            prompt = (raw.get(stem, "") + "\n" if stem else "") + "\n".join(body)
            code = str(n) + (chr(97 + j) if len(variants) > 1 else "")
            result[code] = prompt.strip()
    return result
