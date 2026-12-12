"""Extract the text layer of Russian chemistry exam papers in the FIPI layout."""

import re
from collections import defaultdict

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
        text += v.replace("\uf06f", "°").replace("\uf03d", "=")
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
        # A low subscript can lie nearer to the next line of prose than to its
        # own formula. Attach it first to the preceding adjacent element symbol.
        if c["text"].isdigit() and any(
            abs(a["top"] - c["top"]) < 11 and a["text"] == "→" for a in main
        ):
            adjacent = [
                a
                for a in nearby
                if a["text"].isascii()
                and a["text"].isalpha()
                and 4.9 < c["top"] - a["top"] < 6.6
                and abs(a["x1"] - c["x0"]) < 2
            ]
            if adjacent:
                return adjacent[0]["top"]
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


def practice_blocks(panel, left):
    """The compact two-page layout uses larger, lowered formula indices."""
    chars = [dict(c) for c in panel.chars if c["size"] > 3.5 and 23 < c["top"] < panel.height - 38]
    for c in chars:
        if c["size"] < 8.9 and (c["text"].isdigit() or c["text"] in "+−-°"):
            c["size"] = 6
    # Resolve a label above an arrow separately from the horizontal shaft.
    for head in [c for c in chars if c["text"] in (">", "→")]:
        x, y = head["x0"], head["top"]
        shaft = [
            c
            for c in chars
            if c["text"] in "–—-" and abs(c["top"] - y) < 1.6 and 0 < x - c["x0"] < 54
        ]
        if head["text"] == ">" and not shaft:
            continue
        start = min([x] + [c["x0"] for c in shaft])
        label = [
            c
            for c in chars
            if start - 5 < c["x0"] < head["x1"] + 4
            and 3.2 < y - c["top"] < 11.2
            and c["text"].strip()
        ]
        if not any(c["text"].isalpha() for c in label):
            continue
        label += [
            c
            for c in chars
            if c not in label
            and c["text"].isdigit()
            and start - 5 < c["x0"] < head["x1"] + 4
            and -1 < y - c["top"] <= 3.2
            and c["size"] < 9
        ]
        caption = join_glyphs(label)
        chars = [c for c in chars if c not in shaft + label]
        head.update(text=" —[" + caption + "]→ ", x0=start)
        for c in chars:
            if c["text"].isdigit() and 4.5 < c["top"] - y < 8 and c["size"] < head["size"]:
                c["top"] = y
    blocks = []
    anchors = [c for c in chars if c["text"].isdigit() and c["x0"] - left < 60 and c["top"] > 250]
    # The grid has three consecutive rows of three numbered cells.
    triples = []
    for a in anchors:
        if a["text"] not in "147":
            continue
        row = sorted(
            (c for c in chars if abs(c["top"] - a["top"]) < 2 and c["text"].isdigit()),
            key=lambda x: x["x0"],
        )
        if len(row) == 3 and [int(c["text"]) for c in row] == list(
            range(int(a["text"]), int(a["text"]) + 3)
        ):
            triples.append(row)
    if len(triples) == 3:
        for i, row in enumerate(triples):
            top = row[0]["top"] - 3
            end = top + (triples[1][0]["top"] - triples[0][0]["top"])
            for j, c in enumerate(row):
                x = c["x0"] - 5
                edge = row[j + 1]["x0"] - 5 if j < 2 else panel.bbox[2]
                group = [v for v in chars if top <= v["top"] < end and x <= v["x0"] < edge]
                blocks.append((x - left, top, " ".join(s for _, _, s in lines(group))))
            chars = [v for v in chars if not top <= v["top"] < end]
    blocks.extend((x - left, y, s) for x, y, s in lines(chars))
    return sorted(blocks, key=lambda b: (b[1], b[0]))


def read_panel(panel, left):
    if 395 < panel.width < 398 and 590 < panel.height < 600:
        return practice_blocks(panel, left)
    chars = [c for c in panel.chars if c["size"] > 3.5 and 46 < c["top"] < panel.height - 46]
    blocks = []
    # The 2022–24 typesetter uses vector paths for reaction arrows.
    for shaft in panel.lines:
        if not (shaft["width"] > 12 and shaft["height"] < 1):
            continue
        x, y = shaft["x1"], shaft["top"]
        if any(
            abs(c["x1"] - x) < 1 and c["top"] <= y <= c["bottom"] and 2 <= c["width"] <= 8
            for c in panel.curves
        ):
            chars.append(dict(x0=x - 3, x1=x, top=y - 4, size=9, text="→"))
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
                        if active and line.startswith("Ответ:"):
                            label = re.sub(r"[ |]+", " ", line.split(":", 1)[1]).strip()
                            if label in ("А Б В", "А Б В Г", "X Y", "Х Y") and 395 < half < 398:
                                raw[current][-1].append(label)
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
