"""Independent exercises on chemical concepts, with checkable worked solutions."""

import json
import random
from collections import Counter
from decimal import Decimal
from itertools import combinations

from corpus import rows, training, validation
from examples import number
from reference import ATOMS, INORG, MEDIUM, MOLECULES, SOLID
from resources import ROOT

SEED = 6825


def form(values):
    return "".join(str(i) for i in values)


def record(split, topic, kind, q, key, reason):
    return dict(
        split=split,
        topic=topic,
        kind=kind,
        question=q,
        key=str(key),
        basis=reason,
        maximum=1 + int(kind == "xy" or (kind == "match" and len(str(key)) == 4)),
        order="any" if kind == "choice" else "fixed",
    )


def tables():
    return [
        (
            "Период",
            "Сопоставьте атом и номер его периода.",
            {k: str(v["период"]) for k, v in ATOMS.items()},
        ),
        (
            "Группа",
            "Сопоставьте атом и номер группы (нумерация от 1 до 18).",
            {k: str(v["группа"]) for k, v in ATOMS.items()},
        ),
        (
            "Электроны",
            "Укажите число неспаренных электронов в основном состоянии каждого атома.",
            {k: str(v["неспаренных"]) for k, v in ATOMS.items() if v["Z"] <= 36},
        ),
        (
            "Внешний уровень",
            "Определите число электронов на внешнем уровне атома в основном состоянии.",
            {k: str(v["внешних"]) for k, v in ATOMS.items() if v["Z"] <= 36},
        ),
        (
            "Классы веществ",
            "Соотнесите неорганическое вещество и класс, к которому оно относится.",
            INORG,
        ),
        (
            "Связи",
            "Какой тип кристаллической решётки и связей соответствует каждому твёрдому веществу?",
            SOLID,
        ),
        (
            "Органические вещества",
            "Сопоставьте название органического соединения с его молекулярной формулой.",
            {k: v[0] for k, v in MOLECULES.items() if v[1] != "карбоновая кислота"},
        ),
        (
            "Строение",
            "Укажите класс органического соединения.",
            {k: v[1] for k, v in MOLECULES.items() if v[1] != "карбоновая кислота"},
        ),
        (
            "Среда",
            "Определите характер среды водного раствора по отношению к нейтральной среде.",
            {
                k: ["кислая", "кислая", "нейтральная", "щелочная", "щелочная"][v]
                for k, v in MEDIUM.items()
            },
        ),
        (
            "Электролиз",
            "Что преимущественно выделяется на катоде при электролизе водного раствора на инертных электродах?",
            {
                "AgNO3": "Ag",
                "CuSO4": "Cu",
                "Cu(NO3)2": "Cu",
                "NaNO3": "H2",
                "Na2SO4": "H2",
                "KCl": "H2",
                "KNO3": "H2",
                "NaOH": "H2",
                "BaCl2": "H2",
                "MgCl2": "H2",
                "AgF": "Ag",
                "LiBr": "H2",
                "Al2(SO4)3": "H2",
            },
        ),
        (
            "Ионный обмен",
            "Какой осадок образуется при смешивании водных растворов?",
            {
                "BaCl2 и Na2SO4": "BaSO4",
                "Ba(NO3)2 и K2SO4": "BaSO4",
                "AgNO3 и NaCl": "AgCl",
                "AgNO3 и KBr": "AgBr",
                "AgNO3 и KI": "AgI",
                "MgCl2 и NaOH": "Mg(OH)2",
                "CaCl2 и Na2CO3": "CaCO3",
                "CuSO4 и KOH": "Cu(OH)2",
                "FeCl3 и NaOH": "Fe(OH)3",
                "BaCl2 и K2CO3": "BaCO3",
            },
        ),
        (
            "Органические реакции",
            "Определите продукт полного гидрирования каждого ненасыщенного углеводорода без изменения скелета.",
            {
                "этин": "этан",
                "этен": "этан",
                "пропен": "пропан",
                "пропин": "пропан",
                "пропадиен": "пропан",
                "бутен-2": "бутан",
                "бутин-1": "бутан",
                "пентен-1": "пентан",
                "гексин-1": "гексан",
                "бутадиен-1,3": "бутан",
                "метилпропен": "метилпропан",
            },
        ),
        (
            "Химические реакции",
            "Для каждой реакции укажите её тип по числу и составу реагентов и продуктов.",
            {
                "2Mg + O2 → 2MgO": "соединение",
                "CaO + CO2 → CaCO3": "соединение",
                "SO3 + H2O → H2SO4": "соединение",
                "2H2O → 2H2 + O2": "разложение",
                "2H2O2 → 2H2O + O2": "разложение",
                "CaCO3 → CaO + CO2": "разложение",
                "Zn + CuSO4 → ZnSO4 + Cu": "замещение",
                "Fe + 2HCl → FeCl2 + H2": "замещение",
                "KOH + HCl → KCl + H2O": "обмен",
                "AgNO3 + KCl → KNO3 + AgCl": "обмен",
            },
        ),
        (
            "Степени окисления",
            "Какую степень окисления имеет азот в каждой частице?",
            {
                "N2": "0",
                "NH3": "−3",
                "NH4+": "−3",
                "HNO3": "+5",
                "NO2": "+4",
                "NO": "+2",
                "NaNO2": "+3",
                "KNO3": "+5",
                "N2O5": "+5",
                "N2O3": "+3",
                "HNO2": "+3",
                "Li3N": "−3",
            },
        ),
        (
            "Перенос электронов",
            "Определите число электронов, отданных одной частицей при окислении.",
            {
                "Al → Al3+": "3",
                "Fe2+ → Fe3+": "1",
                "Cu → Cu2+": "2",
                "Sn2+ → Sn4+": "2",
                "Mg → Mg2+": "2",
                "Au → Au3+": "3",
                "Na → Na+": "1",
                "K → K+": "1",
                "Fe → Fe3+": "3",
                "Mn2+ → Mn4+": "2",
                "Zn → Zn2+": "2",
            },
        ),
        (
            "Полимеры",
            "Соотнесите полимер и исходный мономер.",
            {
                "полиэтилен": "этен",
                "полипропилен": "пропен",
                "полистирол": "стирол",
                "поливинилхлорид": "хлорэтен",
                "политетрафторэтилен": "тетрафторэтен",
                "полиизопрен": "изопрен",
                "полибутадиен": "бутадиен-1,3",
                "полиметилметакрилат": "метилметакрилат",
            },
        ),
        (
            "Названия",
            "Найдите формулу вещества по его общепринятому названию.",
            {
                "пищевая сода": "NaHCO3",
                "кальцинированная сода": "Na2CO3",
                "гашёная известь": "Ca(OH)2",
                "негашёная известь": "CaO",
                "мел": "CaCO3",
                "поваренная соль": "NaCl",
                "нашатырь": "NH4Cl",
                "едкий натр": "NaOH",
                "едкое кали": "KOH",
                "поташ": "K2CO3",
                "медный купорос": "CuSO4·5H2O",
                "гипс": "CaSO4·2H2O",
            },
        ),
    ]


def extra():
    rng = random.Random(SEED)
    data = []

    def add(*args):
        data.append(record("train", *args))

    for topic, task, source in tables():
        seen = set()
        while len(seen) < 24:
            n = rng.choice([3, 4])
            subjects = rng.sample(list(source), n)
            if tuple(sorted(subjects)) in seen:
                continue
            seen.add(tuple(sorted(subjects)))
            values = [source[k] for k in subjects]
            answers = list(dict.fromkeys(values))
            others = [k for k in dict.fromkeys(source.values()) if k not in answers]
            answers += rng.sample(others, min(len(others), rng.choice([4, 5, 6]) - len(answers)))
            rng.shuffle(answers)
            key = form(answers.index(v) + 1 for v in values)
            explanation = ", ".join(f"{k} — {v}" for k, v in zip(subjects, values)) + "."
            add(topic, "match", task + "\n" + rows(subjects, answers), key, explanation)
    # Include distractors among candidate substances, distinct from the table exercises.
    predicates = [
        ("простые вещества", INORG, lambda v: v == "простое вещество"),
        ("соли", INORG, lambda v: "соль" in v),
        ("кислотные оксиды", INORG, lambda v: v == "кислотный оксид"),
        ("вещества с ионной решёткой", SOLID, lambda v: "ионная" in v),
        ("вещества с молекулярной решёткой", SOLID, lambda v: "молекулярная" in v),
        ("вещества с металлической решёткой", SOLID, lambda v: "металлическая" in v),
        ("вещества, водные растворы которых имеют pH выше 7 при 25 °C", MEDIUM, lambda v: v > 2),
        ("вещества, водные растворы которых имеют pH ниже 7 при 25 °C", MEDIUM, lambda v: v < 2),
        ("элементы третьего периода", {s: d["период"] for s, d in ATOMS.items()}, lambda v: v == 3),
        (
            "элементы с тремя неспаренными электронами в атоме в основном состоянии",
            {s: d["неспаренных"] for s, d in ATOMS.items() if d["Z"] <= 36},
            lambda v: v == 3,
        ),
        ("элементы группы 17", {s: d["группа"] for s, d in ATOMS.items()}, lambda v: v == 17),
        (
            "элементы с шестью p-электронами в атоме",
            {s: d["p"] for s, d in ATOMS.items()},
            lambda v: v == 6,
        ),
        (
            "элементы с четырьмя s-электронами в атоме",
            {s: d["s"] for s, d in ATOMS.items()},
            lambda v: v == 4,
        ),
    ]
    formulas = {k: v[0] for k, v in MOLECULES.items() if v[1] != "карбоновая кислота"}
    for query, a, b in [
        ("углеводороды", "N", "O"),
        ("азотсодержащие вещества", "N", None),
        ("кислородсодержащие вещества", "O", None),
    ]:
        predicates.append(
            (
                query,
                formulas,
                lambda v, a=a, b=b: a in v if b is None else a not in v and b not in v,
            )
        )
    for family in ["алкан", "спирт", "алкен", "амин", "альдегид", "алкин"]:
        predicates.append(
            (
                "соединения класса «" + family + "»",
                {k: MOLECULES[k][1] for k in formulas},
                lambda v, family=family: v == family,
            )
        )
    seen = set()
    for question, props, ok in predicates:
        total = 0
        while total < 10:
            n = rng.choice([2, 2, 3])
            values = rng.sample([k for k, v in props.items() if ok(v)], n) + rng.sample(
                [k for k, v in props.items() if not ok(v)], 5 - n
            )
            rng.shuffle(values)
            if tuple(sorted(values)) in seen:
                continue
            seen.add(tuple(sorted(values)))
            right = [s for s in values if ok(props[s])]
            phrase = (
                "Выберите все подходящие варианты"
                if n == 3 or total % 2
                else "Укажите два подходящих варианта"
            )
            q = f"{phrase}. Найдите {question}.\n" + number(values)
            key = form(values.index(k) + 1 for k in right)
            why = ", ".join(f"{k} — {props[k]}" for k in right) + "."
            if props is MEDIUM:
                why = ", ".join(right) + (
                    " дают щелочную среду." if ok(4) else " дают кислую среду."
                )
            add("Выбор по свойствам", "choice", q, key, why)
            total += 1
    for field, name in [
        ("Z", "заряда ядра"),
        ("ЭО", "электроотрицательности"),
        ("период", "номера периода"),
        ("группа", "номера группы"),
    ]:
        pool = [k for k, d in ATOMS.items() if d[field] != ""]
        for _ in range(16):
            rev = rng.choice([True, False])
            while True:
                signs = rng.sample(pool, rng.choice([3, 4]))
                if len({ATOMS[s][field] for s in signs}) == len(signs):
                    break
            seq = sorted(signs, key=lambda k: float(ATOMS[k][field]), reverse=rev)
            task = (
                "Расположите элементы в порядке "
                + ("убывания" if rev else "возрастания")
                + " "
                + name
                + "."
            )
            add(
                "Периодическая система",
                "order",
                task + "\n" + number(signs),
                form(signs.index(s) + 1 for s in seq),
                ", ".join(f"{s} — {ATOMS[s][field]}" for s in seq) + ".",
            )
    for gas, eq, ratio in [
        ("кислорода", "2Mg + O2 = 2MgO + 1204 кДж", 1204),
        ("водорода", "2H2 + O2 = 2H2O(ж) + 572 кДж", 286),
        ("углекислого газа", "C + O2 = CO2 + 394 кДж", 394),
        ("метана", "CH4 + 2O2 = CO2 + 2H2O(ж) + 890 кДж", 890),
    ]:
        for j in rng.sample(range(1, 51), 16):
            vol = Decimal("2.24") * j
            heat = Decimal(j) * ratio / 10
            if j % 2:
                question = f"Сколько теплоты в кДж соответствует {fmt(vol)} л {gas} при н.у. в реакции {eq}?"
                why = f"n = {fmt(vol)}/22,4 = {fmt(Decimal(j) / 10)} моль. Q = n·{ratio} = {fmt(heat)} кДж."
                key = fmt(heat)
            else:
                question = f"По уравнению {eq} выделилось {fmt(heat)} кДж. Какой объём {gas} (н.у.) в литрах этому соответствует?"
                why = f"n = {fmt(heat)}/{ratio} = {fmt(Decimal(j) / 10)} моль. V = 22,4n = {fmt(vol)} л."
                key = fmt(vol)
            add("Тепловой эффект", "number", question, key, why)
    for m in [80, 125, 160, 200, 250, 400, 500, 800]:
        for w in rng.sample(range(2, 36), 7):
            amount = Decimal(m) * w / 100
            question = f"В растворе глюкозы массой {m} г содержится {fmt(amount)} г глюкозы. Найдите её массовую долю в процентах."
            why = f"100·{fmt(amount)}/{m} = {w} %."
            add("Массовая доля", "number", question, w, why)
    for eq, sign, side in [
        ("A(г) + B(г) ⇌ C(г) + Q", 1, 1),
        ("2A(г) ⇌ B(г) + C(г) − Q", -1, 0),
        ("A(г) ⇌ 2B(г) + Q", 1, -1),
        ("A(г) + B(г) ⇌ 2C(г) − Q", -1, 0),
        ("2A(г) + B(г) ⇌ 2C(г) − Q", -1, 1),
    ]:
        labels = ["нет сдвига", "вправо", "влево"]
        props = {
            "сжатие при постоянной температуре": side,
            "расширение при постоянной температуре": -side,
            "нагревание при постоянном давлении": -sign,
            "охлаждение при постоянном давлении": sign,
            "катализатор": 0,
            "введение A при постоянных объёме и температуре": 1,
            "удаление A при постоянных объёме и температуре": -1,
        }
        for left in rng.sample(list(combinations(props, 3)), 8):
            right = rng.sample(labels, 3)
            key = form(right.index(labels[props[a]]) + 1 for a in left)
            why = ", ".join(
                a.split()[0]
                + " "
                + (a.split()[1] if a.startswith(("введение", "удаление")) else "")
                + " — "
                + labels[props[a]]
                for a in left
            )
            add(
                "Равновесие",
                "match",
                f"Куда сместится равновесие идеальных газов {eq}? Q > 0.\n" + rows(left, right),
                key,
                why.replace("  ", " ") + ".",
            )
    return data


def fmt(x):
    return format(Decimal(x).normalize(), "f").replace(".", ",")


def control():
    data = []

    def table(q, left, right, links):
        assert len(links) == len(left)
        data.append(
            record(
                "valid",
                "Контроль свойств",
                "match",
                q + "\n" + rows(left, right),
                form(right.index(v) + 1 for v in links),
                ", ".join(f"{k} — {v}" for k, v in zip(left, links)) + ".",
            )
        )

    table(
        "Для каждого атома укажите число внутренних электронных оболочек до внешней.",
        "Cl Be Ca".split(),
        list("1234"),
        list("213"),
    )
    table(
        "Определите число электронов на p-подуровне внешнего уровня атома.",
        "Al S Ar C".split(),
        list("64123"),
        list("1462"),
    )
    table(
        "Укажите общее число атомов водорода в молекуле каждого вещества.",
        "этен этин пропан метанол".split(),
        list("2468"),
        list("4284"),
    )
    table(
        "Соотнесите частицу и степень окисления углерода.",
        "CH4 CO CO2".split(),
        ["0", "−4", "+4", "+2"],
        ["−4", "+2", "+4"],
    )
    table(
        "Укажите знак заряда иона в водном растворе.",
        "NO3− Ca2+ K+ OH−".split(),
        ["плюс", "минус"],
        ["минус", "плюс", "плюс", "минус"],
    )
    table(
        "Соотнесите название вещества с формулой.",
        "метан аммиак фосфин".split(),
        ["PH3", "SiH4", "CH4", "NH3"],
        ["CH4", "NH3", "PH3"],
    )
    table(
        "Определите цвет лакмуса в растворах.",
        "HBr KCl KOH HNO3".split(),
        ["синий", "фиолетовый", "красный"],
        ["красный", "фиолетовый", "синий", "красный"],
    )
    table(
        "Укажите наличие кратной связи между атомами углерода.",
        "пропан пропин пропен".split(),
        ["двойная", "тройная", "нет"],
        ["нет", "тройная", "двойная"],
    )
    for q, items, chosen, why in [
        (
            "Какие два атома имеют завершённую внешнюю оболочку?",
            "Ne F Kr Cl Ba",
            "Kr Ne",
            "Благородные газы.",
        ),
        (
            "Для каких двух атомов внешний уровень содержит пять электронов?",
            "B As P Cl Ar",
            "P As",
            "Группа 15.",
        ),
        (
            "Выберите два соединения без атомов металла.",
            "CaO H2O MgCl2 CH4 Na3P",
            "CH4 H2O",
            "Вода и метан.",
        ),
        (
            "Выберите два соединения, в которых массовая доля кислорода превышает 50 %.",
            "CuO CO2 CaO H2O K2O",
            "CO2 H2O",
            "32/44 и 16/18.",
        ),
        (
            "Выберите все молекулы с одной связью C=C.",
            "этан этен пропен этин бутен-2",
            "этен пропен бутен-2",
            "Алкены.",
        ),
        (
            "Какие две соли образованы сильной кислотой и слабым основанием?",
            "NaI NH4Br KCl ZnSO4 NaF",
            "NH4Br ZnSO4",
            "Гидролиз катиона.",
        ),
        (
            "Выберите два ациклических соединения состава C3H6O.",
            "пропаналь пропан пропанол-1 ацетон этаналь",
            "пропаналь ацетон",
            "Кетон и альдегид.",
        ),
        (
            "Найдите два бинарных соединения щелочного металла с галогеном.",
            "NaF CaI2 Li2O KBr NH4Cl",
            "NaF KBr",
            "Фторид натрия и бромид калия.",
        ),
    ]:
        key = form(i + 1 for i, item in enumerate(items.split()) if item in chosen.split())
        data.append(
            record("valid", "Контроль выбора", "choice", q + "\n" + number(items.split()), key, why)
        )
    for q, values, seq, why in [
        (
            "Расположите атомы в порядке возрастания числа электронов на внешнем уровне.",
            "S Na Al F",
            "Na Al S F",
            "1, 3, 6, 7.",
        ),
        (
            "Расположите соединения в порядке убывания степени окисления азота.",
            "N2O3 NO N2O5",
            "N2O5 N2O3 NO",
            "+5, +3, +2.",
        ),
        (
            "Расположите галогены в порядке уменьшения электроотрицательности.",
            "Br I Cl F",
            "F Cl Br I",
            "Убывает вниз по группе.",
        ),
        (
            "Расположите частицы в порядке возрастания числа атомов кислорода.",
            "HNO3 CO H2SO4 NO2",
            "CO NO2 HNO3 H2SO4",
            "1, 2, 3, 4.",
        ),
    ]:
        data.append(
            record(
                "valid",
                "Контроль порядка",
                "order",
                q + "\n" + number(values.split()),
                form(values.split().index(x) + 1 for x in seq.split()),
                why,
            )
        )
    for q, key, why in [
        ("Найдите объём в литрах, занимаемый 0,25 моль гелия при н.у.", "5,6", "22,4·0,25 л."),
        ("В 120 г 15%-ного раствора глюкозы сколько граммов воды?", "102", "120·0,85 г."),
        (
            "Из 6 моль исходного вещества получают 4 моль продукта. Сколько моль продукта дадут 27 моль этого вещества?",
            "18",
            "27·4/6 моль.",
        ),
        (
            "При образовании 2 моль воды выделилось 572 кДж. Сколько кДж выделится при образовании 3 моль?",
            "858",
            "572·3/2 кДж.",
        ),
    ]:
        data.append(record("valid", "Контроль расчётов", "number", q, key, why))
    return data


def compose():
    old = [dict(r, topic="Исходные упражнения") for r in training() + validation()]
    data = old + extra() + control()
    assert len({r["question"] for r in data}) == len(data)
    return data


if __name__ == "__main__":
    data = compose()
    print(Counter((a["split"], a["kind"]) for a in data))
    (ROOT / "data/practice.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
