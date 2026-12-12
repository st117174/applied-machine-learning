"""Independent, reproducible exercises. No exam file is read by this module."""

import json
import random
import re

from examples import number
from resources import ROOT


def rows(left, right):
    letters = "АБВГ"[: len(left)]
    return "\n".join(
        [
            *(f"{a}) {v}" for a, v in zip(letters, left)),
            *(f"{i}) {v}" for i, v in enumerate(right, 1)),
            " ".join(letters),
        ]
    )


def validation():
    out = []

    def add(kind, q, key, basis, maximum=1, order="fixed"):
        out.append(
            dict(
                split="valid",
                kind=kind,
                question=q,
                key=str(key),
                basis=basis,
                maximum=maximum,
                order=order,
            )
        )

    def choice(text, options, correct, why):
        key = "".join(str(i + 1) for i, x in enumerate(options) if x in correct)
        assert len(key) == len(correct)
        add("choice", text + "\n" + number(options), key, why, order="any")

    choice(
        "Выберите два изотопа одного элемента. Первое число означает массовое число.",
        ["12C", "16O", "14N", "13C", "19F"],
        ["12C", "13C"],
        "Оба ядра углерода имеют заряд +6.",
    )
    choice(
        "Укажите две формулы с ионом аммония в составе соли.",
        ["NaNO3", "NH4I", "NO2", "NaNO2", "NH4Br"],
        ["NH4I", "NH4Br"],
        "Группа NH4 с зарядом +1.",
    )
    choice(
        "Найдите два органических соединения, содержащих карбонильную группу.",
        ["CH3OH", "CH3CHO", "CH3COCH3", "CH3OCH3", "C2H6"],
        ["CH3CHO", "CH3COCH3"],
        "Альдегид и кетон содержат связь C=O.",
    )
    choice(
        "Выберите два вещества, являющиеся простыми веществами кислорода.",
        ["O3", "H2O2", "CO", "O2", "SO3"],
        ["O3", "O2"],
        "Аллотропные модификации O2 и O3.",
    )
    choice(
        "Выберите две частицы с десятью протонами в ядре.",
        ["Na+", "Ne", "F−", "Mg2+", "Ne+"],
        ["Ne", "Ne+"],
        "Заряд ядра не зависит от числа электронов.",
    )
    choice(
        "Выберите два спирта с двумя гидроксильными группами.",
        ["этанол", "пропан-1,2-диол", "глицерин", "этан-1,2-диол", "фенол"],
        ["пропан-1,2-диол", "этан-1,2-диол"],
        "Суффикс диол соответствует двум группам OH.",
    )
    choice(
        "Укажите все частицы с суммарным зарядом ноль.",
        ["Cl−", "N2", "H2O", "Ba2+", "H2"],
        ["N2", "H2O", "H2"],
        "Две частицы заряжены, три нейтральны.",
    )
    choice(
        "Выберите все формулы веществ, которые содержат азот.",
        ["NH3", "NaCl", "KNO2", "H2SO3", "NaOH"],
        ["NH3", "KNO2"],
        "Символ азота N, символ натрия Na.",
    )

    def table(text, left, right, links):
        key = "".join(str(right.index(x) + 1) for x in links)
        add(
            "match",
            text + "\n" + rows(left, right),
            key,
            ", ".join(a + " — " + b for a, b in zip(left, links)),
            2 if len(key) == 4 else 1,
        )

    table(
        "Сопоставьте название кислоты и её кислотный остаток.",
        ["серная", "угольная", "азотная"],
        ["NO3−", "SO4²−", "Cl−", "CO3²−"],
        ["SO4²−", "CO3²−", "NO3−"],
    )
    table(
        "Установите соответствие между минералом и формулой его основного компонента.",
        ["кварц", "кальцит", "галит", "гематит"],
        ["NaCl", "Fe2O3", "CaCO3", "SiO2", "MgO"],
        ["SiO2", "CaCO3", "NaCl", "Fe2O3"],
    )
    table(
        "Установите число неспаренных электронов у атома в основном состоянии.",
        ["He", "N", "F", "O"],
        ["два", "один", "ноль", "три"],
        ["ноль", "три", "один", "два"],
    )
    table(
        "Соотнесите химический элемент и его название.",
        ["Hg", "Ag", "Sn"],
        ["серебро", "олово", "ртуть", "свинец"],
        ["ртуть", "серебро", "олово"],
    )
    table(
        "Для каждого соединения установите степень окисления кислорода.",
        ["Na2O2", "H2O", "OF2", "MgO"],
        ["−2", "−1", "+1", "+2"],
        ["−1", "−2", "+2", "−2"],
    )
    table(
        "Укажите форму молекулы.",
        ["CO2", "H2O", "CH4"],
        ["угловая", "линейная", "тетраэдрическая", "треугольная плоская"],
        ["линейная", "угловая", "тетраэдрическая"],
    )
    table(
        "Определите число атомов водорода в одной молекуле.",
        ["ацетилен", "метан", "аммиак", "этан"],
        ["3", "2", "4", "6", "5"],
        ["2", "4", "3", "6"],
    )
    table(
        "Соотнесите полимер и образующий его мономер.",
        ["полиэтилен", "полипропилен", "полистирол"],
        ["стирол", "пропен", "хлорэтен", "этен"],
        ["этен", "пропен", "стирол"],
    )
    table(
        "Установите соответствие между ионом и его зарядом в единицах заряда протона.",
        ["катион бария", "хлорид-ион", "катион калия", "оксид-ион"],
        ["−1", "+2", "−2", "+1"],
        ["+2", "−1", "+1", "−2"],
    )
    table(
        "Установите соответствие между названием и сокращённой структурной формулой.",
        ["этаналь", "этин", "этанол"],
        ["CH3CHO", "C2H5OH", "HC≡CH", "HCOOH"],
        ["CH3CHO", "HC≡CH", "C2H5OH"],
    )
    for q, options, names in [
        (
            "Расположите вещества в порядке возрастания числа атомов в молекуле.",
            ["NH3", "H2", "CO2", "CH4"],
            ["H2", "CO2", "NH3", "CH4"],
        ),
        (
            "Укажите номера изотопов в порядке убывания массового числа.",
            ["18O", "16O", "17O"],
            ["18O", "17O", "16O"],
        ),
        (
            "Расположите элементы в порядке возрастания порядкового номера.",
            ["Be", "He", "C", "H"],
            ["H", "He", "Be", "C"],
        ),
    ]:
        add(
            "order",
            q + "\n" + number(options),
            "".join(str(options.index(a) + 1) for a in names),
            " → ".join(names),
        )
    for q, opts, link in [
        (
            "Укажите число электронов в нейтральном атоме азота (X) и его анионе N3− (Y).",
            ["5", "6", "7", "8", "9", "10"],
            ["7", "10"],
        ),
        (
            "Каково число протонов (X) и нейтронов (Y) в ядре фосфора-31?",
            ["14", "16", "15", "31", "17"],
            ["15", "16"],
        ),
        (
            "Для схемы 2H2 + O2 = 2H2O выберите коэффициенты перед кислородом (X) и водой (Y).",
            ["3", "2", "4", "1"],
            ["1", "2"],
        ),
    ]:
        add(
            "xy",
            q + "\n" + number(opts) + "\nX Y",
            "".join(str(opts.index(a) + 1) for a in link),
            ", ".join(link),
            2,
        )
    for question, key, basis in [
        ("Сколько граммов составляют 4 моль алюминия при молярной массе 27 г/моль?", 108, "4 × 27"),
        (
            "В 2 л водного раствора содержится 0,7 моль вещества. Определите молярную концентрацию в моль/л с точностью до сотых.",
            "0,35",
            "0,7 / 2",
        ),
        ("Вычислите число молей атомов кислорода в 7 моль озона.", 21, "7 × 3"),
        (
            "Найдите плотность жидкости в г/мл, если масса 20 мл равна 16 г. Ответ дайте с точностью до десятых.",
            "0,8",
            "16 / 20",
        ),
        ("Определите число нейтронов в ядре калия-41. Зарядовое число равно 19.", 22, "41 − 19"),
        (
            "Сколько граммов составляют 750 миллиграммов образца? Запишите число с точностью до сотых.",
            "0,75",
            "750 / 1000",
        ),
    ]:
        add("number", question, key, basis)
    return out


def training():
    rng = random.Random(631)
    items = []

    def add(kind, q, key, basis, order="fixed", points=1):
        items.append(
            dict(
                split="train",
                kind=kind,
                question=q,
                key=str(key),
                basis=basis,
                maximum=points,
                order=order,
            )
        )

    # Integer masses are part of the task. All formulae here have no parentheses.
    masses = dict(
        H=1,
        C=12,
        O=16,
        N=14,
        S=32,
        Na=23,
        K=39,
        Ca=40,
        Al=27,
        Mg=24,
        Fe=56,
        Li=7,
        P=31,
        Si=28,
        F=19,
        Br=80,
    )
    formulas = "LiF NaF CaF2 KF KBr MgBr2 AlBr3 LiBr NaBr HBr HF H2S NH3 NaOH KOH LiOH Na2O K2O MgO CaO Al2O3 FeO Fe2O3 SiO2 CO CO2 SO2 SO3 NO N2O NO2 N2O5 K2S CaS FeS MgS Na2S Na2SO4 K2SO4 CaSO4 MgSO4 Na2CO3 K2CO3 CaCO3 MgCO3 NaHCO3 KHCO3 Na3PO4 K3PO4 H3PO4 H2SO3 H2SO4 HNO3 HNO2 NaNO3 KNO3 NaNO2 KNO2 C2H6 C4H10 CH4 C3H8 C6H6 C7H8 C2H4 C3H6 C2H2 CH3OH C2H5OH C6H12O6".split()

    def atoms(formula):
        d = {}
        for atom, count in re.findall(r"([A-Z][a-z]?)([0-9]*)", formula):
            d[atom] = d.get(atom, 0) + int(count or 1)
        return d

    def mass(formula):
        return sum(masses[a] * n for a, n in atoms(formula).items())

    def explain(formula):
        return " + ".join(f"{masses[a]}·{n}" for a, n in atoms(formula).items())

    for formula in rng.sample(formulas, 44):
        add(
            "number",
            f"Вычислите относительную формульную массу {formula}. Атомные массы округлите до целых. Ответ дайте с точностью до целых.",
            mass(formula),
            f"{formula}: {explain(formula)} = {mass(formula)}.",
        )
    # Number ratios expressed with one or two decimal places, using exact integer arithmetic.
    seen = set()
    for i in range(36):
        n = rng.choice([1, 2])
        amount = rng.choice([j for j in range(11, 399) if j % 10])
        while (n, amount) in seen:
            amount += 10
        seen.add((n, amount))
        vol = 10**n
        key = f"{amount // vol},{amount % vol:0{n}}"
        substance = rng.choice(["глюкозы", "ацетона", "карбамида"])
        density = "десятых" if n == 1 else "сотых"
        add(
            "number",
            f"В образце {amount} моль {substance} и {vol} моль воды. Чему равно отношение количества {substance} к количеству воды? Запишите число с точностью до {density}.",
            key,
            f"Отношение равно {amount} / {vol} = {key}.",
        )
    table = [
        (
            "Установите соответствие между кислотой и числом замещаемых атомов водорода в ней.",
            {
                "HCl": 1,
                "HF": 1,
                "HBr": 1,
                "HI": 1,
                "HNO3": 1,
                "HNO2": 1,
                "H2CO3": 2,
                "H2SO4": 2,
                "H2SO3": 2,
                "H3PO4": 3,
                "H2S": 2,
            },
        ),
        (
            "Каждому алкану поставьте в соответствие число связей между атомами углерода в его молекуле.",
            {
                "этан": 1,
                "пропан": 2,
                "бутан": 3,
                "пентан": 4,
                "гексан": 5,
                "гептан": 6,
                "октан": 7,
                "нонан": 8,
            },
        ),
        (
            "Сопоставьте вещество с числом различных химических элементов в его составе.",
            {f: len(atoms(f)) for f in formulas},
        ),
        (
            "Определите степень окисления серы в каждом веществе.",
            {
                "SO2": "+4",
                "SO3": "+6",
                "Na2S": "−2",
                "H2SO4": "+6",
                "K2SO3": "+4",
                "H2S": "−2",
                "FeS": "−2",
                "BaSO4": "+6",
                "NaHSO3": "+4",
                "S8": "0",
            },
        ),
        (
            "Установите соответствие между основанием и количеством гидроксогрупп в одной формульной единице.",
            {
                "KOH": 1,
                "NaOH": 1,
                "LiOH": 1,
                "Ba(OH)2": 2,
                "Mg(OH)2": 2,
                "Fe(OH)2": 2,
                "Fe(OH)3": 3,
                "Ca(OH)2": 2,
                "Cr(OH)3": 3,
            },
        ),
        (
            "Соотнесите формулу вещества с относительной формульной массой. Используйте целые атомные массы.",
            {f: mass(f) for f in formulas},
        ),
    ]
    for i in range(132):
        prompt, prop = table[i % len(table)]
        n = 3 if (i // 6) % 2 else 4
        left = rng.sample(list(prop), n)
        values = list(dict.fromkeys(prop[a] for a in left))
        pool = [v for v in dict.fromkeys(prop.values()) if v not in values]
        right = values + rng.sample(pool, min(len(pool), rng.choice([4, 5, 6]) - len(values)))
        rng.shuffle(right)
        key = "".join(str(right.index(prop[f]) + 1) for f in left)
        add(
            "match",
            prompt + "\n" + rows(left, right),
            key,
            ", ".join(f"{k} — {prop[k]}" for k in left) + ".",
            points=2 if n == 4 else 1,
        )
    for i in range(64):
        if i % 2:
            text, prop = rng.choice(
                [
                    (
                        "содержащие металл",
                        lambda f: any(a in atoms(f) for a in "Li Mg Al Na K Ca Fe".split()),
                    ),
                    (
                        "содержащие кислород и водород одновременно",
                        lambda f: {"H", "O"} <= set(atoms(f)),
                    ),
                    ("состоящие ровно из трёх химических элементов", lambda f: len(atoms(f)) == 3),
                ]
            )
        else:
            text, prop = (
                "имеющие относительную формульную массу больше 80 (массы атомов округлите до целых)",
                lambda f: mass(f) > 80,
            )
        n = 2 if i % 4 < 2 else rng.choice([2, 3])
        left = rng.sample([f for f in formulas if prop(f)], n) + rng.sample(
            [f for f in formulas if not prop(f)], 5 - n
        )
        rng.shuffle(left)
        key = "".join(str(j + 1) for j, a in enumerate(left) if prop(a))
        how = "два" if i % 4 < 2 else "все"
        add(
            "choice",
            f"Из предложенного перечня выберите {how} вещества, {text}.\n"
            + number(left)
            + "\nЗапишите номера выбранных веществ.",
            key,
            "Условие выполняется для " + ", ".join(f for f in left if prop(f)) + ".",
            order="any",
        )
    while sum(v["kind"] == "order" for v in items) < 24:
        opts = rng.sample(formulas, rng.choice([3, 4]))
        if len(set(map(mass, opts))) != len(opts):
            continue
        asc = rng.choice([True, False])
        seq = sorted(opts, key=mass, reverse=not asc)
        word = "возрастания" if asc else "убывания"
        add(
            "order",
            f"Расположите вещества в порядке {word} относительной формульной массы. Атомные массы округлите до целых.\n"
            + number(opts),
            "".join(str(opts.index(f) + 1) for f in seq),
            ", ".join(f"{k} — {mass(k)}" for k in seq) + ".",
        )
    for i in range(32):
        f = rng.choice([f for f in formulas if len(atoms(f)) == 2 and max(atoms(f).values()) <= 6])
        (a, m), (b, n) = list(atoms(f).items())
        opt = list(range(1, 7))
        rng.shuffle(opt)
        add(
            "xy",
            f"В формуле {f} индексы при символах {a} и {b} обозначены соответственно X и Y. Определите X и Y, считая отсутствующий индекс единицей.\n"
            + number(opt)
            + "\nX Y",
            str(opt.index(m) + 1) + str(opt.index(n) + 1),
            f"Индексы равны {m} и {n}.",
            points=2,
        )
    assert len(items) == 332
    return items


def assemble():
    items = training() + validation()
    assert len({r["question"] for r in items}) == len(items)
    return items


if __name__ == "__main__":
    (ROOT / "data/chemistry.json").write_text(
        json.dumps(assemble(), ensure_ascii=False, indent=2) + "\n"
    )
