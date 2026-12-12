"""Independent school chemistry exercises with deterministic arithmetic and property keys."""

import random, json
from resources import ROOT


def make():
    rng = random.Random(625)
    pairs = []

    def add(split, kind, q, key, reason):
        pairs.append(dict(split=split, kind=kind, question=q, key=str(key), basis=reason))

    # Integer masses and fixed main group compositions.
    atomic = dict(
        H=1,
        C=12,
        O=16,
        N=14,
        S=32,
        F=19,
        Na=23,
        K=39,
        Ca=40,
        Mg=24,
        Al=27,
        Si=28,
        P=31,
        Fe=56,
        Li=7,
        Br=80,
    )
    for formula in [
        "H2O",
        "CO2",
        "NH3",
        "NaF",
        "KF",
        "MgO",
        "CaO",
        "Na2O",
        "Li2O",
        "SO2",
        "SO3",
        "SiO2",
        "Al2O3",
        "Fe2O3",
        "FeO",
        "CaF2",
        "NaBr",
        "KBr",
        "MgF2",
        "CaBr2",
        "N2O",
        "NO",
        "NO2",
        "P2O5",
        "H2S",
        "CH4",
        "C2H6",
        "C2H4",
        "C3H8",
        "C6H6",
        "C2H2",
        "C4H10",
    ]:
        import re

        items = [(atomic[s], int(n or 1)) for s, n in re.findall("([A-Z][a-z]?)([0-9]*)", formula)]
        add(
            "train",
            "number",
            f"Вычислите молярную массу {formula} в г/моль по целочисленным атомным массам. Запишите число.",
            sum(a * b for a, b in items),
            " + ".join(f"{a}*{b}" for a, b in items),
        )
    metals = "Li Na K Mg Ca Al Fe Zn Cu Ag Ba Ni Co Mn Cr".split()
    other = "O H C N F P S Cl Br I He Ne Ar Se Xe".split()
    for _ in range(32):
        options = rng.sample(metals, 2) + rng.sample(other, 3)
        rng.shuffle(options)
        key = "".join(str(i) for i, x in enumerate(options, 1) if x in metals)
        add(
            "train",
            "choice",
            "Выберите два металла. Запишите номера по возрастанию без пробелов. " + number(options),
            key,
            ", ".join(s for s in options if s in metals),
        )
    groups = [
        ["Li", "Na", "K", "Rb", "Cs"],
        ["Be", "Mg", "Ca", "Sr", "Ba"],
        ["F", "Cl", "Br", "I"],
        ["He", "Ne", "Ar", "Kr", "Xe"],
    ]
    names = ["щелочной металл", "щёлочноземельный металл", "галоген", "благородный газ"]
    for _ in range(32):
        order = rng.sample(range(4), 4)
        ids = rng.sample(range(4), 3)
        items = [rng.choice(groups[i]) for i in ids]
        q = (
            "Сопоставьте элементы "
            + ", ".join(items)
            + " с семействами. "
            + number([names[i] for i in order])
            + " Запишите три цифры в порядке элементов."
        )
        add(
            "train",
            "match",
            q,
            "".join(str(order.index(i) + 1) for i in ids),
            ", ".join(names[i] for i in ids),
        )
    for molecule, count in [
        ("O3", 3),
        ("HNO3", 5),
        ("H3PO4", 8),
        ("CaCO3", 5),
        ("C6H12O6", 24),
        ("C2H5OH", 9),
    ]:
        add(
            "valid",
            "number",
            f"Сколько всего атомов содержит одна формульная единица {molecule}?",
            count,
            "Сумма стехиометрических индексов",
        )
    for yes, no in [
        (["KOH", "NaOH"], ["NaCl", "CaO", "SO2"]),
        (["Mg(OH)2", "Ca(OH)2"], ["H2O", "KCl", "Na2S"]),
        (["Ba(OH)2", "LiOH"], ["NO", "N2", "HCl"]),
        (["Cu(OH)2", "Fe(OH)3"], ["NaNO3", "SO3", "FeO"]),
        (["RbOH", "CsOH"], ["NH3", "FeCl3", "BaCl2"]),
        (["Sr(OH)2", "Fe(OH)2"], ["NaBr", "P2O5", "SiO2"]),
    ]:
        items = rng.sample(yes + no, 5)
        add(
            "valid",
            "choice",
            "Укажите два гидроксида металлов. Номера укажите по возрастанию. " + number(items),
            "".join(str(i) for i, s in enumerate(items, 1) if s in yes),
            ", ".join(yes),
        )
    for items, answers in [
        (["CH4", "C2H4", "C2H2"], "123"),
        (["C3H6 (пропен)", "C3H4 (пропин)", "C2H6"], "231"),
        (["C4H6 (бутин)", "C3H8", "C4H8 (бутен)"], "312"),
        (["пентан", "гексин", "пропен"], "132"),
        (["этин", "бутен", "гептан"], "321"),
        (["этен", "декан", "пентин"], "213"),
    ]:
        add(
            "valid",
            "match",
            "Для каждого углеводорода укажите класс. "
            + ", ".join(items)
            + ". 1) алкан 2) алкен 3) алкин. Три цифры подряд.",
            answers,
            "Одинарная, двойная или тройная связь",
        )
    for kind, q, key, reason in [
        (
            "number",
            "Чему равен заряд ядра аргона в единицах элементарного заряда?",
            "18",
            "Число протонов",
        ),
        (
            "choice",
            "Выберите две частицы с отрицательным зарядом. 1) Na+ 2) F− 3) Ca2+ 4) Cl− 5) Ne. Номера по возрастанию.",
            "24",
            "F− и Cl−",
        ),
        (
            "match",
            "Соотнесите названия водород, кислород, азот с формулами 1) O2 2) N2 3) H2. Запишите три цифры.",
            "312",
            "H2, O2, N2",
        ),
    ]:
        add("new", kind, q, key, reason)
    assert len(set(r["question"] for r in pairs)) == len(pairs)
    return pairs


def number(items):
    return " ".join(f"{i}) {s}" for i, s in enumerate(items, 1))


if __name__ == "__main__":
    (ROOT / "data/examples.json").write_text(
        json.dumps(make(), ensure_ascii=False, indent=2) + "\n"
    )
