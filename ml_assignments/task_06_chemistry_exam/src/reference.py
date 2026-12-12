"""Static school chemistry reference. Lookup takes plain text and has no access to keys."""

import csv
import re

from resources import ROOT


def elements():
    core, data = {}, {}
    with (ROOT / "data/atoms.csv").open() as f:
        for record in csv.DictReader(f):
            z, symbol = int(record["AtomicNumber"]), record["Symbol"]
            config = re.sub(
                r"\[(\w+)\]", lambda m: core[m[1]] + " ", record["ElectronConfiguration"]
            )
            core[symbol] = config
            parts = [
                (int(k), orbital, int(n))
                for k, orbital, n in re.findall(r"(\d)([spdf])(\d+)", config)
            ]
            assert sum(n for _, _, n in parts) == z
            p = next(i + 1 for i, end in enumerate([2, 10, 18, 36, 54, 86]) if z <= end)
            outer = [(k, t, n) for k, t, n in parts if k == p]
            unpaired = lambda t, n: min(n, 2 * ("spdf".index(t) * 2 + 1) - n)
            group = z - [0, 2, 10, 18, 36, 54][p - 1]
            if p == 1 and z == 2:
                group = 18
            if p in (2, 3) and group > 2:
                group += 10
            data[symbol] = {
                "Z": z,
                "период": p,
                "группа": group,
                "s": sum(n for _, t, n in parts if t == "s"),
                "p": sum(n for _, t, n in parts if t == "p"),
                "внешних": sum(n for k, t, n in outer),
                "неспаренных": sum(unpaired(t, n) for k, t, n in parts),
                "неспаренных снаружи": sum(unpaired(t, n) for k, t, n in outer),
                "ЭО": record["Electronegativity"],
                "типичные степени": record["OxidationStates"].replace(" ", ""),
            }
    assert len(data) == 56
    return data


ATOMS = elements()

# Formulae, structural classes and common synonyms. Each row describes a family.
ORGANIC = {
    "алкан": "метан:CH4 этан:C2H6 пропан:C3H8 бутан:C4H10 метилпропан:C4H10 пентан:C5H12 метилбутан:C5H12 гексан:C6H14 гептан:C7H16 октан:C8H18 нонан:C9H20 декан:C10H22",
    "алкен": "этен:C2H4 этилен:C2H4 пропен:C3H6 пропилен:C3H6 бутен-1:C4H8 бутен-2:C4H8 метилпропен:C4H8 пентен-1:C5H10 гексен-1:C6H12 гептен-1:C7H14",
    "циклоалкан": "циклопропан:C3H6 циклобутан:C4H8 циклопентан:C5H10 циклогексан:C6H12 циклогептан:C7H14",
    "алкин": "этин:C2H2 ацетилен:C2H2 пропин:C3H4 бутин-1:C4H6 бутин-2:C4H6 пентин-1:C5H8 пентин-2:C5H8 3-метилбутин-1:C5H8 гексин-1:C6H10",
    "алкадиен": "пропадиен:C3H4 бутадиен-1,3:C4H6 изопрен:C5H8 пентадиен-1,3:C5H8 гексадиен-1,3:C6H10",
    "циклический диен": "циклопентадиен:C5H6 циклогексадиен-1,3:C6H8",
    "арен": "бензол:C6H6 толуол:C7H8 этилбензол:C8H10 ксилол:C8H10 изопропилбензол:C9H12 стирол:C8H8",
    "спирт": "метанол:CH4O этанол:C2H6O пропанол-1:C3H8O пропанол-2:C3H8O бутанол-1:C4H10O бутанол-2:C4H10O 2-метилпропанол-2:C4H10O пентанол-1:C5H12O этиленгликоль:C2H6O2 глицерин:C3H8O3",
    "альдегид": "метаналь:CH2O формальдегид:CH2O этаналь:C2H4O ацетальдегид:C2H4O пропаналь:C3H6O бутаналь:C4H8O пентаналь:C5H10O",
    "кетон": "ацетон:C3H6O пропанон:C3H6O бутанон:C4H8O пентанон-2:C5H10O",
    "амин": "метиламин:CH5N диметиламин:C2H7N этиламин:C2H7N пропиламин:C3H9N диэтиламин:C4H11N триэтиламин:C6H15N триметиламин:C3H9N анилин:C6H7N 4-метиланилин:C7H9N",
    "фенол": "фенол:C6H6O крезол:C7H8O",
    "углевод": "глюкоза:C6H12O6 фруктоза:C6H12O6 сахароза:C12H22O11 рибоза:C5H10O5",
    "карбоновая кислота": "муравьиная:CH2O2 уксусная:C2H4O2 пропановая:C3H6O2 бутановая:C4H8O2 бензойная:C7H6O2",
    "аминокислота": "глицин:C2H5NO2 аланин:C3H7NO2 валин:C5H11NO2",
    "сложный эфир": "метилацетат:C3H6O2 этилацетат:C4H8O2 метилформиат:C2H4O2",
}
MOLECULES = {
    item.split(":")[0]: (item.split(":")[1], family)
    for family, values in ORGANIC.items()
    for item in values.split()
}
ACIDITY = {
    "сильная кислота": "HCl HBr HI HNO3 HClO4",
    "кислая среда (гидролиз)": "NH4Cl NH4Br NH4NO3 (NH4)2SO4 AlCl3 Al(NO3)3 FeCl3 FeSO4 CuSO4 CuCl2 ZnCl2 ZnSO4",
    "нейтральная среда": "LiCl NaCl KCl NaBr KBr NaI KI KNO3 NaNO3 BaCl2 CaCl2",
    "щелочная среда (гидролиз)": "Na2CO3 K2CO3 Na3PO4 K3PO4 Na2S K2S KF NaF CH3COONa CH3COOK Na2SO3 K2SO3 Na2SiO3",
    "сильное основание": "LiOH KOH NaOH RbOH CsOH",
}
MEDIUM = {f: k for k, fs in enumerate(ACIDITY.values()) for f in fs.split()}
BOND = {
    "ионная решётка, одноатомные ионы": "NaCl NaBr KI LiF CaCl2 MgF2 K2O Na2O CaO BaO MgO KCl Al2O3",
    "ионная решётка, полярные связи внутри ионов": "NaOH KOH Ca(OH)2 Ba(OH)2 KNO3 NaNO3 NH4Cl NH4NO3 Na2SO4 Na2CO3 K2CO3 CaCO3 K2SO4 CuSO4 NaHCO3 MgSO4 Na3PO4 CH3COONa C2H5ONa",
    "молекулярная решётка, полярные связи": "H2O NH3 SO2 CO2 HCl HBr H2S CO HF NO P4O10",
    "молекулярная решётка, неполярные связи": "I2 Br2 Cl2 N2 O2 H2 P4 F2 S8",
    "атомная решётка": "Si SiO2 SiC алмаз графит",
    "металлическая решётка": "Al Fe Cu Zn Na K Mg Au Ag",
}
CLASSES = {
    "основный оксид": "Na2O K2O Li2O CaO MgO BaO CuO FeO",
    "кислотный оксид": "CO2 SO2 SO3 N2O5 SiO2 P4O10 CrO3",
    "амфотерный оксид": "BeO Al2O3 ZnO Cr2O3",
    "несолеобразующий оксид": "CO N2O NO",
    "сильная кислота": "HCl HBr HI HNO3 HClO4 H2SO4",
    "слабая кислота": "HF H2S H2CO3 H3PO4 H2SiO3 CH3COOH HCOOH HNO2",
    "щёлочь": "NaOH KOH LiOH Ba(OH)2 RbOH",
    "амфотерный гидроксид": "Zn(OH)2 Al(OH)3 Be(OH)2 Cr(OH)3",
    "кислая соль": "NaHSO4 KHSO4 NaHCO3 KHCO3 NaH2PO4 K2HPO4 NaHS",
    "средняя соль": "NaCl KCl NaBr CaF2 KNO3 CaCO3 Na2SO4 NH4Cl K2SO3 MgSO4 FeCl3",
    "простое вещество": "алмаз графит O2 H2 S8 O3 Fe Cu N2 Br2 Ag Si",
    "пероксид": "H2O2 Na2O2 BaO2",
}


def invert(groups):
    return {f: g for g, fs in groups.items() for f in fs.split()}


SOLID, INORG = invert(BOND), invert(CLASSES)
RULES = [
    (
        r"радиус|металлическ.*свойств",
        "В периоде слева направо радиус обычно убывает, неметаллические свойства усиливаются. В группе вниз радиус растёт.",
    ),
    (
        r"степен.*окисл|восстановител|окислител",
        "Сумма степеней окисления равна заряду. Восстановитель повышает свою степень окисления, окислитель понижает. В простом веществе она 0, у H обычно +1, в гидридах металлов −1, у O обычно −2, в пероксидах −1, в OF2 +2.",
    ),
    (
        r"изомер",
        "Изомеры имеют одинаковую молекулярную формулу, но разное строение. Межклассовые изомеры относятся к разным классам.",
    ),
    (
        r"различить|осад|признак.*реакц|пробирк",
        "Растворимы нитраты, соли щелочных металлов и аммония. Белые осадки дают AgCl, BaSO4, CaCO3, голубой Cu(OH)2, бурый Fe(OH)3. С кислотой карбонат выделяет CO2, сульфит SO2, сульфид H2S.",
    ),
    (
        r"равновес.*систем|смещени|равновеси.*смест",
        "Добавление реагента или удаление продукта сдвигает равновесие вправо. Повышение давления благоприятствует меньшему числу молей газа. Нагревание смещает равновесие в эндотермическую сторону. Катализатор не смещает равновесие.",
    ),
    (
        r"концентраци.*равновес|равновес.*концентрац",
        "Изменения концентраций при постоянном объёме пропорциональны коэффициентам. Реагенты расходуются, продукты накапливаются.",
    ),
    (
        r"скорост",
        "Рост температуры, концентрации реагента, площади контакта и добавление катализатора обычно ускоряют реакцию. Активность убывает в ряду Mg, Al, Zn, Fe, Ni, Sn, Pb, H2, Cu, Ag.",
    ),
    (
        r"электролиз",
        "Инертные электроды. В водном растворе у активных металлов до Al включительно вместо металла выделяется водород, у Cu, Ag, Hg выделяется металл. Нитраты и сульфаты дают кислород, концентрированные хлориды и бромиды — галоген. В расплаве галогенида выделяются металл и галоген.",
    ),
    (
        r"гидратац|гидрирован|присоединени",
        "Гидратация присоединяет воду. В обычной кислотной гидратации алкена OH присоединяется к более замещённому атому углерода. При гидратации терминального алкина в присутствии солей ртути образуется метилкетон, из ацетилена — этаналь.",
    ),
    (
        r"кислотност|значени.*ph|показателя ph",
        "При равных концентрациях pH растёт в ряду сильная кислота, кислая среда вследствие гидролиза, нейтральная, щелочная вследствие гидролиза, сильная щёлочь.",
    ),
    (
        r"термохим|кдж|н\.у\.|количество теплоты",
        "При н.у. V = 22,4n л. n = m/M. Теплота пропорциональна количеству вещества, делённому на его коэффициент в уравнении. 1000 мл = 1 л.",
    ),
    (
        r"массов.*дол",
        "Массовая доля в процентах равна 100m вещества / m раствора. При испарении воды масса нелетучей соли сохраняется.",
    ),
    (
        r"выход|примес",
        "Масса чистого вещества равна массе образца, умноженной на долю чистого вещества. Практический выход равен теоретическому, умноженному на долю выхода.",
    ),
    (
        r"крахмал|целлюлоз|белк|сахароз|глюкоз",
        "Крахмал и целлюлоза гидролизуются до глюкозы. Свободные OH образуют сложные эфиры. Гидролиз сахарозы даёт глюкозу и фруктозу. Белки гидролизуются до аминокислот.",
    ),
    (
        r"органич|амин|алкен|алки[нл]|спирт|окислен|превращени",
        "Первичный спирт окисляется до альдегида, затем кислоты, вторичный — до кетона. Щёлочь в воде замещает галоген на OH, в спирте способствует отщеплению. Восстановление нитрогруппы даёт первичный амин.",
    ),
    (
        r"соединени[яе]|замещения|разложени[яе]|обмена",
        "Соединение даёт единственный продукт, разложение идёт из одного вещества. Замещение связывает простое и сложное вещество, обмен идёт между сложными веществами.",
    ),
    (
        r"полимер|мономер",
        "При полимеризации алкена кратная связь раскрывается, заместители сохраняются. Поликонденсация сопровождается отщеплением малой молекулы.",
    ),
]


def normalize(q):
    def fix(m):
        return m[0].translate(str.maketrans("АВСЕНКМОРТХаеос", "ABCEHKMOPTXaeoc"))

    return re.sub(r"(?=[A-Za-zАВСЕНКМОРТХаеос0-9]*[A-Za-z0-9])[A-Za-zАВСЕНКМОРТХаеос0-9]+", fix, q)


def lookup(q):
    """Retrieve facts for all recognized terms, without ranking answer candidates."""
    q = normalize(q)
    text = " ".join(q.lower().split())
    facts = []

    def add(s):
        if s not in facts:
            facts.append(s)

    for pattern, rule in RULES:
        if re.search(pattern, text):
            add(rule)
            if len(facts) == 2:
                break
    names = set(re.findall(r"(?<!\w)[а-яё\d]+(?:[-,][а-яё\d]+)*(?!\w)", text))
    for k in sorted(names & MOLECULES.keys()):
        formula, group = MOLECULES[k]
        add(f"{k} {formula} ({group})")
    symbols = set(re.findall(r"(?:\d\)|[АБВГ]\))\s*([A-Z][a-z]?)(?=\s|[.,]|$)", q))
    if len(symbols & ATOMS.keys()) >= 3:
        fields = ["период", "группа"]
        for pattern, name in [
            ("электроотриц", "ЭО"),
            ("степен", "типичные степени"),
            (r"s-эл", "s"),
            (r"p-эл", "p"),
            ("внешн", "внешних"),
            ("неспарен", "неспаренных"),
            ("неспарен.*внешн|внешн.*неспарен", "неспаренных снаружи"),
        ]:
            if re.search(pattern, text):
                fields.append(name)
        add("Элемент, " + ", ".join(fields))
        for x in sorted(symbols & ATOMS.keys()):
            add(x + " " + " ".join(str(ATOMS[x][k]) for k in fields))
    else:
        formulas = set(re.findall(r"(?<!\w)(?:\([A-Z][A-Za-z0-9]*\)\d*|[A-Z][a-z]?\d*)+(?!\w)", q))
        if "решётк" in text or "решетк" in text or "связь" in text:
            table = SOLID
        elif "ph" in text or "характер среды" in text:
            table = {f: list(ACIDITY)[k] for f, k in MEDIUM.items()}
        else:
            table = INORG
        for f in sorted(formulas & table.keys()):
            add(f + " " + table[f])
    return "\n".join(facts)[:850]
