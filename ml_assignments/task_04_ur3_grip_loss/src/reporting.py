"""Typeset bilingual numerical tables and scientific figures from result files."""

import subprocess
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from plot_font import plot_font

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
GEN = ROOT / "reports/generated"
FIG = ROOT / "reports/figures"


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


class Edition:
    def __init__(self, language):
        self.language = language
        self.ru = language == "ru"
        self.values = {}

    def tr(self, russian, english):
        return russian if self.ru else english

    def fmt(self, x, n=3):
        if pd.isna(x):
            return "—"
        text = f"{x:.{n}f}"
        return text.replace(".", "{,}") if self.ru else text

    def rows(self, name, records):
        text = "\n".join(" & ".join(str(v) for v in row) + r" \\" for row in records)
        (GEN / f"{name}_{self.language}.tex").write_text(text + "\n")

    def save(self, fig, name):
        fig.savefig(
            FIG / f"{name}_{self.language}.pdf", metadata={"CreationDate": None, "ModDate": None}
        )
        plt.close(fig)

    def write(self):
        lines = [
            r"\newcommand{" + chr(92) + name + "}{" + str(value) + "}"
            for name, value in self.values.items()
        ]
        (GEN / f"values_{self.language}.tex").write_text("\n".join(lines) + "\n")


def panels(n=2, height=2.7, rows=1, **kwargs):
    return plt.subplots(rows, n, figsize=(6.45, height), layout="constrained", **kwargs)


def build(render):
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "NewCM10-Regular.otf"
        with path.open("wb") as stream:
            subprocess.run(
                ["tectonic", "-X", "bundle", "cat", path.name], stdout=stream, check=True
            )
        path = plot_font(path)
        font_manager.fontManager.addfont(path)
        mpl.rcParams.update(
            {
                "font.family": font_manager.FontProperties(fname=path).get_name(),
                "font.size": 9,
                "mathtext.fontset": "cm",
                "axes.labelsize": 9,
                "axes.titlesize": 10,
                "legend.fontsize": 8,
                "legend.frameon": False,
                "lines.linewidth": 1.25,
                "pdf.fonttype": 42,
                "axes.spines.right": False,
                "axes.spines.top": False,
                "axes.unicode_minus": False,
            }
        )
        for lang in ["ru", "en"]:
            edition = Edition(lang)
            render(edition)
            edition.write()
