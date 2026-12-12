# Saint Petersburg State University (SPbU) · Short answers on Russian chemistry exam papers

Machine Learning in Mechanics. Assignment 6, variant 25. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

The study compares the original Bonsai 2 2B with the same model after adapting its output on 96 practice exercises. Numeric outputs rose from six to 47 across 67 inputs. Including all printed alternatives, raw marks increased from zero to one out of 42 for 2026 and from zero to one out of 43 for 2027. With first alternatives only the adapted scores are 1/35 and 0/36. Scores cover eligible short answers only.

[Russian report](reports/report_ru.pdf) · [English report](reports/report_en.pdf) · [Assignment](https://ckpeiika.github.io/pages/ml-assignments.html#problem6-variant-25)

## Reproducing the study

The full run was tested on an Apple M2 with macOS and Python 3.12.14. It requires Apple Silicon with Metal, curl, Make and Tectonic 0.17.0. The first run downloads two official FIPI papers, the TeX bundle and a model checkpoint of about 1.2 GB. CHEM_CACHE selects the download directory and defaults to ~/.cache/spbu-chemistry. Other platforms require a compatible MLX implementation. Run the following in the assignment directory.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce PYTHON=python
```

Run `make check PYTHON=python` to check the saved results. Run `make reports PYTHON=python` to rebuild both reports without training. The top-level `report.pdf` is a copy of the Russian report.

## Generation with the stored adapter

```sh
python src/solve.py --new
python src/solve.py --pdf exam.pdf
python src/solve.py --pdf exam.pdf --base
python src/check.py --papers
```

Replace exam.pdf with the path to a full text-layer PDF in the FIPI layout. The parser was tested on the 2026 and 2027 documents and does not support scans. Output contains one JSON record per item. Suffixes a, b and c denote printed alternatives. The --new option asks three additional questions from data/examples.json. The last command checks all keys against the official PDFs and verifies the hashes of the extracted questions.

See [data sources and licensing](data/README.md). The MLX 2-bit release of Prism ML Ternary Bonsai 2 2B is pinned to 1c6cbae21f8c38830ce337972b46fdae7b18eaaa. The trained output matrices are in results/adapter.safetensors. See config/test.csv for the roster and grading rules, results/answers.csv for paired outputs and results/scores.csv for marks. Validation in results/validation.csv determines the settings saved in results/selection.json. Training times and losses appear in results/history.csv.

[Study protocol](PROTOCOL.md) · [Requirements checklist](CHECKLIST.md) · [Results](results) · [Source code](src)
