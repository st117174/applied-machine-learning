# Saint Petersburg State University (SPbU) · Short answers on Russian chemistry exam papers

Machine Learning in Mechanics. Assignment 6, variant 25. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

On 67 eligible questions, the original procedure produced two fully correct answers and two raw marks. The revised procedure produced **four complete and two partial solutions for six marks out of 85**. Scores were 5/42 in 2026 and 1/43 in 2027 over all alternatives, or 5/35 and 1/36 for first alternatives. Under the revised procedure the original and adapted weights each earned six marks. The weight update cannot account for the overall gain. All 67 revised outputs followed numeric syntax, yet only four were fully correct.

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

See [data sources and licensing](data/README.md). The MLX 2-bit release of Prism ML Ternary Bonsai 2 2B is pinned to 1c6cbae21f8c38830ce337972b46fdae7b18eaaa. The first experiment stores the trained output matrices in results/adapter.safetensors. See config/test.csv for the roster and grading rules, results/answers.csv for paired outputs and results/scores.csv for marks. Validation in results/validation.csv determines the settings saved in results/selection.json. Training times and losses appear in results/history.csv.

[Study protocol](PROTOCOL.md) · [Requirements checklist](CHECKLIST.md) · [Results](results) · [Source code](src)

## Revised comparison

By default solve.py uses the [last-block update](results/chemistry.safetensors). Add --base for the original weights or --original to reproduce the first procedure. [Numbered responses](results/chemistry_outputs.csv) are saved before the keys are read. The scoring pass produces [item scores](results/chemistry_answers.csv), [totals by year](results/chemistry_scores.csv) and [paired changes](results/chemistry_comparison.csv). See the [332 training and 30 validation exercises](data/chemistry.json), [prompt comparison](results/chemistry_baselines.csv), [row-wise validation](results/chemistry_matching.csv), [training history](results/chemistry_history.csv) and [checkpoint selection](results/chemistry_selection.json).

Run `python src/exam.py` to repeat paired generation from both PDFs without training. Run `python src/comparison.py` to recompute the comparisons and `python src/verify_extension.py --papers` to check the original keys and input hashes. The [text overlap check](results/chemistry_overlap.csv) divides the intersection size of the sets of consecutive four-word sequences by the union size. The maxima of 0.077 for training and 0.026 for validation cannot rule out semantic similarity. The [isolated-row check](results/isolated_validation.csv) uses validation questions only.
