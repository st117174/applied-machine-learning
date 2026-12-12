# Saint Petersburg State University (SPbU) · Short answers on Russian chemistry exam papers

Machine Learning in Mechanics. Assignment 6, variant 25. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

[Russian report](reports/report_ru.pdf) · [English report](reports/report_en.pdf) · [Assignment](https://ckpeiika.github.io/pages/ml-assignments.html#problem6-variant-25)

## Results

Across eight papers the base Bonsai 2 2B model earned 19 of 325 raw marks. Fine-tuning on worked solutions increased this to 28. The models answered 6 and 14 of 255 items correctly, respectively. The adapted model earned partial credit on 11 more items. Removing repeats left it with 23 of 251 marks and 11 correct answers out of 194. Neither model solved a whole paper.

In the third study both models scored 4 of 85 on the 2026 and 2027 demonstration papers. The adapter produced two full and two partial solutions. The second study earned 6 marks on these papers. On the two practice papers both models earned 5 of 72. The gain came from the other official papers. Neither model solved any of the 30 numerical exam questions.

The evaluation covers every short answer in part one that can be obtained from text, formulae and tables. Six demonstration papers from the Federal Institute for Educational Measurement (FIPI) from 2022 to 2027 provide 199 eligible items. Two practice papers by O. A. Kelchevskaya add another 56. Item 16 requires a structural drawing in 2025 and 2026. The assignment excludes extended responses 29–34. Totals across printed alternatives do not represent a single exam grade. The [paper-level results](results/block_scores.csv) also count the first alternative only. The [group comparison](results/block_comparison.csv) examines the effect of repeated questions.

## Running the project

The experiments used macOS on Apple Silicon with Metal, MLX 0.32.0 and Python 3.12.14. The first two studies ran on an Apple M2 and the third on an Apple M3. Install curl and Make, plus Tectonic 0.17.0 for the reports. Run the following in the assignment directory.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make check PYTHON=python
make reports PYTHON=python
```

The first Make target checks the saved results without downloading weights or papers. The second builds both reports from the same data. Tectonic may fetch its TeX bundle on the first run. The root report.pdf is a copy of the Russian report.

```sh
python src/solve.py --new
python src/solve.py --pdf exam.pdf
python src/solve.py --pdf exam.pdf --base
make papers PYTHON=python
python src/study_check.py --papers
make replay PYTHON=python
```

Replace exam.pdf with a complete text-layer PDF. The parser was checked against two layouts across the eight documents. Scans are unsupported. Automatic identification of items that require a diagram is limited to the known exclusions. Output contains one JSON record per item with its code and raw answer. The suffixes a, b and c identify alternatives. The --new flag reproduces [three additional responses](results/block_new.csv). The --base flag disables the adapter. The `make papers` target regenerates and scores all eight answer sheets without training. The command `python src/study_check.py --papers` checks extracted text, prompts and keys against the originals and compares two ways of computing hidden states. The `make replay` target reloads the weights and checks 71 predictions, including 15 responses to three examples across all studies and 28 answers per model on K1.

## Training and reproducibility

```sh
make study PYTHON=python
make reproduce PYTHON=python
```

These are alternative entry points. The first trains and evaluates the third study alone. The second runs all three studies, checks the results and builds the reports. Use `make score PYTHON=python` to rescore the saved answers. For a small trial run, `python src/study_train.py --pilot` uses 12 training exercises and a separate cache. The first call to the model downloads about 1.2 GB of weights. CHEM_CACHE selects the directory for model files, original documents and intermediate activations. It defaults to ~/.cache/spbu-chemistry. The code checks file hashes for the model and all eight papers. Changing the MLX version or hardware can affect training results.

The language model is Prism ML Ternary Bonsai 2 2B in MLX 2-bit format, revision `1c6cbae21f8c38830ce337972b46fdae7b18eaaa`. The third study trains on a brief worked solution followed by an answer. Its [adapter](results/worked.safetensors) updates ten linear projections across two blocks through low-rank matrices. Validation compares three prompt settings and three training epochs on 54 questions. A separate control tests row-wise choices on matching tasks. The two sets of generated answers are saved before the keys are joined.

- [Exercises and splits](data/practice.json), [sources and licensing](data/README.md), [text overlap](results/block_overlap.csv).
- [Training](results/block_history.csv), [validation](results/block_validation.csv), [matching tasks](results/block_rows.csv), [selected settings](results/block_selection.json), [sample of training questions](results/block_recall.csv).
- [Format-specific prompts](results/block_formats.csv), [effect of a supplied explanation](results/block_diagnostic.csv), [selection by option text](results/block_verbal.csv), [uniform guessing comparison](results/block_control.csv).
- [Original roster](config/test.csv), [additional years](config/additional.csv), [practice papers](config/practice_papers.csv), [repeated items](results/block_repeats.csv).
- [Raw responses](results/block_outputs.csv), [item scores](results/block_answers.csv), [generation times](results/block_time.csv).

## Earlier studies

The --original flag in solve.py loads the [output adapter](results/adapter.safetensors) from the first study. It solved two of 67 questions in full. The --previous flag loads the [second adapter](results/chemistry.safetensors) in the final block for answer generation. It achieved four complete and two partial solutions, worth six of 85 marks. The base model also earned six marks with the same settings. The [first results](results/scores.csv), [second answer sheets](results/chemistry_answers.csv) and [comparison](results/chemistry_comparison.csv) are preserved. Each adapter is applied separately to the same original revision.

[Study protocol](PROTOCOL.md) · [Requirements checklist](CHECKLIST.md) · [Source code](src)
