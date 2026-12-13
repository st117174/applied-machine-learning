# СПбГУ · Радиолокационные отклики, вариант 25

| Требование | Реализация и результаты |
|---|---|
| Происхождение, дубликаты, пределы | data/README.md, results/audit.json, splits.csv |
| Спектры, восстановление и нагрузки PCA, диагностика первой пары | results/spectrum.csv, reconstruction.csv, loadings.csv |
| Факторный анализ исходных признаков и устойчивость | results/factors.csv, loadings.csv, stability.csv |
| Три метода, размеры, индексы, расстояния объединения и соседей | results/clusters.csv, distances.csv, assignments.csv |
| Предметные графики и последующая сверка классов | reports/figures/, results/labels.csv, separation.csv |
| Две версии отчёта, сборка и проверка | reports/, README.ru.md, README.en.md, Makefile, src/check.py |

## Дополнительная проверка

- Восстановление пар по остальным каналам, параметры внутренних блоков и внешние ошибки — src/extension.py, results/pair_grid.csv, pair_predictions.csv, pair_metrics.csv.
- Повторная подгонка всех преобразований и сверка сохранённых решений — results/refit_clusters.csv, src/verify_extension.py. Веса двадцати моделей — results/pair_models.joblib.

## Оформление отчётов

- [x] ГОСТ 7.32-2017. В [общем стиле LaTeX](reports/spbu.sty) заданы поля, кегль и интервалы. В [русской](reports/report_ru.pdf) и [английской](reports/report_en.pdf) версиях по 16 страниц. Проверены титульные листы, рефераты, содержание, обозначения, нумерация формул, рисунков и таблиц, ссылки и список источников.
