# СПбГУ · Потеря захвата UR3, вариант 24

| Требование | Реализация и результаты |
|---|---|
| Источник, разбиения, пропуски | data/README.md, results/splits.csv, audit.csv |
| Контроль синусом и случайными ответами | results/controls.csv |
| Цикл обучения, остановка, нормы и подбор | src/network.py, results/history.csv, runs.csv, weights/ |
| Пять инициализаций, проверка физического признака | results/runs.csv, selection.json |
| Сравнение с регрессией и бустингом, пороги, перенос | results/metrics.csv, predictions.csv, thresholds.csv |
| Матрицы, кривые, режимы, временные ряды | src/report.py, reports/figures/ |
| Две версии отчёта, сборка и проверка | reports/, README.ru.md, README.en.md, Makefile, src/check.py |
