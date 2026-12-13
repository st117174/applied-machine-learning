# СПбГУ · Задание 4, вариант 24. Соответствие требованиям

[Общие требования](https://ckpeiika.github.io/pages/ml-assignments.html#task-4-conditions) · [Вариант 24](https://ckpeiika.github.io/pages/ml-assignments.html#problem4-variant-24) · [Правила сдачи](https://ckpeiika.github.io/pages/ml-assignments.html) · [Русский отчёт](report_ru.pdf) · [English report](report_en.pdf)

Нумерация страниц, рисунков и таблиц одинакова в двух версиях. Пути результатов в таблице отсчитываются от `results/`.

| Требование | Отчёт | Код и свидетельство |
|---|---|---|
| Обнаружение состояния в тот же момент, 19 разрешённых сигналов, единицы, пропуски и дубликаты | Введение, § 1.1 | `data/README.md`, `src/core.py`, `audit.json`, `fields.csv` |
| Целые циклы, оба класса, отдельные обучение, ранняя остановка, оценка и калибровка | §§ 1.2, 2.2, 4.4, табл. 1 | `src/ensemble.py`, `split.csv`, `ensemble/split.csv`, `ensemble/folds.csv` |
| Медианы и стандартизация по обучению внутри Pipeline, исключение времени, номеров и защитной остановки | § 2.1 | `src/core.py`, `src/ensemble.py`, `ensemble/weights/*.pipe` |
| Логистическая регрессия, градиентный бустинг, малые сети, пять инициализаций, параметры, число эпох и время | §§ 2.1–2.2, 4.1, табл. 4, заключение | `ensemble/fits.csv`, `ensemble/freeze.json`, `runtime.json` |
| Прямой и обратный проходы PyTorch, пакеты, обнуление градиента, обновление весов, ранняя остановка с восстановлением | §§ 2.2, 3.4 | `src/core.py`, `ensemble/history.csv.gz`, `ensemble/weights/` |
| Строгий режим, пересмотр исходного лимита, проверка с исключением целых циклов и задержка первой тревоги | Введение, §§ 2.2, 4.4, табл. 2, заключение | [Критерий](OPERATING_POINT.md), `src/operating_point.py`, `src/verify_ensemble.py`, `ensemble/calibration.csv`, `ensemble/cycle_cutoffs.csv` |
| Контроль на круге, перемешивание меток, сравнение с постоянным ответом | § 3.1 | `src/freeze.py`, `src/diagnose.py`, `controls.csv`, `null.csv` |
| Глубина, ширина, число параметров, ReLU и tanh, Adam и SGD, пять шагов обучения, размер пакета, L2, переобучение | §§ 3.2–3.3, табл. 3, рис. 2 | `src/develop.py`, `screen.csv`, `history.csv.gz` |
| Кривые обучения обеих сетей, пять запусков, разброс, остановка, нормы градиентов и весов | § 3.4, рис. 3–4 | `src/training_panels.py`, `src/figures.py` |
| Предметные сигналы с моментами потери, физические признаки против Raw, влияние температуры, веса классов | §§ 1.1, 2.1, 4.1, 4.3, рис. 1 и 9 | `src/search.py`, `ranking.csv`, `ensemble/metrics.csv` |
| Матрицы ошибок, BA, макро-F1, ROC-AUC, ступенчатая PR-AUC, полнота и точность | С. 4, §§ 4.1–4.2, табл. 5, рис. 5–6 | `src/assess.py`, `ensemble/predictions.csv`, `ensemble/metrics.csv` |
| Число ложных тревог при изменении порога, интерполяция и перенос, сопоставимый лимит, оценка по циклам и сериям | §§ 4.2–4.4, рис. 7–9, табл. 6–7 | `src/figures.py`, `src/tables.py`, `ensemble/paired.csv` |
| Сравнение компонентов смеси, трёх лимитов и обновления на 48 общих циклах | §§ 4.1–4.4, заключение | `INTEGRATION.md`, `ensemble/validation.csv`, `ensemble/freeze.json` |
| Разности за один и два шага в пределах непрерывного цикла, обучение по исходным настройкам и парные оценки на I, T и L | § 4.5, табл. 8, заключение | [Протокол](TEMPORAL.md), `src/temporal.py`, `temporal/metrics.csv`, `temporal/calibration.csv`, `temporal/predictions.csv.gz`, `temporal/weights/` |
| Единая команда расчёта, проверка и отдельная сборка, ГОСТ 7.32-2017, два языка, 18 страниц каждый | С. 1–18, [стиль LaTeX](report/spbu.sty) | `run.py`, `requirements.txt`, `report/`, `report.pdf`, `report_ru.pdf`, `report_en.pdf` |

[Проверка воспроизводимости](VERIFICATION.md) · [Инструкции](README.ru.md) · [Контрольные суммы](SHA256SUMS). Сдаваемый архив — `st117174_4.zip`.
