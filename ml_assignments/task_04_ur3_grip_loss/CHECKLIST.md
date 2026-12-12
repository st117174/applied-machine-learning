# Соответствие заданию 4, вариант 24

На 12.12.2026 проверены [общие условия, включая раскрытый раздел](https://ckpeiika.github.io/pages/ml-assignments.html#task-4-conditions), [вариант 24](https://ckpeiika.github.io/pages/ml-assignments.html#problem4-variant-24), [правила сдачи над таблицей](https://ckpeiika.github.io/pages/ml-assignments.html), [материалы курса](https://ckpeiika.github.io/pages/ml2026.html), [ГОСТ 7.32-2017](https://protect.gost.ru/gost/details/7d280e43-7036-4a69-8e6e-d15867028343) и [UCI 963](https://archive.ics.uci.edu/dataset/963/ur3+cobotops). Методические ориентиры — [лекция 1](https://ckpeiika.github.io/lectures/ml2026/lecture_1.pdf) о воспроизводимости, [лекция 3](https://ckpeiika.github.io/lectures/ml2026/lecture_3.pdf) о классификации и [лекция 6](https://ckpeiika.github.io/lectures/ml2026/lecture_6.pdf) об обучении сетей.

Указатели одинаковы для [русского](report_ru.pdf) и [английского](report_en.pdf) отчётов. Файлы кода находятся в `src/`, результаты в `results/`, рисунки и таблицы в `report/generated/ru/` и `report/generated/en/`.

## Обязательные положения курса и варианта

| Выполнено | Отчёт и иллюстрации | Код | Свидетельство |
|---|---|---|---|
| Моментная бинарная классификация, физический смысл и границы интерпретации | Введение, 1.1, заключение | core.dataset, core.FIELDS | data/README.md, fields.csv |
| Все 7409 строк, 19 разрешённых входов, исключены остановка, время, номера и метки | 1.1–1.3 | core.dataset, check.verify_inputs | audit.json, split.csv |
| Целые циклы, в том числе повторные номера, оба класса, отдельные настройка и тест | 2.1, табл. 1 | core.dataset, develop.evaluate | groups.csv, split.csv |
| Медианы и стандартизация внутри обучаемого Pipeline | 2.2 | core.pipeline, check.verify_pipe | weights/*.pipe |
| LR, небольшая MLP, HistGradientBoosting с общей схемой оценки | 2.2, 4.1–4.3, табл. 5–8 | core.fit, search.compare, refine.choose | configs.json, ranking.csv, selection.json |
| Явный цикл PyTorch, mini-batch, backward, шаг оптимизатора, обнуление, сохранение лучшего состояния и ранняя остановка | 2.2, 3.6, рис. 4 | core.network, core.fit, core.retain | fits.csv, history.csv.gz, weights/*.pt |
| Не менее пяти инициализаций каждого финалиста, настройки и длительность | 3.6, 4.1, 5.1, табл. 5, 12 | refine.choose, freeze.prepare | freeze.json, individual.csv, runtime.json |
| Активации ReLU и tanh при одинаковой сети, ширина 8–256, глубина 1–4, параметры и переобучение | 3.2–3.4, табл. 3, рис. 2–3 | develop.screen | screen.csv, fits.csv |
| Один фактор за раз, Adam и SGD, пять логарифмических шагов, три пакета, четыре штрафа L2 | 3.3–3.4, рис. 2–3 | develop.screen, figures.Figures | screen.csv, sensitivity.pdf, paths.pdf |
| Кривые обучения и проверки пяти запусков, разброс, лучшие эпохи и момент остановки | 3.6, рис. 4 | core.fit, figures.Figures.learning | history.csv.gz, learning.pdf |
| Нормы градиентов и матриц по слоям, признаки недообучения и нестабильности | 3.2–3.6, рис. 3–5 | core.fit, figures.Figures.norms | history.csv.gz, norms.pdf |
| Синтетическая зависимость и перестановка ответов, константа | 3.1, табл. 2 | freeze.controls, diagnose.diagnose | controls.csv, null.csv, null_history.csv.gz |
| Физическая гипотеза и обычная сеть на равных условиях | 3.5, 4.1–4.3, табл. 4–8 | core.physics, core.damp, search.compare, freeze.prepare | ranking.csv, metrics.csv, Raw и MLP |
| Раздельные интерполяция и перенос, режим по температуре | 2.1, 4–5, рис. 9–10 | assess.assess, diagnose.diagnose | metrics.csv, shift.csv, transfer.pdf, thermal.pdf |
| Предметный график токов и положительных меток нескольких циклов, единицы и режим | 1.1, 1.3, рис. 1 | figures.traces, figures.Figures.signals | data/ur3.zip, signals.pdf |
| Матрицы, BA, макро-F1, ROC и ROC-AUC, PR и AP, точность, полнота | 2.3, 4.2–4.4, табл. 7–8, рис. 6–7 | assess.indicators, figures.Figures.curves | metrics.csv, roc.pdf, pr.pdf |
| Предметный график PR и ложные тревоги от порога для LR и MLP, включая HGB | 4.4–4.5, рис. 7–8, табл. 9 | freeze.cutpoints, assess.assess, figures.Figures.curves | thresholds.csv, pr.pdf, alarms.pdf |
| Преимущества, отрицательные результаты, причины и ограничения | 4.2–5.3, заключение | assess.bootstrap, diagnose.diagnose | paired.csv, subsets.csv, masking.csv |
| Воспроизводимая сборка, ГОСТ, титул, реферат, содержание, формулы, источники | Оба PDF целиком | run.py, report/ur3.sty, report/common.tex, tables.py, figures.py | report.pdf идентичен report_ru.pdf, отдельный report_en.pdf |

Рекомендации преподавателя по обычному CPU и времени соблюдены. Числа запусков, устройство и измеренное время приведены в § 4.1. GPU, dropout и расписание шага факультативны. Требования для регрессии, многоклассового ответа и обучения сети через partial_fit в данном варианте с PyTorch неприменимы. Норматив FPR не задан.

## Дополнительные требования исследования и проверки

| Выполнено | Отчёт | Код и результат |
|---|---|---|
| Оригинал, авторство, лицензия и SHA-256, контроль качества полей | 1.1–1.2 | data/README.md, core.dataset, audit.json |
| Разделение первоначальных решений, уточнений поиска и диагностики после испытаний | 2–5 | PROTOCOL.md, PROTOCOL.sha256, ADDENDA.md, ADDITIONAL.md |
| Единый порядок выбора на D, фиксация весов и порогов до I и T | 2.1–2.3, 4.1–4.2 | refine.choose, freeze.prepare, freeze.json и freeze.sha256 |
| Два дополнительных состава блоков, взвешивание класса и расширенная линейная модель | 3.5, 4.1–4.2, табл. 4–6 | refine.extend, ranking.csv, dev_predictions.csv.gz |
| Допущение FPR 2%, сопоставление по эмпирической ROC без повторной настройки | 2.3, 4.3–4.5 | assess.indicators, metrics.csv, thresholds.csv |
| Серии до разрыва 2 с, группы с истинными обнаружениями и ложными тревогами | 1.3, 4.5, табл. 10 | core.dataset, assess.indicators, split.csv, metrics.csv |
| Парный бутстреп групп, 2000 повторов, исключение групп, пропуски | 5.1, табл. 11–12 | assess.bootstrap, paired.csv, leave_one_out.csv, subsets.csv |
| Гипотезы о падении полноты, исключение температур, замена групп сигналов | 5.2–5.3, табл. 13 | diagnose.diagnose, shift.csv, masking.csv, NoT в metrics.csv |
| Состояния генераторов и прогнозы по строкам | 2.1, 4.1, 5.1 | core.S, split.csv, configs.json, predictions.csv, members.csv.gz |
| Независимый пересчёт из весов, всех решений и интервалов | 2–5 | check.py, команда python run.py check |
| Обе языковые версии из единых чисел, самостоятельные исходники, проверка страниц | С. 1–25 каждой версии | report/report_ru.tex, report/report_en.tex, report/references.tex, python run.py report |
| Полный повтор в пустой папке без производных файлов | 4.1 | run.py, requirements.txt, README.ru.md, README.en.md |
| Формат сдачи по правилу курса | Титульные листы | st117174_4.zip, каталог ml_assignments/task_04_ur3_grip_loss |

Учебный титульный лист содержит предоставленные реквизиты единственного исполнителя. Грифы утверждения и государственные регистрационные номера не присваивались. Работа не отправлялась преподавателю.
