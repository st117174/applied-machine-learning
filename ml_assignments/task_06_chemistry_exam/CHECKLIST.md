# СПбГУ · ЕГЭ по химии, вариант 25

| Требование | Реализация и результаты |
|---|---|
| Модель, исходная ревизия, лицензии и PDF | config/, src/resources.py, data/README.md |
| Границы теста и оценивание | config/test.csv, src/extract.py, src/grade.py |
| Проверенные примеры и разделение по задачам | data/examples.json, src/examples.py |
| Запросы и фактические ответы на валидации | results/validation.csv, selection.json |
| Дообучение и сравнение | src/language.py, results/adapter.safetensors, history.csv |
| Ответы по номерам, баллы, повторы на новых вопросах | results/answers.csv, scores.csv, new.csv, src/solve.py |
| Две версии отчёта, сборка и проверка | reports/, README.ru.md, README.en.md, Makefile, src/check.py |

## Дополнительная проверка

- Диагностика первоначальных ошибок — исходные ответы и результаты первой серии, таблица причин потерь.
- Расширенный корпус и разделение по группам заданий — src/corpus.py и data/chemistry.json. Генерация по тексту и дообучение в заключительном блоке — src/decoder.py и src/extension.py.
- Сохранённая поправка, обучение и выбор режима — results/chemistry.safetensors, results/chemistry_history.csv, results/chemistry_validation.csv и results/chemistry_selection.json.
- Сравнение по тем же PDF и отдельная проверка — results/chemistry_answers.csv, results/chemistry_scores.csv, src/verify_extension.py. Команды для новых условий и PDF приведены в README.

- Итоги для первых альтернатив и разных текстов — results/chemistry_comparison.csv. Проверка сходства последовательностей слов — results/chemistry_overlap.csv. Дополнительный опыт с перестановками — results/isolated_validation.csv. Сверка с оригинальными документами выполняется командой python src/verify_extension.py --papers.

## Обучение решениям

- [x] Состав теста, исключения и правила зафиксированы в [протоколе](PROTOCOL.md) и трёх таблицах [config](config). В шести полных PDF ФИПИ и двух авторских пробниках проверены 255 условий. Ранее рассмотренные демоверсии выделены отдельно.
- [x] Источники описаны в [data/README.md](data/README.md). Корпус получен программой [practice.py](src/practice.py). Состав выборок, перестановки вариантов и печатные ключи проверяет [study_check.py](src/study_check.py).
- [x] [Обучение](src/study_train.py) включает режим --pilot на 12 задачах. В [журнале](results/block_history.csv) зафиксированы три эпохи, время, устройство и число параметров. Сопоставлены [12 сочетаний](results/block_validation.csv), [способы заполнения таблиц](results/block_rows.csv) и [выбор по форматам](results/block_formats.csv). Сохранены [настройки](results/block_selection.json) и [веса](results/worked.safetensors).
- [x] [Программа генерации](src/study_exam.py) записала [510 ответов](results/block_outputs.csv). [Оценивание](src/study_score.py) даёт [баллы по заданиям](results/block_answers.csv), [по документам](results/block_scores.csv) и [без повторов](results/block_comparison.csv). Отдельно проверены [допустимые записи и случайный выбор](results/block_control.csv).
- [x] В [отчёте](reports/report_ru.pdf) приведены анализ ошибок, команды для [полного PDF](src/solve.py) и ответы на [три вопроса](results/block_new.csv). Команда `make replay` сверяет 71 запись. Команда `python src/study_check.py --papers` проверяет печатные ключи, запросы, форматы и вычисление внутренних состояний на четырёх упражнениях.
- [x] Русская и английская версии отчёта, README и подписи к рисункам согласованы с таблицами. Команда `make check` проверяет сохранённые данные, `make reports` пересобирает оба PDF. Для проверки ZIP эти команды выполняются в отдельном каталоге после распаковки.
