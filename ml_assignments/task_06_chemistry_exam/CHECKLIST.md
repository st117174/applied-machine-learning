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
