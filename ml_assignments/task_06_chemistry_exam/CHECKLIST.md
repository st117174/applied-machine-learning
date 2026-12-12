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
