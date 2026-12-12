# СПбГУ · Уравнение Бюргерса, вариант 20

| Требование | Реализация и результаты |
|---|---|
| Публикация и границы сопоставимости | PROTOCOL.md, отчёт |
| Генератор, разбиения и наблюдения | src/fields.py, results/fields.npz |
| Пробное обучение, лимиты и лучшие веса | results/runs.csv, history.csv, weights/ |
| Условная диффузия, свёрточный контроль, отключение маски | src/experiment.py, results/predictions.npz |
| Интерполяция, разброс, невязка и ошибки датчиков | results/errors.csv, src/fields.py |
| Сравнение полей и два разбора ошибок | reports/figures/, раздел анализа ошибок |
| Две версии отчёта, сборка и проверка | reports/, README.ru.md, README.en.md, Makefile, src/check.py |

## Дополнительная проверка

- Решение по датчикам, производная, пилотная серия и обучение поправки — src/extension.py, results/correction_runs.csv, correction_history.csv и weights/.
- Проверка недоступности скрытых узлов, производной и прогнозов из весов — src/verify_extension.py, results/correction_errors.csv, correction_fields.npz.
