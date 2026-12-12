# UR3 CobotOps

M. Tyrovolas, K. Aliev, D. Antonelli, C. Stylios. UR3 CobotOps [Dataset]. UCI Machine Learning Repository, 2024. [DOI 10.24432/C5J891](https://doi.org/10.24432/C5J891). [Каталог UCI / Dataset record](https://archive.ics.uci.edu/dataset/963/ur3+cobotops).

[Оригинал ZIP / Unmodified download](https://archive.ics.uci.edu/static/public/963/ur3+cobotops.zip), дата обращения / accessed 2026-12-12. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original ZIP is redistributed unchanged as `ur3.zip`. Derived features, subsets, plots, models and evaluation results were produced in this study. No warranty or endorsement by the dataset creators is implied.

| Объект / File | SHA-256 |
|---|---|
| ur3.zip | `233334eeb5370e594ea621796ca2d693bd4980cc2bb24fa749b1b633a4993c8d` |
| dataset_02052023.xlsx | `f0f10917de9056908a82cec1aa459ddf9da2d2db70d269b128f99241c8796091` |

## Поля / Data dictionary

| Имя в XLSX / Column | Смысл и единицы / Quantity and units | Назначение / Role |
|---|---|---|
| Num | Номер строки / record index | Сверка / audit |
| Timestamp | Момент UTC / UTC timestamp | Аудит, рисунок, границы серий и сессий / audit, plots, run and session boundaries |
| Current_J0 … Current_J5 | Токи приводов / joint currents, A | 6 входов / inputs |
| Temperature_T0, Temperature_J1 … Temperature_J5 | Температуры / temperatures, °C | 6 входов / inputs |
| Speed_J0 … Speed_J5 | Скорости / joint speeds, see caveat below | 6 входов / inputs |
| Tool_current | Ток захвата / gripper current, A | 1 вход / input |
| cycle (с пробелом в конце / trailing space) | Номер цикла / cycle number | Только группы / grouping only |
| Robot_ProtectiveStop | Признак защитной остановки / protective stop flag | Исключён / excluded |
| grip_lost | Наблюдаемая потеря захвата / recorded grip loss, True = 1 | Ответ в этот момент / concurrent response |

Карточка UCI считает 20 признаков вместе с cycle, два ответа и не указывает единиц. В [статье создателей, § 4, табл. 1](https://doi.org/10.1007/978-3-031-63851-0_6) для скоростей указаны °/с, в [документации функции робота](https://www.universal-robots.com/manuals/EN/HTML/SW10_7/Content/prod-scriptmanual/G5/get_actual_joint_speeds.htm) — рад/с. Точное соответствие функции столбцам не установлено. Числа не пересчитывались. В XLSX поле T0 оставлено в исходном написании. Для разбора времени удаляются внешние кавычки, для имён столбцов — краевые пробелы. Исходный файл неизменен.

UCI counts the grouping field among its 20 features and leaves units blank. Table 1 of the original paper gives °/s. The manufacturer documents rad/s for its joint speed function. The mapping to the released file is unclear, so the recorded speed scale is retained. The workbook name T0 is preserved. Only surrounding quotes in timestamps and whitespace in headers are stripped on reading.
