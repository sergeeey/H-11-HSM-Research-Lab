# Индекс архива программы SCIENCE DISCOVERY

Пути относительны к корню проекта `E:\РАБОИЕ ПРОЕКТЫ👌\H-11 HSM Research Lab`. Хэши — в `SHA256SUMS_all_files.txt`.

## A. Итоговые документы (2026-12-06 — 2026-12-07)

| Компонент | Путь | Роль | Статус |
|---|---|---|---|
| Научный отчёт, версия 2 | `SCIENCE_DISCOVERY_FINAL_2026-12-06\01_scientific_report_v2_FINAL.md` | итоговый отчёт | **актуальный** |
| Научный отчёт, версия 1 | `SCIENCE_DISCOVERY_FINAL_2026-12-06\01_scientific_report.md` | история, с баннером | заменён |
| Практический протокол, версия 2 | `SCIENCE_DISCOVERY_FINAL_2026-12-06\02_practical_protocol_v2_FINAL.md` | протокол будущих исследований | **актуальный** |
| Практический протокол, версия 1 | `SCIENCE_DISCOVERY_FINAL_2026-12-06\02_practical_protocol.md` | история | заменён |
| Контекст для новой сессии | `SCIENCE_DISCOVERY_FINAL_2026-12-06\09_FINAL_context_for_new_session.md` | самодостаточный контекст | **актуальный** |
| Контекст, версия 1 | `SCIENCE_DISCOVERY_FINAL_2026-12-06\03_intellectual_context.md` | история | заменён |
| Реестр ошибок E1–E42 | `SCIENCE_DISCOVERY_FINAL_2026-12-06\04_error_and_limitation_register.md` | ошибки, ограничения, статусы | обновлён 2026-12-07 |
| Предложения по правилам (не внедрены) | `SCIENCE_DISCOVERY_FINAL_2026-12-06\06_proposed_instruction_changes.md` | превью для владельца | не внедрено |
| Манифест (версии 1 и 2) | `SCIENCE_DISCOVERY_FINAL_2026-12-06\05_MANIFEST.md` | хэши, история | обновлён |

## B. Проверки и скрипты

| Компонент | Путь | Что делает |
|---|---|---|
| Проверка построений T4v3 | `SCIENCE_DISCOVERY_FINAL_2026-12-06\verification\verify_t4v3_sets.py` | 12/12 построений верны |
| Проверка оракула T5-R1 | `SCIENCE_DISCOVERY_FINAL_2026-12-06\verification\t5r1_check.py` | обязательства SHA-256, воспроизведение значений |
| Мощность, MDE, точные тесты | `SCIENCE_DISCOVERY_FINAL_2026-12-06\verification\power_and_fisher.py` | все числа §5 отчёта v2 |
| Выводы проверок | `SCIENCE_DISCOVERY_FINAL_2026-12-06\verification\*_output.txt` | сохранённые результаты |
| Первичные тексты T5-R1 | `SCIENCE_DISCOVERY_FINAL_2026-12-06\primary\T5R1_agent_final_reports.md` | тексты финальных отчётов из уведомлений |

## C. Пилот (2026-12-05)

| Компонент | Путь |
|---|---|
| Результаты | `METHOD_EXPERIMENT_2026-12-05\RESULTS_scoring.md` |
| Генератор | `METHOD_EXPERIMENT_2026-12-05\make_tasks.py` |
| Соответствие архитектур и меток | `METHOD_EXPERIMENT_2026-12-05\key\arm_mapping.txt` |
| Ключ (внутри проекта, см. KEYS_INDEX.md) | `METHOD_EXPERIMENT_2026-12-05\key\answer_key.json` |
| Отчёты агентов (6) | `METHOD_EXPERIMENT_2026-12-05\outputs\X{1,2,3}_rep{1,2}\` |

## D. v2 и v2.1 (2026-12-05 — 2026-12-06)

| Компонент | Путь |
|---|---|
| Протоколы | `METHOD_EXPERIMENT_v2_2026-12-05\PROTOCOL_v2.md`, `PROTOCOL_v2.1.md` |
| Результаты | `RESULTS_v2.md`, `RESULTS_v2.1.md` (баннер E6) |
| Исправления | `ERRATA_v2.md` (E1), `ERRATA_v2.1.md` (E6) |
| Генераторы | `make_tasks_v2.py`, `analysis_v21\make_tasks_v21.py` |
| Калибровка и скан | `analysis_v21\calibrate_T2_v21.py` (до R1), `calibrate_T2_v21_R1.py`, `calibrate_T2c_R1.py`, `scan_T2c.py` |
| Выводы калибровки | `analysis_v21\calibration_v21.txt` (до R1), `calibration_v21_R1.txt`, `calibration_T2c_R1.txt` |
| Промпты v2 | `prompts_v2\` (F, GF, N) |
| Отчёты агентов | `outputs_v2\` (36 прогонов), `outputs_v21\` (12 прогонов) |
| Данные (публичные) | `data_public_v2\`, `data_public_v21\` |
| Ключи (ограниченная зона) | v2: `SCIENCE_DISCOVERY_FINAL_2026-12-06\07_reproducible_archive\restricted_keys\v2\answer_key_v2.json`; v2.1: `SCIENCE_DISCOVERY_FINAL_2026-12-06\07_reproducible_archive\restricted_keys\v21\answer_key_v21.json` (перенесены из scratchpad 2026-12-07; см. KEYS_INDEX.md и `restricted_keys\README_RESTRICTED.md`) |

## E. v3 и T5-R1 (2026-12-06)

| Компонент | Путь |
|---|---|
| Протокол основной серии | `METHOD_EXPERIMENT_v3_2026-12-06\PROTOCOL_v3.md` |
| Протокол T5-R1 | `METHOD_EXPERIMENT_v3_2026-12-06\PROTOCOL_v3_T5R1.md` |
| Результаты | `METHOD_EXPERIMENT_v3_2026-12-06\RESULTS_v3.md` (§4a — T5-R1, §5 — отклонения) |
| Генератор | `METHOD_EXPERIMENT_v3_2026-12-06\analysis_v3\make_tasks_v3.py` (SEED 20261212) |
| Оракул | `METHOD_EXPERIMENT_v3_2026-12-06\data_public_v3\T5\oracle.py` (первая серия; INVALID) |
| Промпты v3 | `METHOD_EXPERIMENT_v3_2026-12-06\prompts_v3\` (F, GF, I, N) |
| Отчёты агентов | `METHOD_EXPERIMENT_v3_2026-12-06\outputs_v3\` (T2c 12, T4v3 12, T5 первая серия 8) |
| T5-R1 отчёты агентов | `SCIENCE_DISCOVERY_FINAL_2026-12-06\primary\` (отчётов в outputs_v3 нет) |
| Ключи (ограниченная зона) | `SCIENCE_DISCOVERY_FINAL_2026-12-06\07_reproducible_archive\restricted_keys\v3\answer_key_v3.json` (перенесён из scratchpad 2026-12-07; см. KEYS_INDEX.md) |

## F. Аудит

| Компонент | Путь |
|---|---|
| Аудит смещения методологии | `METHOD_BIAS_AUDIT_2026-12-05.md` (корень проекта) |

## G. Не включено

- Файлы W3, HSM, A5 — вне программы.
- Глобальные правила и Skills (`C:\Users\serge\.claude\`) — вне проекта, не изменялись.
- Копии любых файлов — не создавались (no-backup).
