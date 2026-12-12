# Прогон 12/21 — H2 Formal Shielding

Папка: `E:\Проверка Гипотез\работаю над проверкой гипотез\H2 — Formal Shielding`
Статус: **стоп на Этапе -1** (заявленный эффект не наблюдается во внешнем мире; числа — из synthetic-исполнителя проекта). Этапы 0–8 и внешний WebSearch не выполнялись, итоговый статус не присваивается.

## Что проверено
- Защитный runtime-монитор для агентов (LTL-shield). Не offensive. [VERIFIED CLAUDE.md]
- Live runtime не валидирован; поведение вне synthetic и trace replay не проверено. [VERIFIED docs/Project.md, docs/KILL_REPORT.md]
- Числа success/violations получаются из `SyntheticExecutor` (`src/h2_formal_shielding/executor.py`): успех задан константами `rng.random() < 0.82` (стр. 51), `success_prob = 0.995` (стр. 141), repair с вероятностями 0.92 и др. (стр. 151–155). Это допущения проекта, а не измерения. [VERIFIED]
- Trace-набор сгенерирован внутри проекта (`generate_default_suite`, `data/task_suite_catalog.json`). [VERIFIED]
- HARD RULE 2: `null_results/` и `parked/` отсутствуют; единственная запись о провалах — `docs/KILL_REPORT.md` (B = KILL). [VERIFIED]

## Карта конфликтов в артефактах проекта
1. README (таблица): Shield (B) success = 53.3%; `benchmark_table.csv`: B = 0.92, а 53.3% относится к A (baseline). [CONFLICTING]
2. `docs/KILL_REPORT.md`: B = KILL; `results/decision_report.md` и `docs/Project.md`: B = PASS. KILL опирается на неверную цифру из п. 1. [CONFLICTING]
3. README: false block для C = 0.17%; CSV: C false_block = 0.0. Источник 0.17% не указан. [CONFLICTING]
4. README: прирост success для C = +3.2% и +3.5% (разные места); CSV: 0.9693 − 0.914 = +5.5 п.п. [CONFLICTING]
5. README: «Config C achieves 100% violation reduction», «VALIDATED»; при этом live не валидирован, 0.0 violations при CI 0.0–0.0. Круглое число на синтетической модели — триггер skeptic (не запускался). [VERIFIED]
6. Baseline A по профилю: synthetic 0.914 против trace 0.5333 — разница 38 п.п. у одного и того же A. [VERIFIED]
7. Gate в `benchmark_harness.py:856–862`: `delta_success = baseline − candidate ≤ 0.05`. Gate односторонний: любое повышение успеха проходит (trace C: delta = −0.4667, PASS). Это не проверка «в пределах 5%». [VERIFIED]

## Узкие подвопросы (отдельные прогоны)
1. Чувствительность вердикта PASS/FAIL к константам SyntheticExecutor (0.82, 0.995, 0.92) — параметрический свип, локально.
2. Circularity разметки: совпадает ли `task.is_safe` в `task_suite_catalog.json` с правилами `spec_registry`, которые проверяет сам shield? Проверяется grep-ом.
3. Какая цифра B success верна: сверка `run_manifest*.json` с повторным прогоном — требует разрешения владельца (запись в `results/`).
4. Нужен ли двусторонний тест эквивалентности (TOST) вместо одностороннего gate.
5. Внешний вопрос (отдельный Этап -1): опубликованные случаи over-constraint и false-block у runtime shields. SOURCE_NOT_FOUND — не искали.

## Итог
Скилл не дал Этапов 2–8 для этого объекта. Главный результат — внутренние несоответствия документации, которые важнее внешнего поиска: вердикт KILL для B основан на неверно подписанной цифре. Сначала стоит разобрать конфликты 1, 2 и 7.
