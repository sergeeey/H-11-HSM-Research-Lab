# Манифест воспроизводимых материалов (SHA-256)

Дата: 2026-12-06. Пути относительны к корню проекта `H-11 HSM Research Lab`. Копии файлов не создавались (политика no-backup): манифест указывает на исходные места и фиксирует хеши.

Хеши получены командой `sha256sum` в момент консолидации. Проверка: `sha256sum -c` по строкам ниже (формат `хеш  путь`).

## A. Итоговые материалы (созданы при консолидации)

```
f3246153b6259a70fc56142ce1999c64dc657783c87c3ef4c04e200d94567e7d  SCIENCE_DISCOVERY_FINAL_2026-12-06/01_scientific_report.md
76015372bb5a6bdf87af18c5648a88fae5b02ff18398eee7d066bc04cdd0c512  SCIENCE_DISCOVERY_FINAL_2026-12-06/02_practical_protocol.md
e1f22bb852bb583c764139aaa4ca8ceb8fed7a0e42dabee2a2554261a08ce13f  SCIENCE_DISCOVERY_FINAL_2026-12-06/03_intellectual_context.md
7f69c00d4682d1deca006ad1685f86e0e74fd0aa3b510faaffcf0e67ae23605d  SCIENCE_DISCOVERY_FINAL_2026-12-06/04_error_and_limitation_register.md
4f54284fa5b75b5338c2bd4b92b77528a7abd44fba184fbd34f14241dc2779a1  SCIENCE_DISCOVERY_FINAL_2026-12-06/primary/T5R1_agent_final_reports.md
4c07f7ba208f7c50694f4f7ab8ee06161330afbececdd909b31f010750ff3b32  SCIENCE_DISCOVERY_FINAL_2026-12-06/verification/t4v3_check_output.txt
993c68e3187dc060045729c2e15e2b429a3cc9880facb34e85289c4065bb9d68  SCIENCE_DISCOVERY_FINAL_2026-12-06/verification/t5r1_check.py
2849955c3acff01e3475a08e78a62efc50b2bf199e49bea758a0741b70234d66  SCIENCE_DISCOVERY_FINAL_2026-12-06/verification/t5r1_check_output.txt
8f234dc4718fadb09c519336bdfb0103486855f102f5e9765b858cd8a700c2c1  SCIENCE_DISCOVERY_FINAL_2026-12-06/verification/verify_t4v3_sets.py
```

Примечание: `verify_t4v3_sets.py` был переформатирован на диске во время сессии (ruff-подобное форматирование); хеш выше — текущего состояния. Логика не менялась.

## B. Пилот (METHOD_EXPERIMENT_2026-12-05)

```
8220836f3190ab93aedddf258b3241257509dbe6af367a14f2dda30fefab1307  METHOD_EXPERIMENT_2026-12-05/RESULTS_scoring.md
d23b05c7cb1ba1e90d5093b7a5bab15350e7e9523098592dc5c307a9e74b27fb  METHOD_EXPERIMENT_2026-12-05/make_tasks.py
0f9a89d5684cdc4b727a9604d4c302fe3eeab7bce7e28f825b09b626a7329ea2  METHOD_EXPERIMENT_2026-12-05/key/arm_mapping.txt
```

Отчёты агентов: `METHOD_EXPERIMENT_2026-12-05/outputs/X{1,2,3}_rep{1,2}/returned_report.md` (6 файлов; тексты восстановлены лидом, E9). Ключ: `METHOD_EXPERIMENT_2026-12-05/key/answer_key.json` (не хешировался в этой консолидации).

## C. v2 (METHOD_EXPERIMENT_v2_2026-12-05)

```
b9019acef6fe5687933e527ba60975a80a551973c2174a15f54efb0f64f0583e  METHOD_EXPERIMENT_v2_2026-12-05/RESULTS_v2.md
f46474a1d8c34a361138db67295cc6e5209577e3a96341e7e02e573bbd56a0d6  METHOD_EXPERIMENT_v2_2026-12-05/RESULTS_v2.1.md
cbc6793d9f66465bd8629159f8b8e61c5c99007541be1f4f38ae81bfc0085224  METHOD_EXPERIMENT_v2_2026-12-05/ERRATA_v2.md
69d4ec8f0a5879639417c92c310555ee33906ed0a8fbc11970d1eb151d983a5e  METHOD_EXPERIMENT_v2_2026-12-05/PROTOCOL_v2.md
887036db63656b20950e08a56fcd1bc2d1b47d3ea34b75aa9518cf68abb366cd  METHOD_EXPERIMENT_v2_2026-12-05/PROTOCOL_v2.1.md
f63df398616e4149085d8d770b056db7ff94498e99b2c5693f961c0e030c9094  METHOD_EXPERIMENT_v2_2026-12-05/make_tasks_v2.py
c0f12ef6b36aa2aa7eee21cb668bb40fad6bc03509c1420660905dcf9ab73285  METHOD_EXPERIMENT_v2_2026-12-05/analysis_v21/calibrate_T2_v21_R1.py
63d57a40715456a883850d03096480e2ed66be1ea82a4b4a4e5b53d1b797b6ec  METHOD_EXPERIMENT_v2_2026-12-05/analysis_v21/calibrate_T2c_R1.py
d1f5ba850d01100f38a708669c6dc34a17ceabbad19cc34d7a21d34bf53896fe  METHOD_EXPERIMENT_v2_2026-12-05/analysis_v21/calibration_T2c_R1.txt
331361f7355612e730a96c5d2fcf26cd6b024db5cb5fca8e89db24780185b1a0  METHOD_EXPERIMENT_v2_2026-12-05/analysis_v21/calibration_v21_R1.txt
```

Ключи v2 — в `make_tasks_v2.py` и в scratchpad (не в папке проекта). Промпты v2: `prompts_v2/F.txt`, `GF.txt`, `N.txt`.

## D. v3 (METHOD_EXPERIMENT_v3_2026-12-06)

```
d93ef19935b508191d80856cb4094d0bff26071afcd64e5ee74763b2faa07e66  METHOD_EXPERIMENT_v3_2026-12-06/PROTOCOL_v3.md
73994095eb7645f3bd222c921198100a89fe605905b9b66fb34a93cf8618e257  METHOD_EXPERIMENT_v3_2026-12-06/PROTOCOL_v3_T5R1.md
00d6cc688852a51b6712e8d03cfd0160d44e71cedaf4f2bc913e03bed56ecd61  METHOD_EXPERIMENT_v3_2026-12-06/RESULTS_v3.md
112cad5cf26e216e6265d23130eecd428972d32334e4301345e328705676135d  METHOD_EXPERIMENT_v3_2026-12-06/analysis_v3/make_tasks_v3.py
11bd513de529ee74698e96b6072dd163efb09f1edba0ed5dc2f455c64f31ea02  METHOD_EXPERIMENT_v3_2026-12-06/data_public_v3/T5/oracle.py
df9654ea32a6d2b6c95bac7b32d57dbacfdee65ebdd8b28fdcb77483b48dded9  METHOD_EXPERIMENT_v3_2026-12-06/prompts_v3/F.txt
de3b16fb06571ca6904883d4c1b51f193faabad97448b25968fdaec5f61d1d32  METHOD_EXPERIMENT_v3_2026-12-06/prompts_v3/GF.txt
b62a158cae45ce3e729dc3da8275de2df87199b4e6edde973a0207cf3d76b0aa  METHOD_EXPERIMENT_v3_2026-12-06/prompts_v3/I.txt
6e1c0e1cf79cab7b14ef50703d092cb0f006d2d62fd5dcd53ce7c7a7545904af  METHOD_EXPERIMENT_v3_2026-12-06/prompts_v3/N.txt
```

Отчёты агентов: `METHOD_EXPERIMENT_v3_2026-12-06/outputs_v3/T2c_*`, `T4v3_*` (по 12 прогонов), `T5_*` (первая серия, INVALID; 8 прогонов).

**T5-R1 отчёты:** в папке `outputs_v3` отдельных файлов нет (только первая серия). Тексты финальных отчётов T5-R1 — `SCIENCE_DISCOVERY_FINAL_2026-12-06/primary/T5R1_agent_final_reports.md`. I r2 — только сводка (E21).

**Ключи (не в папке проекта):** `scratchpad\key_v3\answer_key_v3.json` — T2c, T4v3, T5 первой серии (E24). Экземпляры T5-R1 раскрыты в `RESULTS_v3.md` §4a и в первичных текстах; SHA-256 обязательств проверяется `verification/t5r1_check.py`.

## E. Аудит (корень проекта)

```
374ff5d84c08f3b240407e6626434961e1023fcda749f198f79c84437dba713d  METHOD_BIAS_AUDIT_2026-12-05.md
```

Скрипт подсчёта аудита: `scratchpad\audit_counts.py` (вне проекта; не хешировался).

## F. Что не включено и почему

- Выходные файлы фоновых агентов T5-R1 (пусты, 0 байт).
- Файлы W3, HSM, A5 — не относятся к программе и не изменялись.
- Zenodo — ничего не публиковалось.
- Резервные копии — не создавались (политика no-backup).

## G. Воспроизведение проверок

```
python -I SCIENCE_DISCOVERY_FINAL_2026-12-06/verification/verify_t4v3_sets.py METHOD_EXPERIMENT_v3_2026-12-06/outputs_v3
python -I SCIENCE_DISCOVERY_FINAL_2026-12-06/verification/t5r1_check.py
```

Оба скрипта читают только локальные данные. `t5r1_check.py` содержит параметры экземпляров T5-R1 (раскрыты после прогона); его нельзя запускать для проверки в процессе прогона, потому что он их публикует.

---

## H. Версия 2 манифеста (2026-12-07)

**Статус версий.** Разделы A–G выше — версия 1 (2026-12-06), сохранены как история. Хэши файлов `01_scientific_report.md`, `02_practical_protocol.md`, `03_intellectual_context.md`, `04_error_and_limitation_register.md` в разделе A **устарели**: эти файлы изменены баннерами и добавлениями 2026-12-07.

**Полный манифест версии 2:** `SCIENCE_DISCOVERY_FINAL_2026-12-06\07_reproducible_archive\SHA256SUMS_all_files.txt` — 171 запись, все файлы программы, включая выводы агентов и калибровки. Проверка из корня проекта:

```
sha256sum -c SCIENCE_DISCOVERY_FINAL_2026-12-06/07_reproducible_archive/SHA256SUMS_all_files.txt
```

Сам манифест версии 2 (`05_MANIFEST.md`) в нём не учитывается, чтобы не было циклической зависимости.

**Новые и изменённые файлы 2026-12-07:**

| Файл | Тип |
|---|---|
| `01_scientific_report_v2_FINAL.md` | новый, актуальный отчёт |
| `01_scientific_report.md` | изменён: баннер (история сохранена) |
| `02_practical_protocol_v2_FINAL.md` | новый, актуальный протокол |
| `02_practical_protocol.md` | изменён: баннер (см. v1) |
| `03_intellectual_context.md` | изменён: баннер (история сохранена) |
| `09_FINAL_context_for_new_session.md` | новый, актуальный контекст |
| `04_error_and_limitation_register.md` | дополнен: E35–E42, статусы E3, E6, E24 обновлены |
| `06_proposed_instruction_changes.md` | новый, предложения (не внедрены) |
| `verification/power_and_fisher.py`, `power_and_fisher_output.txt` | новые |
| `07_reproducible_archive/` | новый: README, ARCHIVE_INDEX, KEYS_INDEX, SHA256SUMS_all_files |
| `08_zenodo_package_DRAFT_NOT_PUBLISHED/` | новый: черновик, не опубликован |
| `METHOD_EXPERIMENT_v2_2026-12-05/ERRATA_v2.1.md` | новый: исправление E6 |
| `METHOD_EXPERIMENT_v2_2026-12-05/RESULTS_v2.1.md` | изменён: баннер E6 (исходный текст сохранён) |

**Контрольные суммы ключей** (сами ключи не копировались, см. `KEYS_INDEX.md`):

| Ключ | SHA-256 |
|---|---|
| `scratchpad\key_v2\answer_key_v2.json` | `af0ae976890e6bcbba175f3191f578d1fe03bd9782f6f5f6e12ace35bf63f7f2` |
| `scratchpad\key_v21\answer_key_v21.json` | `bfa9391ef8553080401bca30288e51c4191c962d342ca3485ce9b8adcb90360e` |
| `scratchpad\key_v3\answer_key_v3.json` | `59294f1661eec465623b4a7168a2d5a188c094cb6e8a15adf86b4ddb9c9c62fe` |
| `METHOD_EXPERIMENT_2026-12-05\key\answer_key.json` | `d9aad3d2f768e1a1e7c033d176c524a5b795c49aa16b30c5a3c47de16b2dbf08` |

**Повторные проверки 2026-12-07 (вывод совпал с сохранённым):** `verify_t4v3_sets.py` (12/12), `t5r1_check.py` (17 значений, SHA-256 обязательств).

---

## I. Версия 2, дополнение (2026-12-07): перемещение ключей

Ключи v2, v2.1, v3 **перемещены** (не скопированы) из `scratchpad\key_v2`, `key_v21`, `key_v3` в `SCIENCE_DISCOVERY_FINAL_2026-12-06\07_reproducible_archive\restricted_keys\v2\`, `v21\`, `v3\` по разрешению владельца. Хэши до и после перемещения совпали с разделом H. Пути в разделе H указывают на прежнее место и теперь исторические. Актуальный индекс — `07_reproducible_archive\KEYS_INDEX.md`; контрольные суммы — `restricted_keys\SHA256SUMS_restricted_keys.txt`. Пилотный ключ `METHOD_EXPERIMENT_2026-12-05\key\answer_key.json` остаётся в проекте.
