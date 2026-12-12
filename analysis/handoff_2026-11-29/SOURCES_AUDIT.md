# Handoff sources 2026-11-29: acquisition and structural audit (no outcome analysis yet)

Разрешение пользователя: «Разрешаю» на загрузку источников из Research Handoff Queue (Renes, Stroebl, Cully/Cicoira).
Данные: `data/handoff_2026-11-29/` (исходные файлы не изменялись).

| Источник | Файл | Байт | MD5 (вычислен) | Сверка | Структура |
|---|---|---|---|---|---|
| Renes, SND 2024-297 (HRR-E01) | renes/functional_dataset.xlsx | 41 376 | f7a6d4a4ea7159b50e6b477b33c42a47 | размер совпадает с атласом (40,41 KiB); MD5 в атласе не записан | 2 листа: Experiment_1 (349×7, дни 0–…, температурные обработки, bacterial abundance, carbon product, β-glucosidase, cbh) и Experiment_2 (121×8, день 28–…, pH treatment) |
| Cully, Nature 2015 (MSO, Ext Data Fig7) | cully/41586_2015_BFnature14422_MOESM62_ESM.csv | 3 332 308 | 9cef5f712da944343ae9ba818bc73ec3 | MD5 в атласе не записан; источник — Springer MOESM62 | 13 212×59, колонки DutyFactorDim1–6, CtrlParam1–36, Expected Performance по этапам. Это данные контроллера/тест-план, а не ряды повреждений; соответствие «физической руке» не подтверждено |
| Cicoira/Kim, Materials Horizons 2026 (MSO) | cicoira/Dataset_Cicoira_Materials_Horizons_2026.zip | 6 763 468 | 39a8115f6f7723063f7df0f9855e1219 | совпадает с атласом (6,8 MB, MD5 39a8…) | Zenodo 19609901. Fig 2–6 (txt и png), видео, README; механика, электрика, самовосстановление |
| Stroebl/TUM (SDHP-E01 / SDHP-01) | stroebl/experiments_meta.csv | 30 658 | 7deee52e04e011e8eb4b5bcbdd239e17 | совпадает с figshare supplied MD5 | 279×19; типы k (календарь, 84+24+24 строк) и z (циклические, stage 0.44–2); figshare 25975315 содержит ~50+ zip-файлов TP_*, 7–78 МБ каждый, полный архив не скачивался |

## Что не сделано
- Анализ ни одного из четырёх источников не выполнен. Заявленный протокол (HRR-E01, MSO-01, SDHP-01) требует отдельного frozen-критерия до просмотра исходов; его в этом проходе не писали.
- Renes: прямой URL архива (`api.researchdata.se/.../file/zip`) ответил 404; скачан только `functional_dataset.xlsx`. Сопоставление родительских и дочерних линий (11 родителей, 22 дочерних) по листам не проверено.
- Stroebl: для SDHP-01 нужны конкретные ET/AT-файлы календарного старения (тип k), соответствие ID ячеек и zip-файлов TP_* через experiments_meta.csv. Выбор файлов и загрузка ещё не выполнены: полный архив не загружался намеренно.
- Cully: MOESM62 — таблица управления, соответствие физическому эксперименту не подтверждено.
- Cicoira: данные по Fig 3–6 на месте; сопоставление с frozen-порогами MSO-01 не выполнено.
