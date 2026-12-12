# Сводка: boyko-negative-space-miner по всем 21 явлению (2026-12-05)

Порядок — очередь владельца. Все прогоны читали папки только на чтение; файлы проектов, memory и git не менялись. Внешние утверждения в большинстве прогонов — по сниппетам, `[WEAK]`/`[VERIFIED-snippet]`.

| # | Объект | Папка / файл прогона | Статус | Причина / результат |
|---|---|---|---|---|
| 1 | H-10 Galycinacii | run01 | survived weak attack | потолок closely related; H_A — покрытие верификатора |
| 2 | H-13 EpiDecode | run02 | стоп, Этап -1 | математическая аналогия (QEC → эпистаз) |
| 3 | H-14 Forenzic | run03 | стоп, Этап -1 | offensive: обход liveness-детектора; ошибка постановки в очередь |
| 4 | H-20 DNK | run04 | survived weak attack (неполный) | 3 из 9 запросов; rescue-unfalsifiability не пройден |
| 5 | H-7 test dhk | run05 | survived weak attack | потолок; файл составлен по сводке агента, сверить с выводом |
| 6 | H-17 invarianty slona | run06 | стоп, Этап -1 | математическая конструкция (теоремы, контрпримеры) |
| 7 | H-18 prizrak unitarnosti | run07 | стоп, Этап -1 | сравнение механизмов КГ, эмпирики нет |
| 8 | H-19 geometria kalibrovki | run08 | стоп, Этап -1 | атлас схем компактификации |
| 9 | H-15 BILUH | run09 | стоп, Этап -1 | философско-космологическая конструкция; узкий подвопрос предложен |
| 10 | H-16 vse teorii | run10 | стоп, Этап -1 | метафизическая мета-гипотеза; 4 подвопроса предложены |
| 11 | H-21 Epistemic ID | run11 | стоп, Этап -1 | вычислительная конструкция; human data не собраны |
| 12 | H2 Formal Shielding | run12 | стоп, Этап -1 | числа из synthetic-исполнителя; конфликт KILL/PASS в документах |
| 13 | H3 GNN+PH Materials | run13 | survived weak attack | M3 не превосходит M1; CI не бутстрепные; closely related |
| 14 | H4 ArgosArb | run14 | стоп, Этап -1 | торговая система; нужен ответ владельца о типе объекта |
| 15 | H-11 Buckholtz (kSZ) | run15 | survived weak attack | подобъект close-pair kSZ; тест не различает MULTING и H3 |
| 16 | N-7 GeoSpectra | run16 | survived weak attack | порог w50 — гипотеза H-R (первый порядок); closely related |
| 17 | Y-17 100 gipotez | run17 | survived weak attack | TDA-лид над variance/AC1; n = 6 серий; closely related |
| 18 | H-10 information-efficiency-lab | run18 | survived weak attack | кандидат для INBOX; проект приостановлен 2026-11-19 |
| 19 | A-7 Goodfire | run19 | survived weak attack | H16 уже NOT REPLICATED в реестре; вклад — matching по write norm |
| 20 | A-8 teoria igr | run20 | survived weak attack | GAME-01: 1.00 false-challenge; H1 vs H2 в ячейке 8B/enforced |
| 21 | A-9 Neural Echo | run21 | survived weak attack | H1 и H2 не разделены; novelty cannot determine |

**Итог:** 11 объектов дали гипотезы с Этапом 6 (статус не выше `survived weak attack`); 10 остановлены на Этапе -1 или по правилу (включая H-14 offensive и H4 торговая система); novelty везде не выше `closely related`, `/novelty-assessment` не запускался.

**Открытые вопросы владельцу:**
- H4 ArgosArb: исследовательская модель или торговая/исполнительная система?
- H-10 information-efficiency-lab: приостановлен 2026-11-19; разрешить ли записать H1/H2 в `discoveries/INBOX.md`?
- A-8 teoria igr: резервная копия `_backups\A-8_2026-11-04` нарушает `no-backup-copies`; удалить по конкретному списку?
- H-16 и H-11: отдельные подвопросы — запускать ли отдельные прогоны?

**Технические замечания:**
- Инструмент firecrawl в прогоне 17 и 19 помечался защитой как возможная инъекция; агенты не выполняли инструкций из результатов.
- Прогон 20 нашёл резервную копию — не открывался.
