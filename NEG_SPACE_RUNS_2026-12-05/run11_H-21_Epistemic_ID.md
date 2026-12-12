# Прогон 11/21 — H-21 Epistemic ID

Папка: `E:\Проверка Гипотез\работаю над проверкой гипотез\H - 21 Epistemic ID`
Статус: **остановка на Этапе -1** (математико-вычислительная конструкция: одношаговая задача со скрытым состоянием, синтетическая проверка идентифицируемости; human data не собраны). Этапы 0–8 и внешний WebSearch не выполнялись, итоговый статус не присваивается.

## Что проверено
- README: «No human data have been collected», «human validation pending», статус «SYNTHETICALLY IDENTIFIABLE». [VERIFIED README.md]
- Единственный внешний эмпирический объект — Nelson et al. (2010), уже разобран проектом как prior art (`docs/nelson_2010_v6_mapping.md`; содержимое агентом не читалось). Карта по нему частично существует. [VERIFIED ссылка в README]
- HARD RULE 2: `null_results/` и `parked/` отсутствуют. Собственный реестр — `docs/protocol_v2_audit/negative_results_registry.json`:
  - N-001: novelty дизайна v6 ослаблена Nelson 2010, Condition 1.
  - N-002: близкая человеческая ячейка 12/22 = 55% предпочтения более высокого information gain; «small N, wide Wilson CI».
- Не читались: `decision_log.json`, `claim_ledger.json`, mapping-документ, preprint. Полнота собственных провалов не проверена.

## Узкие подвопросы (отдельные прогоны, каждый с Этапом -1)
- **Q1 (внутренний гейт):** воспроизводится ли Nelson 2010 Exp. 3 Cond. 1 на сырых данных (EXP-002)? Доступ к данным не проверен: [UNKNOWN]. Это проверка первоисточника, не negative-space.
- **Q2 (настоящий кандидат):** есть ли опубликованные нулевые результаты, где предпочтение людей информационному выигрышу не отслеживает information gain, а объясняется probability gain или наградой? Нужен Этап -1 подтемы, так как prior art уже есть.
- **Q3:** сохраняется ли различение exact-MI и reward-only при варьировании p, q, α_epi? Внутренняя проверка модели, не этим скиллом.
- **Q4:** process-level сигналы (RT, confidence, нейронные меры) — рано.

## Карта конфликтов
- Текст «No human data» против N-002 «12/22»: 12/22 — опубликованная цифра Nelson 2010, а не данные проекта; риск путаницы в тексте. [VERIFIED тексты, INFERRED интерпретация]
- «SYNTHETICALLY IDENTIFIABLE» против «HUMAN VALIDATION PENDING»: идентифицируемость только в симуляции. [VERIFIED]
- Заявка v6 различает «accuracy-based curiosity family» против Nelson Condition 1: перекрытие дизайна не проверено. [UNKNOWN]

## Рекомендация
Сначала закрыть Q1 (EXP-002), затем Q2 отдельным прогоном с Этапом -1 для подтемы «human information-seeking vs information gain».
