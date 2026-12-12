# Предлагаемые точечные изменения инструкций (НЕ ВНЕДРЕНЫ)

**Статус:** только предложения. Глобальные правила (`C:\Users\serge\.claude\rules\*.md`), CLAUDE.md и Skills **не изменялись** по указанию владельца. Внедрение — отдельное решение владельца.
**Дата:** 2026-12-07.
**Основание:** H1 (`01_scientific_report_v2_FINAL.md`, §11) — асимметрия текста правил в отношении положительных и отрицательных утверждений. Поведенческий эффект не измерен, поэтому каждое изменение — гипотеза процесса.
**Порядок внедрения:** по `rules/no-backup-copies.md` и `Preview-Before-Write Gate` (memory-protocol.md) — сначала превью, затем явное «да» владельца на каждый файл. Резервные копии не создаются.

Метод: для каждого файла — текущая формулировка (дословно из файла по состоянию на 2026-12-07), предлагаемая формулировка, цель, возможный побочный эффект.

Примечание к аудиту: `METHOD_BIAS_AUDIT_2026-12-05.md`, §6, рекомендует «не менять правила, пока не получены результаты раздела 5». Раздел 5 аудита (сравнительный эксперимент по асимметрии) в программе не выполнялся. Поэтому предложения ниже сделаны без этого эксперимента и остаются предложениями.

---

## Изменение 1. `skeptic-triggers.md` — добавить триггер для отрицательных утверждений

**Текущая формулировка.** Файл содержит пять триггеров (Trigger 1–5). Ни один не упоминает нулевой результат, «не обнаружено» или эквивалентность (проверено поиском 2026-12-07: 0 совпадений в `skeptic-triggers.md`, `doubt-driven-development.md`, `integrity.md`). Триггеры 2 и 3 по формулировке касаются только положительных исходов:

> ### Trigger 2: Unexpected Success
> **Pattern:** Success rate significantly exceeds prior base rate

> ### Trigger 3: Zero Failures
> **Pattern:** "all tests passed", "no bugs found", "no edge cases" across ≥5 independent tests

**Предлагаемая формулировка.** Вставить после Trigger 5 (перед `## Calibration`):

> ### Trigger 6: Negative and Equivalence Claims
> **Pattern:** Any claim that something is absent or not different: "no effect", "not detected", "no difference", "equivalent", "impossible", "cannot be built", "не обнаружено", "эффекта нет", "эквивалентны", "невозможно".
> **Why risky:** a false negative is recorded as a result and then not checked, because the detector or the sample could not have found the effect (MDE not reported).
> **Required check:** report MDE (or minimal detectable difference) for the actual n; run the positive control with the same detector; if equivalence is claimed, state equivalence bounds (TOST) and the MCID they derive from; if impossibility is claimed, show the proof or counting argument.
> **Verdict language:** `REQUIRES-CHECK` → then `[NOT-DETECTED-AT-MDE]` / `[EQUIVALENCE-BOUNDED]` / `[IMPOSSIBILITY-PROVEN]` / `[FALSIFIED]`.

**Цель.** Отрицательные утверждения получают тот же триггер, что и положительные.

**Побочный эффект.** Больше проверок на отрицательные утверждения; в реестре появятся пометки на старых записях.

---

## Изменение 2. `skeptic-triggers.md` — уточнить Trigger 1 примерами обоих знаков

**Текущая формулировка (Trigger 1):**

> **Pattern:** Any statement with ≥90% confidence, "100% SUCCESS", "all X passed", "perfect score"

> **Examples:**
> - "All 10 hypotheses validated"
> - "F1=1.000 across all tests"
> - "100% precision, 100% recall"
> - "Zero failures in 50 tests"

**Предлагаемая формулировка.** Дополнить примерами того же уровня уверенности, но отрицательного знака:

> **Examples (negative sign, same trigger):**
> - "This effect is absent with 99% confidence"
> - "No difference between arms, p = 0.9, certain"
> - "This cannot work" (stated with ≥90% confidence and no proof)

**Цель.** Текст правила знако-нейтрален; примеры сейчас все положительные. Изменение делает знак явно нерелевантным.

**Побочный эффект.** Нет известного; примеры — не новые условия.

---

## Изменение 3. `doubt-driven-development.md` — добавить Trigger 6 (симметрия с Trigger 4–5)

**Текущая формулировка.** Триггеры 1–3 (архитектурные решения, дизайн гипотез, высокий риск) знако-нейтральны. Триггеры 4 и 5 — позитивные по примерам:

> ### Trigger 4: "I'm 95% Sure" Claims
> ...
> - "This will definitely work"
> - "No way this breaks production"

> ### Trigger 5: Zero Failures in Validation
> ...
> - "10/10 test scenarios passed"

**Предлагаемая формулировка.** Вставить после Trigger 5 (перед `## Adversarial Review Protocol`):

> ### Trigger 6: Null, Equivalence or Impossibility Claims
> **Pattern:** A design, experiment or argument concludes that an effect is absent, two options are equivalent, or a construction is impossible.
> **Examples:**
> - "Architecture A is no better than B (no significant difference)"
> - "The signal is undetectable at this sample size"
> - "This construction cannot exist"
> **Action:** Invoke skeptic BEFORE recording the conclusion. The skeptic must state the minimal detectable effect, the positive control result, or the counting argument. Without these, the conclusion is recorded as `[NOT-DETERMINED]`, not as a result.

**Цель.** Отрицательные выводы проходят тот же вход в процесс, что и положительные (Trigger 4–5).

**Побочный эффект.** Скептик будет вызываться на отрицательных выводах; это удлиняет review.

---

## Изменение 4. `integrity.md` — строка в «Red Flags → STOP and verify»

**Текущая формулировка.** Раздел «Red Flags → STOP and verify» содержит:

> - "Always/Never" → add nuance
> - "Best practice" without a source → explain WHY

**Предлагаемая формулировка.** Добавить строку:

> - "No effect" / "equivalent" / "impossible" / "не обнаружено" → report MDE (or equivalence bounds, or proof) for this n before writing the conclusion

**Цель.** Тот же сигнал, что для «Always/Never», но для отрицательных утверждений.

**Побочный эффект.** Нет известного.

---

## Что не предлагается

- Изменение `skeptic-triggers` 1–5 или DDD 1–5 по существу (кроме примеров в изменении 2): их пороги и эвристики не калибровались (`skeptic-triggers.md`, раздел «Calibration»), и программа их не проверяла.
- Изменение `audit-verification-gate`: правило уже проверяет находки независимо от знака.
- Изменение `estimand-ops` (MDE-правило): оно уже требует обоснования отрицательных выводов.
- Изменение Skills (`boyko-negative-space-miner`, `skeptic` и др.): не требуется для H1.

---

## Порядок проверки (не выполнено)

1. Превью каждого изменения владельцу (`Preview-Before-Write Gate`).
2. Если владелец одобряет — внедрение по одному файлу с записью в `04_error_and_limitation_register.md`.
3. Проверка эффекта: сравнить число отрицательных выводов с MDE-пометкой до и после изменения на одном наборе записей. Это новый эксперимент и **не запускается** в этой программе.
