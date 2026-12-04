---
applyTo: "reports/**,docs/**,README.md"
description: "Evidence rules for any client-facing text"
---
# Rule: evidence-based reporting

1. **No number without a source.** Every figure in the report must appear in a printed output of a notebook.
   Add the source next to it, e.g. `(02_analysis, Q4)`.
2. **No causal words without a causal design.** A same-center/same-meal comparison or fixed-effects model controls
   some differences but does not by itself prove causation in observational data. Prefer "is associated with" / "يرتبط بـ";
   reserve "causes", "drives", "يسبب" for evidence from a defensible causal design such as a randomized test.
3. **Separate proof from interpretation.** Mark each finding as *what the data shows* or *possible explanation*.
4. **Limitations section is mandatory:** no real dates, anonymised cities, observational data (correlation ≠ causation),
   missing weeks = meal not offered.
5. **Each recommendation** = decision + supporting number + KPI to measure success.
6. Client name is always **Sufra Express**. Plain language for a non-technical reader; explain any statistical term in one line.
