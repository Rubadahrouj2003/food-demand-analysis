---
name: client-report-writer
description: Turn notebook results into a short, plain-language client report or README for Sufra Express (executive summary, answer per question with its chart, recommendations with KPI, limitations). Use when asked to write/update the report, summary, README, findings, recommendations or presentation text.
---

# Skill: client report writer

## When to use
The user wants client-facing text: `reports/report.md`, `README.md`, an executive summary, recommendations, or slide text.
**Do not use** for writing analysis code, cleaning data, or running statistical tests.

## Sources (read before writing)
- Printed outputs of `notebooks/01_data_preparation.ipynb`, `02_analysis.ipynb`, `03_forecasting.ipynb`
- `data/processed/kpis.csv`, `promo_effect.csv`, `fixed_effects_model.csv`, `meal_volatility.csv`, `forecast_backtest.csv`
- `docs/cleaning_decisions.md`, charts in `reports/figures/`
If a number is not in these sources, do **not** invent it — ask or leave a `TODO`.

## Structure
1. **Executive summary — exactly 5 lines.** Line 1 = the most important finding with its number.
2. **The problem** in the client's words (2–3 lines).
3. **Data & quality** — rows, weeks, centers, meals; the main quality issues and what was decided.
4. **One section per client question:** 1–3 sentence answer that starts with the number, then the chart
   (`![](figures/xx.png)`), then a one-line "what this means for you".
5. **Recommendations (≥3)** as a table: Decision | Supporting number | KPI to track.
6. **What the data proves vs. possible explanations.**
7. **Limitations:** no real dates, anonymised cities, observational data (correlation ≠ causation), missing weeks.
8. **How AI was used** (tools + what was checked by hand).

## Style
- Company name: **Sufra Express**. Non-technical reader: short sentences, explain any statistic in plain words.
- Rounded numbers (e.g. "+73%", "825K orders/week") with the notebook source in brackets.
- No "causes / يسبب" unless backed by the controlled estimate; otherwise "associated with / يرتبط بـ".
- Arabic report: right-to-left friendly, numbers in Western digits.

## Final check
- [ ] every number traced to a notebook output  - [ ] every question has a chart  - [ ] 3+ recommendations with KPI
- [ ] limitations section present  - [ ] 5-line summary starts with the top number
