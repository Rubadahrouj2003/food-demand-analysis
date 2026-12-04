# AGENTS.md — Sufra Express demand analysis

## Project
Data-analysis consulting project for **Sufra Express**, a ready-meal delivery company that runs a network of
fulfilment centers. Managers order perishable raw materials once a week by gut feeling, which causes both waste
and stock-outs. Marketing uses email promotions, homepage features and price discounts without knowing what works.

**Client questions**
1. How does total demand change week to week?
2. Which categories and meals make most of the demand?
3. Which centers perform best? Does performance differ by center type?
4. Do email promotions and homepage features raise demand? By how much? (statistical test)
5. What is the relationship between discount and demand?
6. Which meals have volatile demand and need more safety stock?

## Data (`data/raw/`, read-only, never committed)
| File | Grain | Key columns |
|---|---|---|
| `train.csv` | one row per week × center × meal (145 weeks) | `week`, `center_id`, `meal_id`, `checkout_price`, `base_price`, `emailer_for_promotion`, `homepage_featured`, `num_orders` |
| `fulfilment_center_info.csv` | one row per center (77) | `center_id`, `city_code`, `region_code`, `center_type`, `op_area` |
| `meal_info.csv` | one row per meal (51) | `meal_id`, `category`, `cuisine` |
| `test.csv` | weeks 146–155, no `num_orders` | used only for the optional forecast |

- `week` is the time axis. `week_start`/`week_end` exist but are not real dates — do not use them.
- A missing (week, center, meal) row means "not offered", **not** zero demand.

## Layout
```
data/raw/            original files (git-ignored)
data/processed/      outputs of the notebooks (git-ignored)
notebooks/           01_data_preparation → 02_analysis → 03_forecasting (run in order)
reports/figures/     PNG charts used in the report
reports/report.md    client report
docs/                cleaning decisions, skill tests, AI usage log
.github/skills/      custom Copilot skills
.github/instructions/ custom Copilot rules
```

## Working rules
- Python 3.11+, pandas, numpy, scipy, matplotlib, scikit-learn. Define `RANDOM_STATE = 4217` in every notebook.
- Never write to `data/raw/`. Save derived data to `data/processed/`.
- For merges and cleaning filters/drops that change the main dataset, print row counts and total `num_orders` before/after; assert lookup merges preserve both. For intentional analysis or time-split subsets, report their sizes and target totals where they inform a result.
- Compare promotions **within the same (center, meal) pair**; never compare different meals with and without promotion.
- Promotions usually come with discounts — control for discount before stating a promotion effect.
- Chart titles state the finding, not the topic. Save charts as PNG in `reports/figures/`.
- Every result number in the report must be printed in a notebook cell. Observational comparisons, including fixed-effect estimates, are associations unless supported by a causal design.
- In client-facing text always call the company **Sufra Express**.
