---
name: promo-effect-test
description: Measure and statistically test the effect of a promotion (email, homepage feature, any promo) or a discount on weekly orders, comparing the same meal in the same center with and without the promotion. Use when asked "does the promotion/email/homepage/discount increase demand", "by how much", "test the promo effect", or "is the difference significant".
---

# Skill: promotion effect test (paired, same center + same meal)

## When to use
The user asks whether a marketing lever (`emailer_for_promotion`, `homepage_featured`, discount) changes `num_orders`,
how big the effect is, or whether it is statistically significant.
**Do not use** for general EDA, KPI tables, charts unrelated to promotions, or forecasting.

## Inputs
`data/processed/clean.csv` (from `notebooks/01_data_preparation`) with columns
`center_id, meal_id, week, num_orders, emailer_for_promotion, homepage_featured, discount_pct, any_promo`.

## Steps
1. **Define the comparison group.** For a single lever compare `flag == 1` vs weeks with **no promotion at all**
   (`emailer == 0 & homepage == 0`), so the other lever does not contaminate the baseline.
2. **Pair by (center_id, meal_id).** Average orders per pair for each state; keep only pairs that have both states.
   Print the number of pairs.
3. **Effect size.** `lift = mean_with / mean_without − 1` per pair. Report the **median lift**, the pooled lift
   (`sum(with) / sum(without) − 1`) and the % of pairs with a positive lift.
4. **Significance.** Wilcoxon signed-rank test on `log(mean_with)` vs `log(mean_without)` (paired, robust to outliers).
   Report the p-value; explain it in one plain sentence.
5. **Separate the discount confound.** Promotions usually come with deeper discounts. Fit
   `log(orders) ~ emailer + homepage + discount_pct` with (center, meal) and week fixed effects
   (two-way demeaning), and give a 95% CI with a cluster bootstrap by pair using `RANDOM_STATE`.
   Convert to % with `exp(coef) − 1`.
6. **Chart.** Box plot of per-pair lift (%) for each lever, vertical line at 0, title = the finding with the median.
   Save to `reports/figures/`.
7. **Write-up.** Two numbers per lever: raw paired lift and discount-controlled effect. State that the data are
   observational (promotions were not randomly assigned) — say "associated with" unless the controlled estimate is used,
   and recommend an A/B test to confirm.

## Output checklist
- [ ] pairs count printed  - [ ] median & pooled lift  - [ ] p-value
- [ ] discount-controlled % with CI  - [ ] chart saved  - [ ] limitation sentence
