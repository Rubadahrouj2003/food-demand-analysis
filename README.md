# Food Demand Analysis & Forecasting

Weekly demand analysis and forecasting for a meal-delivery company with 77 fulfilment centers, built in Python.

**Course capstone project** by Ruba Abu Dahrouj. "Sufra Express" is the project's case-study client.

![Forecast vs actual orders](reports/figures/07_forecast_backtest.png)

## Business question

Each center orders ingredients weekly, based on experience. What drives demand, and can a model forecast it better than repeating last week's orders?

## Key results

| Finding | Result |
|---|---|
| Forecast error (MAE) vs. repeating the last known week | **41% lower** in a 10-week backtest |
| Demand concentration | **5 of 14 categories** make up 80% of orders |
| Email promotion weeks | Associated with about **73% more orders**, after controlling for week, discount, meal, and center |
| Homepage feature weeks | Associated with about **52% more orders**, with the same controls |
| High-volume, high-variability meals | **14 meals** to review first when planning buffers |

## Data

- 456,548 rows: one meal, in one center, in one week
- 145 weeks, 77 centers, 51 meals, 119.6 million orders
- Three files joined and checked, with row counts and order totals verified after the join

The raw data is not included in this repository.

## Approach

1. **Data preparation:** join the files, run quality checks, and [document every cleaning decision](docs/cleaning_decisions.md)
2. **Analysis:** trends, demand concentration, center performance, promotions, discounts, and variability
3. **Forecasting:** compare two simple baselines, Linear Regression, and Random Forest on weeks 136 to 145, using only information available up to week 135

| Model | MAE | WAPE | Error vs. baseline |
|---|---|---|---|
| Baseline: last known week | 110.31 | 0.49 | |
| Average of last 10 weeks | 96.99 | 0.43 | -12% |
| Linear Regression | 109.55 | 0.48 | -1% |
| **Random Forest** | **64.68** | **0.28** | **-41%** |

## Charts

| | |
|---|---|
| ![Weekly orders](reports/figures/01_weekly_orders.png) | ![Orders by category](reports/figures/02_orders_by_category.png) |
| ![Promotion lift](reports/figures/04_promo_lift_boxplot.png) | ![Meal volatility](reports/figures/06_meal_volatility_matrix.png) |

## Project structure

```
notebooks/01_data_preparation.ipynb   Joins, quality checks, cleaning
notebooks/02_analysis.ipynb           KPIs, business questions, charts
notebooks/03_forecasting.ipynb        Models and backtest
reports/report.md                     Full client report (Arabic)
reports/figures/                      Charts
docs/                                 Cleaning decisions and AI usage notes
```

## Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Place `train.csv`, `test.csv`, `meal_info.csv`, and `fulfilment_center_info.csv` in `data/raw/`, then run the notebooks in order from the `notebooks/` folder.

## Limitations

- The data is observational, so the promotion results show association, not proof of cause.
- There is no data on cost, stock, waste, or stockouts, so the forecast covers meal demand, not ingredient purchasing.
- Backtest accuracy does not guarantee the same accuracy in future weeks.

## Tools

Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Jupyter. AI assistants (Claude and GitHub Copilot) supported the work; see [how they were used and checked](docs/ai_usage.md).
