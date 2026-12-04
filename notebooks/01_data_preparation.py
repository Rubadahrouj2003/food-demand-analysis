# %% [markdown]
# # 01 — Data preparation | Sufra Express
# Goal: merge the 3 raw files, check data quality, document every cleaning decision,
# and save one clean table to `data/processed/` for the analysis notebook.
#
# Rule: `data/raw/` is read-only. Row count is printed after every merge or drop.

# %%
# fda-2026
import numpy as np
import pandas as pd

RANDOM_STATE = 4217
RAW = "../data/raw/"
PROCESSED = "../data/processed/"
pd.set_option("display.width", 140)

train = pd.read_csv(RAW + "train.csv")
meals = pd.read_csv(RAW + "meal_info.csv")
centers = pd.read_csv(RAW + "fulfilment_center_info.csv")

for name, df in [("train", train), ("meal_info", meals), ("fulfilment_center_info", centers)]:
    print(f"{name:<24} rows={len(df):>7,}  cols={df.shape[1]}")

ROWS_BEFORE = len(train)
ORDERS_BEFORE = train["num_orders"].sum()
print(f"\nBefore merge: rows={ROWS_BEFORE:,}  total orders={ORDERS_BEFORE:,}")

# %% [markdown]
# ## 1. Merge the three files
# Keys must be unique in the lookup tables, otherwise a merge duplicates rows.

# %%
assert meals["meal_id"].is_unique and centers["center_id"].is_unique
print("meal_ids in train missing from meal_info:", (~train["meal_id"].isin(meals["meal_id"])).sum())
print("center_ids in train missing from center_info:", (~train["center_id"].isin(centers["center_id"])).sum())

df = (train
      .merge(meals, on="meal_id", how="left", validate="many_to_one")
      .merge(centers, on="center_id", how="left", validate="many_to_one"))

print(f"After merge:  rows={len(df):,}  total orders={df['num_orders'].sum():,}")
assert len(df) == ROWS_BEFORE, "row count changed after merge"
assert df["num_orders"].sum() == ORDERS_BEFORE, "total orders changed after merge"
print("OK: row count and total orders unchanged.")

# %% [markdown]
# ## 2. Quality checks

# %%
checks = {}

# 2.1 Missing values
na = df.isna().sum()
checks["missing_values"] = int(na.sum())
print("Missing values (all columns):", na.sum())

# 2.2 Duplicates: full row, id, and business key (week, center, meal)
checks["duplicate_rows"] = int(df.duplicated().sum())
checks["duplicate_id"] = int(df["id"].duplicated().sum())
checks["duplicate_week_center_meal"] = int(df.duplicated(["week", "center_id", "meal_id"]).sum())
print("Duplicate rows:", checks["duplicate_rows"], "| duplicate id:", checks["duplicate_id"],
      "| duplicate (week, center, meal):", checks["duplicate_week_center_meal"])

# 2.3 Checkout price above base price
above = df["checkout_price"] > df["base_price"]
checks["checkout_above_base"] = int(above.sum())
gap = (df.loc[above, "checkout_price"] - df.loc[above, "base_price"])
print(f"checkout_price > base_price: {above.sum():,} rows ({above.mean():.1%})")
print("  size of the gap:", gap.describe()[["50%", "75%", "max"]].round(2).to_dict())

# 2.4 Non-positive values
checks["non_positive_orders_or_price"] = int(((df["num_orders"] <= 0) | (df["checkout_price"] <= 0) | (df["base_price"] <= 0)).sum())
print("Rows with orders/price <= 0:", checks["non_positive_orders_or_price"])

# %%
# 2.5 Outlier orders: extreme for the SAME meal in the SAME center (Q3 + 3*IQR inside each pair)
grp = df.groupby(["center_id", "meal_id"])["num_orders"]
q1, q3 = grp.transform(lambda s: s.quantile(.25)), grp.transform(lambda s: s.quantile(.75))
df["is_outlier"] = df["num_orders"] > q3 + 3 * (q3 - q1)
checks["outlier_orders"] = int(df["is_outlier"].sum())
print(f"Outlier rows: {df['is_outlier'].sum():,} ({df['is_outlier'].mean():.1%}) "
      f"holding {df.loc[df['is_outlier'], 'num_orders'].sum() / df['num_orders'].sum():.1%} of all orders")
print("Share of outlier rows with a promotion:",
      f"{(df.loc[df['is_outlier'], ['emailer_for_promotion', 'homepage_featured']].max(axis=1)).mean():.1%}",
      "vs all rows:", f"{df[['emailer_for_promotion', 'homepage_featured']].max(axis=1).mean():.1%}")
print("\nTop 5 orders:")
print(df.nlargest(5, "num_orders")[["week", "center_id", "meal_id", "category", "num_orders",
                                     "emailer_for_promotion", "homepage_featured"]])

# %%
# 2.6 Missing weeks: a (center, meal) pair has no row in some weeks
span = df.groupby(["center_id", "meal_id"])["week"].agg(first="min", last="max", n="nunique")
span["expected"] = span["last"] - span["first"] + 1
span["gaps"] = span["expected"] - span["n"]
checks["pairs_total"] = len(span)
checks["pairs_all_145_weeks"] = int((span["n"] == 145).sum())
checks["pairs_with_internal_gaps"] = int((span["gaps"] > 0).sum())
checks["missing_internal_weeks"] = int(span["gaps"].sum())
checks["pairs_started_after_week1"] = int((span["first"] > 1).sum())
print(f"(center, meal) pairs: {len(span):,} | sold in all 145 weeks: {checks['pairs_all_145_weeks']:,}")
print(f"Pairs with gaps between first and last week: {checks['pairs_with_internal_gaps']:,} "
      f"({checks['missing_internal_weeks']:,} missing weeks)")
print(f"Pairs that started after week 1 (new meal/center): {checks['pairs_started_after_week1']:,}")
print("Weeks in data:", df["week"].min(), "->", df["week"].max(), "| distinct:", df["week"].nunique())

# %%
# 2.7 Other observations
print("Category labels:", sorted(df["category"].unique()))
print("Dates per week (week_start):", df.groupby("week")["week_start"].nunique().max(),
      "| first:", df["week_start"].min(), "| last:", df["week_end"].max())

# %% [markdown]
# ## 3. Decisions (also saved to `docs/cleaning_decisions.md`)
# | Problem | Decision | Reason |
# |---|---|---|
# | Missing values / duplicates | Nothing to fix | Count is 0 |
# | checkout_price > base_price | **Keep**, flag `price_above_base`; discount can be negative | Real prices (25% of rows); a surcharge is information, not an error |
# | Outlier orders | **Keep**, flag `is_outlier`; use medians/robust stats in tests | Large real weeks, often during promotions — deleting them would hide the promo effect |
# | Missing weeks | **Do not fill with 0** | No row = meal not offered that week, not zero demand |
# | `Desert` label | Rename to `Dessert` | Spelling only |
# | week_start / week_end | Keep `week` as the time axis | Dates look generated for the course; the brief says there are no real dates |

# %%
df["price_above_base"] = df["checkout_price"] > df["base_price"]
df["category"] = df["category"].replace({"Desert": "Dessert"})
df["revenue"] = df["checkout_price"] * df["num_orders"]
df["discount_pct"] = (df["base_price"] - df["checkout_price"]) / df["base_price"]
df["any_promo"] = ((df["emailer_for_promotion"] == 1) | (df["homepage_featured"] == 1)).astype(int)

df = df.drop(columns=["week_start", "week_end"])
print(f"Rows after cleaning: {len(df):,} (no rows dropped) | total orders: {df['num_orders'].sum():,}")
assert len(df) == ROWS_BEFORE and df["num_orders"].sum() == ORDERS_BEFORE

df.to_csv(PROCESSED + "clean.csv", index=False)
pd.Series(checks).to_csv(PROCESSED + "quality_checks.csv", header=["count"])
print(pd.Series(checks).to_string())
