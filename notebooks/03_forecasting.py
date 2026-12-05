# %% [markdown]
# # 03 — Forecasting (optional ML part) | Sufra Express
# Question: can we forecast next weeks' orders per (center, meal) better than "repeat last week"?
#
# **Set-up (honest back-test):** train on weeks 1–135, forecast weeks 136–145 (the last 10 weeks) as if they were
# the future. Only information known when the purchase is made is used: prices, planned promotions, the meal/center
# profile, and history up to week 135. Then retrain on all 145 weeks and forecast `test.csv` (weeks 146–155).

# %%
# fda-2026
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

RANDOM_STATE = 4217
RAW, PROCESSED, FIG = "../data/raw/", "../data/processed/", "../reports/figures/"
CUTOFF = 135  # last week the model is allowed to see in the back-test

df = pd.read_csv(PROCESSED + "clean.csv")
test = (pd.read_csv(RAW + "test.csv")
        .merge(pd.read_csv(RAW + "meal_info.csv"), on="meal_id", how="left", validate="many_to_one")
        .merge(pd.read_csv(RAW + "fulfilment_center_info.csv"), on="center_id", how="left", validate="many_to_one"))
test["category"] = test["category"].replace({"Desert": "Dessert"})
print(f"clean rows: {len(df):,} | test rows: {len(test):,} (weeks {test['week'].min()}-{test['week'].max()})")

# %%
def build_features(rows, history, last_week):
    """Features for `rows` using only `history` up to `last_week`."""
    h = history[history["week"] <= last_week]
    X = rows.copy()
    X["discount_pct"] = (X["base_price"] - X["checkout_price"]) / X["base_price"]
    X["price_ratio"] = X["checkout_price"] / X["base_price"]
    # pair history (center, meal)
    ph = h.groupby(["center_id", "meal_id"])["num_orders"].agg(pair_mean="mean", pair_median="median", pair_std="std")
    last10 = h[h["week"] > last_week - 10].groupby(["center_id", "meal_id"])["num_orders"].mean().rename("pair_last10")
    lastw = (h.sort_values("week").groupby(["center_id", "meal_id"]).tail(1)
             .set_index(["center_id", "meal_id"])["num_orders"].rename("last_known"))
    # promo response learned from history
    pr = h.groupby(["center_id", "meal_id", "any_promo"])["num_orders"].mean().unstack()
    pr = (pr[1] / pr[0]).rename("pair_promo_ratio")
    X = X.join(ph, on=["center_id", "meal_id"]).join(last10, on=["center_id", "meal_id"]) \
         .join(lastw, on=["center_id", "meal_id"]).join(pr, on=["center_id", "meal_id"])
    meal_mean = h.groupby("meal_id")["num_orders"].mean().rename("meal_mean")
    center_mean = h.groupby("center_id")["num_orders"].mean().rename("center_mean")
    X = X.join(meal_mean, on="meal_id").join(center_mean, on="center_id")
    for c in ["pair_mean", "pair_median", "pair_last10", "last_known"]:
        X[c] = X[c].fillna(X["meal_mean"])          # new pairs -> meal average
    X["pair_std"] = X["pair_std"].fillna(X["pair_std"].median())
    X["pair_promo_ratio"] = X["pair_promo_ratio"].fillna(2.0)
    X["horizon"] = X["week"] - last_week
    X = pd.get_dummies(X, columns=["center_type", "category", "cuisine"], dtype=int)
    return X

BASE_COLS = ["checkout_price", "base_price", "discount_pct", "price_ratio", "emailer_for_promotion", "homepage_featured",
             "op_area", "pair_mean", "pair_median", "pair_std", "pair_last10", "last_known", "pair_promo_ratio",
             "meal_mean", "center_mean", "horizon"]

# %% [markdown]
# ## Back-test: train on weeks ≤ 135, forecast weeks 136–145
# The model is trained on "earlier windows": for each training week, features are built from history before that
# window, so training and forecasting see the same kind of information.

# %%
def make_training_set(data, last_week, windows=(95, 105, 115, 125)):
    parts = []
    for cut in windows:
        if cut + 1 > last_week:
            continue
        target = data[(data["week"] > cut) & (data["week"] <= min(cut + 10, last_week))]
        parts.append(build_features(target, data, cut))
    out = pd.concat(parts, ignore_index=True)
    return out

train_set = make_training_set(df, CUTOFF)
valid_rows = df[df["week"] > CUTOFF]
valid_set = build_features(valid_rows, df, CUTOFF)
cols = BASE_COLS + sorted(c for c in set(train_set.columns) & set(valid_set.columns)
                          if c.startswith(("center_type_", "category_", "cuisine_")))
print(f"training rows: {len(train_set):,} | validation rows (weeks 136-145): {len(valid_set):,} | features: {len(cols)}")

y_tr, y_va = np.log1p(train_set["num_orders"]), valid_set["num_orders"].values

lin = LinearRegression().fit(train_set[cols], y_tr)
rf = RandomForestRegressor(n_estimators=120, min_samples_leaf=5, max_features=.5, n_jobs=-1,
                           random_state=RANDOM_STATE).fit(train_set[cols], train_set["num_orders"])
# RF predicts raw orders; the backtest network total was 0.4% above actual across weeks 136-145.
pred = {
    "Naive: last known week": valid_set["last_known"].values,
    "Naive: pair average (last 10 wks)": valid_set["pair_last10"].values,
    "Linear Regression": np.expm1(lin.predict(valid_set[cols])),
    "Random Forest": rf.predict(valid_set[cols]),
}
res = pd.DataFrame({k: {"MAE": mean_absolute_error(y_va, v),
                        "MAE_promo_rows": mean_absolute_error(y_va[valid_set["any_promo"] == 1], v[valid_set["any_promo"] == 1]),
                        "WAPE": np.abs(y_va - v).sum() / y_va.sum()} for k, v in pred.items()}).T
base = res.loc["Naive: last known week", "MAE"]
res["vs_naive_%"] = (res["MAE"] / base - 1) * 100
print(res.round(2).to_string())
print(f"\nRandom Forest bias on network total over 10 weeks: {pred['Random Forest'].sum() / y_va.sum() - 1:+.1%}")
res.to_csv(PROCESSED + "forecast_backtest.csv")

# %%
# Safety margin: how much above the forecast must we buy to cover 90% of (center, meal, week) cases?
ratio = y_va / np.maximum(pred["Random Forest"], 1)
BUFFER_P90 = np.quantile(ratio, .90) - 1
print(f"Margin above forecast that covers 90% of rows: {BUFFER_P90:+.0%}")
print(f"Coverage check: {(y_va <= pred['Random Forest'] * (1 + BUFFER_P90)).mean():.1%}")

# %%
imp = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=False).head(8)
print("Top Random Forest features:\n", imp.round(3).to_string())
wk = valid_set.assign(rf=pred["Random Forest"], naive=pred["Naive: last known week"]).groupby("week")[["num_orders", "rf", "naive"]].sum()
wk["rf_err_%"] = (wk["rf"] / wk["num_orders"] - 1) * 100
wk["naive_err_%"] = (wk["naive"] / wk["num_orders"] - 1) * 100
print("\nNetwork total per week (back-test):\n", wk.round(1).to_string())

# %%
BLUE, ORANGE, INK2, GREY = "#257de0", "#f47230", "#666666", "#b5b5b5"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "font.size": 10})
hist = df[(df["week"] > 110)].groupby("week")["num_orders"].sum()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(hist.index, hist / 1e3, color="#191919", lw=2, label="Actual")
ax.plot(wk.index, wk["rf"] / 1e3, color=BLUE, lw=2, marker="o", ms=6, label="Random Forest forecast")
ax.plot(wk.index, wk["naive"] / 1e3, color=ORANGE, lw=2, ls="--", label="Naive (repeat last known week)")
ax.axvline(CUTOFF + .5, color=INK2, lw=1, ls=":"); ax.text(CUTOFF + .7, ax.get_ylim()[1] * .97, "forecast window", color=INK2, fontsize=8, va="top")
gain = -res.loc["Random Forest", "vs_naive_%"]
ax.set_title(f"Random Forest cuts forecast error by {gain:.0f}% vs 'repeat last week' (MAE per center-meal-week)")
ax.set_xlabel("Week"); ax.set_ylabel("Orders (thousands)"); ax.legend(frameon=False, loc="upper left", ncol=3)
fig.savefig(FIG + "07_forecast_backtest.png", dpi=150, bbox_inches="tight", facecolor="white")

# %% [markdown]
# ## Final model: retrain on weeks 1–145, forecast test.csv (weeks 146–155)

# %%
full_train = make_training_set(df, 145, windows=(95, 105, 115, 125, 135))
test_set = build_features(test, df, 145)
for c in cols:
    if c not in test_set:
        test_set[c] = 0
rf_full = RandomForestRegressor(n_estimators=120, min_samples_leaf=5, max_features=.5, n_jobs=-1,
                                random_state=RANDOM_STATE).fit(full_train[cols], full_train["num_orders"])
test_set["num_orders_forecast"] = rf_full.predict(test_set[cols]).round().astype(int)
test_set["safe_qty_p90"] = (test_set["num_orders_forecast"] * (1 + BUFFER_P90)).round().astype(int)
out = test_set[["id", "week", "center_id", "meal_id", "emailer_for_promotion", "homepage_featured",
                "num_orders_forecast", "safe_qty_p90"]]
out.to_csv(PROCESSED + "forecast_weeks_146_155.csv", index=False)
print(f"Forecast rows: {len(out):,}")
print(out.groupby("week")["num_orders_forecast"].sum().to_string())
