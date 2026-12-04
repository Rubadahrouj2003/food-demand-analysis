# %% [markdown]
# # 02 — Analysis | Sufra Express
# Answers the 6 client questions using `data/processed/clean.csv` (built by notebook 01).
# Every number in the report comes from a printed output in this notebook.

# %%
# fda-2026
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

RANDOM_STATE = 4217
FIG = "../reports/figures/"
PROCESSED = "../data/processed/"

df = pd.read_csv(PROCESSED + "clean.csv")
print(f"Rows loaded: {len(df):,}")

# chart style (reference palette from the dataviz skill)
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b5b5b5"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": GREY,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ececec", "grid.linewidth": .8, "axes.axisbelow": True,
})

def save(fig, name):
    fig.savefig(FIG + name, bbox_inches="tight", facecolor="white")
    print("saved", FIG + name)

def format_p_value(value):
    return "<0.001" if value < 0.001 else f"{value:.3g}"

# %% [markdown]
# ## KPIs

# %%
weekly = df.groupby("week").agg(orders=("num_orders", "sum"), revenue=("revenue", "sum"))
kpi = {
    "total_orders": df["num_orders"].sum(),
    "avg_weekly_orders": weekly["orders"].mean(),
    "total_revenue": df["revenue"].sum(),
    "avg_weekly_revenue": weekly["revenue"].mean(),
    "avg_discount_pct": df["discount_pct"].mean(),
    "avg_discount_pct_discounted_rows": df.loc[df["discount_pct"] > 0, "discount_pct"].mean(),
    "share_rows_discounted": (df["discount_pct"] > 0).mean(),
    "share_rows_emailer": df["emailer_for_promotion"].mean(),
    "share_rows_homepage": df["homepage_featured"].mean(),
    "share_rows_any_promo": df["any_promo"].mean(),
    "share_orders_from_promo_rows": df.loc[df["any_promo"] == 1, "num_orders"].sum() / df["num_orders"].sum(),
    "n_centers": df["center_id"].nunique(), "n_meals": df["meal_id"].nunique(), "n_weeks": df["week"].nunique(),
}
kpi_s = pd.Series(kpi)
print(kpi_s.apply(lambda v: f"{v:,.4f}" if abs(v) < 1 else f"{v:,.0f}").to_string())
kpi_s.to_csv(PROCESSED + "kpis.csv", header=["value"])

# %% [markdown]
# ## Q1 — How does total demand change week to week?

# %%
w = weekly["orders"]
wow = w.pct_change()
print(f"Weekly orders: mean {w.mean():,.0f} | min {w.min():,.0f} (week {w.idxmin()}) | max {w.max():,.0f} (week {w.idxmax()})")
print(f"Week-to-week change: median |change| {wow.abs().median():.1%} | weeks with |change| > 20%: {(wow.abs() > .2).sum()}")
print(f"Coefficient of variation of weekly total: {w.std() / w.mean():.1%}")
first, last = w.loc[1:52].mean(), w.loc[94:145].mean()
print(f"Avg weekly orders, weeks 1-52: {first:,.0f} | weeks 94-145: {last:,.0f} | change {last / first - 1:+.1%}")
slope = np.polyfit(w.index, w.values, 1)[0]
print(f"Linear trend: {slope:+,.0f} orders per week")
# Spikes and promotion intensity
promo_w = df.groupby("week")["any_promo"].mean()
print(f"Correlation weekly orders vs share of rows on promotion: r = {np.corrcoef(w, promo_w)[0, 1]:.2f}")
top_weeks = w.nlargest(5)
print("Top 5 weeks:", {int(k): int(v) for k, v in top_weeks.items()})
print("Promo share in top 5 weeks:", f"{promo_w.loc[top_weeks.index].mean():.1%}", "vs all weeks:", f"{promo_w.mean():.1%}")

# %%
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(w.index, w.values / 1e3, color=BLUE, lw=2)
roll = w.rolling(8, center=True).mean()
ax.plot(roll.index, roll.values / 1e3, color=INK2, lw=1.2, ls="--", label="8-week rolling mean")
for k in top_weeks.index[:3]:
    ax.annotate(f"wk {k}", (k, w[k] / 1e3), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=INK2)
ax.set_title(f"Demand is flat over 145 weeks ({last / first - 1:+.0%} year 1 → last year) but moves ~{wow.abs().median():.0%} week to week")
ax.set_xlabel("Week"); ax.set_ylabel("Orders (thousands)")
ax.legend(frameon=False, loc="upper right")
save(fig, "01_weekly_orders.png")

# %% [markdown]
# ## Q2 — Which categories and meals make most of the demand?

# %%
cat = df.groupby("category")["num_orders"].sum().sort_values(ascending=False)
cat_share = cat / cat.sum()
print((cat_share.cumsum()).round(3).to_string())
n80_cat = (cat_share.cumsum() < .8).sum() + 1
print(f"\n{n80_cat} of {len(cat)} categories make 80% of orders: {list(cat.index[:n80_cat])}")

meal = df.groupby(["meal_id", "category", "cuisine"])["num_orders"].sum().sort_values(ascending=False).reset_index()
meal["share"] = meal["num_orders"] / meal["num_orders"].sum()
meal["cum_share"] = meal["share"].cumsum()
n80_meal = (meal["cum_share"] < .8).sum() + 1
print(f"{n80_meal} of {len(meal)} meals ({n80_meal / len(meal):.0%}) make 80% of orders")
print(meal.head(10).to_string(index=False))
cuis = df.groupby("cuisine")["num_orders"].sum().sort_values(ascending=False)
print("\nBy cuisine:", (cuis / cuis.sum()).round(3).to_dict())

# %%
fig, ax = plt.subplots(figsize=(9, 5))
colors = [BLUE if i < n80_cat else GREY for i in range(len(cat))]
ax.barh(cat.index[::-1], cat.values[::-1] / 1e6, color=colors[::-1], height=.65)
for y, (v, s) in enumerate(zip(cat.values[::-1], cat_share.values[::-1])):
    ax.text(v / 1e6 + .3, y, f"{s:.0%}", va="center", fontsize=8, color=INK2)
ax.set_title(f"Beverages alone = {cat_share.iloc[0]:.0%} of orders; {n80_cat} categories (blue) make 80% of demand")
ax.set_xlabel("Total orders (millions)"); ax.grid(axis="y", visible=False)
save(fig, "02_orders_by_category.png")

# %% [markdown]
# ## Q3 — Which centers perform best? Does performance differ by center type?

# %%
cen = df.groupby(["center_id", "center_type", "op_area", "city_code"]).agg(
    orders=("num_orders", "sum"), revenue=("revenue", "sum"), weeks=("week", "nunique"),
    meals=("meal_id", "nunique")).reset_index()
cen["avg_weekly_orders"] = cen["orders"] / cen["weeks"]
cen["orders_per_area"] = cen["avg_weekly_orders"] / cen["op_area"]
cen = cen.sort_values("orders", ascending=False)
print("Top 10 centers by orders:")
print(cen.head(10)[["center_id", "center_type", "op_area", "avg_weekly_orders", "revenue"]].round(0).to_string(index=False))
top10_share = cen.head(10)["orders"].sum() / cen["orders"].sum()
print(f"Top 10 of {len(cen)} centers = {top10_share:.1%} of orders")

by_type = cen.groupby("center_type").agg(centers=("center_id", "count"), share_orders=("orders", "sum"),
                                         median_weekly=("avg_weekly_orders", "median"),
                                         mean_weekly=("avg_weekly_orders", "mean"), median_area=("op_area", "median"),
                                         median_orders_per_area=("orders_per_area", "median"))
by_type["share_orders"] = by_type["share_orders"] / cen["orders"].sum()
print(by_type.round(3).to_string())
groups = [g["avg_weekly_orders"].values for _, g in cen.groupby("center_type")]
H, p = stats.kruskal(*groups)
print(f"\nKruskal-Wallis (avg weekly orders by center type): H = {H:.2f}, p = {p:.4f}")
r_area = stats.spearmanr(cen["op_area"], cen["avg_weekly_orders"])
print(f"Spearman op_area vs avg weekly orders: rho = {r_area.statistic:.2f}, p = {r_area.pvalue:.2g}")
Hn, pn = stats.kruskal(*[g["orders_per_area"].values for _, g in cen.groupby("center_type")])
print(f"Kruskal-Wallis on orders per km² of op_area: H = {Hn:.2f}, p = {pn:.4f}")

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
order = by_type.sort_values("median_weekly", ascending=False).index
data = [cen.loc[cen["center_type"] == t, "avg_weekly_orders"] / 1e3 for t in order]
bp = ax.boxplot(data, tick_labels=[f"{t}\n(n={by_type.loc[t, 'centers']})" for t in order], widths=.5,
                patch_artist=True, medianprops=dict(color=INK, lw=2), showfliers=False)
for patch, c in zip(bp["boxes"], [BLUE, GREY, GREY]):
    patch.set_facecolor(c); patch.set_alpha(.85); patch.set_edgecolor("white")
rng = np.random.default_rng(RANDOM_STATE)
for i, d in enumerate(data, 1):
    ax.scatter(i + rng.uniform(-.12, .12, len(d)), d, s=14, color=INK, alpha=.5, zorder=3)
ax.set_title(f"TYPE_B has the highest median orders per center; per-area differences were not significant (p = {pn:.2f})")
ax.set_ylabel("Avg weekly orders per center (thousands)"); ax.grid(axis="x", visible=False)
save(fig, "03_centers_by_type.png")

# %% [markdown]
# ## Q4 — Do emails and homepage features raise demand? By how much?
# Fair comparison: the **same meal in the same center** with vs without the promotion.
# For every (center, meal) pair that has both states we compare its average orders, then
# test with a Wilcoxon signed-rank test (paired, robust to outliers).

# %%
def paired_lift(data, flag, base_mask=None):
    """Per (center, meal): mean orders with flag=1 vs flag=0 (optionally restricting the 0 group)."""
    d = data.copy()
    if base_mask is not None:
        d = d[(d[flag] == 1) | base_mask]
    m = d.groupby(["center_id", "meal_id", flag])["num_orders"].mean().unstack(flag).dropna()
    m.columns = ["without", "with"]
    m["lift"] = m["with"] / m["without"] - 1
    W, p = stats.wilcoxon(np.log(m["with"]), np.log(m["without"]))
    return m, p

no_promo = (df["emailer_for_promotion"] == 0) & (df["homepage_featured"] == 0)
rows = []
for label, flag, mask in [("Email (vs no promo)", "emailer_for_promotion", no_promo),
                          ("Homepage (vs no promo)", "homepage_featured", no_promo),
                          ("Any promotion", "any_promo", None)]:
    m, p = paired_lift(df, flag, mask)
    rows.append({"promotion": label, "pairs": len(m), "median_lift": m["lift"].median(),
                 "pooled_lift": m["with"].sum() / m["without"].sum() - 1,
                 "pairs_with_increase": (m["lift"] > 0).mean(), "wilcoxon_p": p})
both = df.assign(both=((df["emailer_for_promotion"] == 1) & (df["homepage_featured"] == 1)).astype(int))
m, p = paired_lift(both, "both", no_promo)
rows.append({"promotion": "Email + Homepage (vs no promo)", "pairs": len(m), "median_lift": m["lift"].median(),
             "pooled_lift": m["with"].sum() / m["without"].sum() - 1,
             "pairs_with_increase": (m["lift"] > 0).mean(), "wilcoxon_p": p})
promo_tbl = pd.DataFrame(rows)
promo_tbl["wilcoxon_p"] = promo_tbl["wilcoxon_p"].map(format_p_value)
print(promo_tbl.to_string(index=False, formatters={"median_lift": "{:+.1%}".format, "pooled_lift": "{:+.1%}".format,
                                                   "pairs_with_increase": "{:.1%}".format}))
promo_tbl.to_csv(PROCESSED + "promo_effect.csv", index=False)

# %% [markdown]
# ### Promotions usually come with discounts — separate the two effects
# Regression of log(orders) on email, homepage and discount, **within each (center, meal) pair and each week**
# (two-way fixed effects by demeaning), so the effect of a promotion is measured at the same discount level.

# %%
def two_way_demean(d, cols, keys=("pair", "week"), iters=8):
    x = d[list(cols)].astype(float).copy()
    for _ in range(iters):
        for k in keys:
            x = x - x.groupby(d[k]).transform("mean")
    return x

reg = df[["center_id", "meal_id", "week", "num_orders", "emailer_for_promotion", "homepage_featured", "discount_pct"]].copy()
reg["pair"] = reg["center_id"].astype(str) + "_" + reg["meal_id"].astype(str)
reg["log_orders"] = np.log(reg["num_orders"])
X_cols = ["emailer_for_promotion", "homepage_featured", "discount_pct"]
dm = two_way_demean(reg, ["log_orders"] + X_cols)
X, y = dm[X_cols].values, dm["log_orders"].values
beta, *_ = np.linalg.lstsq(X, y, rcond=None)

# cluster-bootstrap by pair for confidence intervals
rng = np.random.default_rng(RANDOM_STATE)
pair_codes = reg["pair"].astype("category").cat.codes.values
idx_by_pair = pd.Series(np.arange(len(reg))).groupby(pair_codes).apply(np.array).values
boots = []
for _ in range(200):
    pick = np.concatenate(idx_by_pair[rng.integers(0, len(idx_by_pair), len(idx_by_pair))])
    b, *_ = np.linalg.lstsq(X[pick], y[pick], rcond=None)
    boots.append(b)
lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
fx = pd.DataFrame({"coef": beta, "ci_low": lo, "ci_high": hi}, index=X_cols)
fx["effect_%"] = (np.exp(fx["coef"]) - 1) * 100
fx.loc["discount_pct", "effect_%"] = (np.exp(fx.loc["discount_pct", "coef"] * .10) - 1) * 100  # per +10 points
print(fx.round(3).to_string())
print(f"\nHolding discount, week and (center, meal) fixed:")
print(f"  Email           -> {np.exp(beta[0]) - 1:+.1%} orders  (95% CI {np.exp(lo[0]) - 1:+.1%} to {np.exp(hi[0]) - 1:+.1%})")
print(f"  Homepage        -> {np.exp(beta[1]) - 1:+.1%} orders  (95% CI {np.exp(lo[1]) - 1:+.1%} to {np.exp(hi[1]) - 1:+.1%})")
print(f"  +10 pts discount-> {np.exp(beta[2] * .1) - 1:+.1%} orders  (95% CI {np.exp(lo[2] * .1) - 1:+.1%} to {np.exp(hi[2] * .1) - 1:+.1%})")
print("\nAvg discount in promo rows vs non-promo rows:",
      f"{df.loc[df['any_promo'] == 1, 'discount_pct'].mean():.1%} vs {df.loc[df['any_promo'] == 0, 'discount_pct'].mean():.1%}")
fx.to_csv(PROCESSED + "fixed_effects_model.csv")

# %%
m_any, _ = paired_lift(df, "any_promo")
m_e, _ = paired_lift(df, "emailer_for_promotion", no_promo)
m_h, _ = paired_lift(df, "homepage_featured", no_promo)
fig, ax = plt.subplots(figsize=(8.5, 4.5))
series = [m_e["lift"] * 100, m_h["lift"] * 100]
labels = [f"Email\n(n={len(m_e):,} pairs)", f"Homepage\n(n={len(m_h):,} pairs)"]
bp = ax.boxplot(series, tick_labels=labels, orientation="horizontal", widths=.5, patch_artist=True, showfliers=False,
                medianprops=dict(color=INK, lw=2))
for patch, c in zip(bp["boxes"], [BLUE, ORANGE]):
    patch.set_facecolor(c); patch.set_alpha(.85); patch.set_edgecolor("white")
for i, s in enumerate(series, 1):
    ax.text(s.median(), i + .33, f"median {s.median():+.0f}%", ha="center", fontsize=9, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.set_title(f"Same meal, same center: email weeks bring a median {m_e['lift'].median():+.0%} orders, homepage {m_h['lift'].median():+.0%}")
ax.set_xlabel("Change in avg orders vs weeks without any promotion (%)"); ax.grid(axis="y", visible=False)
save(fig, "04_promo_lift_boxplot.png")

# %% [markdown]
# ## Q5 — What is the relationship between discount and demand?
# Use **non-promotion rows only** (to remove the promo confound) and compare each row with its own
# (center, meal) median, so differences between meals do not drive the result.

# %%
np_rows = df[no_promo].copy()
np_rows["rel_orders"] = np_rows["num_orders"] / np_rows.groupby(["center_id", "meal_id"])["num_orders"].transform("median")
bins = [-np.inf, -0.0001, 0.0001, .05, .10, .20, np.inf]
names = ["price above base", "no discount", "0-5%", "5-10%", "10-20%", ">20%"]
np_rows["disc_bin"] = pd.cut(np_rows["discount_pct"], bins=bins, labels=names)
disc_tbl = np_rows.groupby("disc_bin", observed=True).agg(rows=("rel_orders", "size"),
                                                         median_rel=("rel_orders", "median"), mean_rel=("rel_orders", "mean"))
print(disc_tbl.round(3).to_string())
rho = stats.spearmanr(np_rows["discount_pct"], np_rows["rel_orders"])
print(f"\nSpearman (discount vs orders relative to pair median, no-promo rows): rho = {rho.statistic:.3f}, p = {format_p_value(rho.pvalue)}")
rho_raw = stats.spearmanr(df["discount_pct"], df["num_orders"])
print(f"Raw Spearman, all rows (confounded): rho = {rho_raw.statistic:.3f}")

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.5))
sample = np_rows.sample(15000, random_state=RANDOM_STATE)
ax.scatter(sample["discount_pct"] * 100, sample["rel_orders"], s=5, alpha=.12, color=GREY, edgecolor="none", label="weeks (sample)")
centers_x = np_rows.groupby("disc_bin", observed=True)["discount_pct"].median() * 100
ax.plot(centers_x.values, disc_tbl["median_rel"].values, "-o", color=BLUE, lw=2, ms=8, label="median per discount band")
ax.axhline(1, color=INK2, lw=1, ls="--")
ax.set_xlim(-15, 45); ax.set_ylim(0, 3.5)
ax.set_title(f"No-promotion rows with >20% discount show {disc_tbl['median_rel'].iloc[-1]:.1f}x the meal's usual orders")
ax.set_xlabel("Discount vs base price (%)  — negative = sold above base price")
ax.set_ylabel("Orders ÷ usual (median) orders\nfor the same meal & center")
ax.legend(frameon=False, loc="upper left")
save(fig, "05_discount_vs_demand.png")

# %% [markdown]
# ## Q6 — Which meals have volatile demand and need more safety stock?
# Volatility = CV = std ÷ mean of weekly orders. Computed per meal (network total) and per
# (center, meal) pair, which is the level at which managers order stock.

# %%
mw = df.groupby(["meal_id", "week"])["num_orders"].sum().unstack(fill_value=np.nan)
meal_vol = pd.DataFrame({"avg_weekly": mw.mean(axis=1), "std": mw.std(axis=1), "weeks": mw.notna().sum(axis=1)})
meal_vol["cv"] = meal_vol["std"] / meal_vol["avg_weekly"]
meal_vol = meal_vol.join(df.groupby("meal_id")[["category", "cuisine"]].first())
meal_vol["promo_share"] = df.groupby("meal_id")["any_promo"].mean()
pair_cv = df.groupby(["center_id", "meal_id"])["num_orders"].agg(["mean", "std"])
meal_vol["median_center_cv"] = (pair_cv["std"] / pair_cv["mean"]).groupby("meal_id").median()

vol_med, cv_med = meal_vol["avg_weekly"].median(), meal_vol["cv"].median()
def segment(r):
    hi_v, hi_c = r["avg_weekly"] >= vol_med, r["cv"] >= cv_med
    return {(True, True): "A: high volume + volatile",
            (True, False): "B: high volume + stable",
            (False, True): "C: low volume + volatile",
            (False, False): "D: low volume + stable"}[(hi_v, hi_c)]
meal_vol["segment"] = meal_vol.apply(segment, axis=1)
meal_vol = meal_vol.sort_values(["segment", "cv"], ascending=[True, False])
print(f"Medians used as cut-offs: volume {vol_med:,.0f} orders/week, CV {cv_med:.2f}")
print(meal_vol["segment"].value_counts().sort_index().to_string())
print("\nSegment A (priority for safety stock):")
print(meal_vol[meal_vol["segment"].str.startswith("A")][["category", "cuisine", "avg_weekly", "cv", "median_center_cv", "promo_share"]]
      .round(2).to_string())
r_cv = stats.spearmanr(meal_vol["cv"], meal_vol["promo_share"])
print(f"\nSpearman CV vs share of promo weeks (per meal): rho = {r_cv.statistic:.2f}, p = {r_cv.pvalue:.3f}")
meal_vol.to_csv(PROCESSED + "meal_volatility.csv")
# Safety stock illustration for one meal: 95% service level, z = 1.65
a = meal_vol[meal_vol["segment"].str.startswith("A")].iloc[0]
print(f"Example meal {a.name}: avg {a['avg_weekly']:,.0f}/week, std {a['std']:,.0f} -> safety stock about 1.65 * std = {1.65 * a['std']:,.0f} orders")

# %%
fig, ax = plt.subplots(figsize=(9, 5.5))
seg_colors = {"A": ORANGE, "B": BLUE, "C": AQUA, "D": GREY}
for s, g in meal_vol.groupby(meal_vol["segment"].str[0]):
    ax.scatter(g["avg_weekly"] / 1e3, g["cv"], s=60, color=seg_colors[s], edgecolor="white", lw=1.5,
               label=meal_vol.loc[g.index[0], "segment"], zorder=3)
ax.axvline(vol_med / 1e3, color=INK2, lw=1, ls="--"); ax.axhline(cv_med, color=INK2, lw=1, ls="--")
ax.set_xscale("log")
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
ticks = [2, 5, 10, 20, 50]
ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
ax.xaxis.set_minor_locator(NullLocator())
offsets = {1971: (-8, -3), 2490: (-8, -3), 1754: (-8, -3), 2290: (6, -16)}
for mid, r in meal_vol[meal_vol["segment"].str.startswith("A")].nlargest(4, "cv").iterrows():
    ax.annotate(f"{mid} ({r['category']})", (r["avg_weekly"] / 1e3, r["cv"]), xytext=offsets.get(mid, (5, 4)),
                textcoords="offset points", fontsize=8, color=INK, ha="right")
nA = (meal_vol["segment"].str.startswith("A")).sum()
ax.set_title(f"{nA} meals are both high-volume and volatile — prioritize reviewing their buffer levels")
ax.set_xlabel("Avg weekly orders across all centers (thousands, log scale)")
ax.set_ylabel("Volatility (CV = std ÷ mean)")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=4)
save(fig, "06_meal_volatility_matrix.png")
