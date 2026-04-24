"""
scenario_analysis.py
--------------------
Simulate 5 pricing scenarios using estimated elasticity coefficients.
Export scenario_results.csv and scenario_summary_for_excel.csv.
"""

import pandas as pd
import numpy as np

np.random.seed(42)

# ---------------------------------------------------------------------------
# 1. Load model outputs & baseline data
# ---------------------------------------------------------------------------
model_results = pd.read_csv("model_results_summary.csv")
elast_cat = pd.read_csv("elasticity_by_category.csv")
pm = pd.read_csv("product_monthly_features.csv")

# Current baseline values (last available month averages across products)
pm_sorted = pm.sort_values("YearMonth")
last_month = pm_sorted["YearMonth"].max()
baseline = pm_sorted[pm_sorted["YearMonth"] == last_month]

avg_price = baseline["AvgPrice"].mean()
avg_quantity = baseline["TotalQuantity"].mean()
avg_revenue = baseline["TotalRevenue"].mean()
base_margin_rate = 0.40  # 40 % gross margin assumption

# Overall elasticity
overall_row = model_results[model_results["Model"] == "Overall Elasticity"].iloc[0]
overall_elasticity = overall_row.get("Elasticity", -0.5)

# Revenue stability model coefficients
stability_row = model_results[model_results["Model"] == "Revenue Stability"].iloc[0]
stab_coef_price_vol = stability_row.get("coef_PriceVolatility", 0)
stab_coef_price_chg = stability_row.get("coef_PriceChange", 0)
stab_intercept = stability_row.get("coef_const", 0)

# Category elasticities
cat_elast = dict(zip(elast_cat["CustomerCategory"], elast_cat["Elasticity"]))

# ---------------------------------------------------------------------------
# 2. Define scenarios
# ---------------------------------------------------------------------------
scenarios = [
    ("Aggressive Cut",      -0.15),
    ("Moderate Cut",        -0.07),
    ("Status Quo",           0.00),
    ("Moderate Increase",    0.07),
    ("Aggressive Increase",  0.15),
]

# ---------------------------------------------------------------------------
# 3. Compute projections
# ---------------------------------------------------------------------------
rows = []

for label, pchg in scenarios:
    for segment, elast in [("Overall", overall_elasticity)] + [(k, v) for k, v in cat_elast.items()]:
        demand_chg = elast * pchg  # linear approximation
        proj_price = avg_price * (1 + pchg)
        proj_qty = avg_quantity * (1 + demand_chg)
        proj_revenue = proj_price * proj_qty
        base_revenue = avg_price * avg_quantity
        rev_vs_baseline = (proj_revenue - base_revenue) / base_revenue if base_revenue else 0

        proj_margin = proj_revenue * base_margin_rate
        base_margin = base_revenue * base_margin_rate
        margin_vs_baseline = (proj_margin - base_margin) / base_margin if base_margin else 0

        # Stability score (lower = more stable)
        stability_score = stab_intercept + stab_coef_price_chg * pchg + stab_coef_price_vol * abs(pchg)

        rows.append({
            "Scenario": label,
            "Segment": segment,
            "PriceChangePct": round(pchg * 100, 1),
            "ElasticityUsed": round(elast, 4),
            "ProjectedDemandChangePct": round(demand_chg * 100, 2),
            "ProjectedRevenue": round(proj_revenue, 2),
            "RevenueVsBaseline": round(rev_vs_baseline * 100, 2),
            "ProjectedMargin": round(proj_margin, 2),
            "MarginVsBaseline": round(margin_vs_baseline * 100, 2),
            "StabilityScore": round(stability_score, 4),
        })

results = pd.DataFrame(rows)
results.to_csv("scenario_results.csv", index=False)
print(f"Saved → scenario_results.csv  ({len(results)} rows)")

# ---------------------------------------------------------------------------
# 4. Pivoted summary for Excel charting
# ---------------------------------------------------------------------------
metrics = ["ProjectedDemandChangePct", "ProjectedRevenue",
           "RevenueVsBaseline", "ProjectedMargin",
           "MarginVsBaseline", "StabilityScore"]

pivot_parts = []
for metric in metrics:
    piv = results.pivot(index="Segment", columns="Scenario", values=metric)
    piv = piv[["Aggressive Cut", "Moderate Cut", "Status Quo",
               "Moderate Increase", "Aggressive Increase"]]
    piv.columns = [f"{metric}__{sc}" for sc in piv.columns]
    pivot_parts.append(piv)

summary_wide = pd.concat(pivot_parts, axis=1).reset_index()
summary_wide.to_csv("scenario_summary_for_excel.csv", index=False)
print(f"Saved → scenario_summary_for_excel.csv")
