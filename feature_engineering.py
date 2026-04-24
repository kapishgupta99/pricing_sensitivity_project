"""
feature_engineering.py
----------------------
Build product-month level analytical features and a customer-category
breakdown version for pricing / demand elasticity modelling.
"""

import pandas as pd
import numpy as np

np.random.seed(42)

# ---------------------------------------------------------------------------
# 1. Load cleaned data
# ---------------------------------------------------------------------------
df = pd.read_csv("cleaned_pricing_data.csv", parse_dates=["InvoiceDate"])
print(f"Loaded {len(df):,} rows")

# ---------------------------------------------------------------------------
# 2. Product-month aggregation
# ---------------------------------------------------------------------------
def build_features(group_cols, src):
    """Aggregate transaction data to the granularity defined by group_cols."""
    agg = src.groupby(group_cols).agg(
        AvgPrice=("Price", "mean"),
        TotalQuantity=("Quantity", "sum"),
        TotalRevenue=("TotalRevenue", "sum"),
        UniqueCustomers=("Customer ID", "nunique"),
        TransactionCount=("Invoice", "nunique"),
    ).reset_index()

    agg["AvgOrderSize"] = agg["TotalQuantity"] / agg["TransactionCount"]

    # Sort for lag / rolling calculations
    sort_cols = [c for c in group_cols if c != "YearMonth"] + ["YearMonth"]
    agg = agg.sort_values(sort_cols).reset_index(drop=True)

    # Group key for lag/rolling (everything except YearMonth)
    id_cols = [c for c in group_cols if c != "YearMonth"]
    if not id_cols:
        id_cols = ["StockCode"]

    # Percentage changes (lag-1)
    agg["PriceChange"] = agg.groupby(id_cols)["AvgPrice"].pct_change()
    agg["DemandChange"] = agg.groupby(id_cols)["TotalQuantity"].pct_change()

    # Rolling 3-month std of AvgPrice
    agg["PriceVolatility"] = (
        agg.groupby(id_cols)["AvgPrice"]
        .transform(lambda x: x.rolling(3, min_periods=2).std())
    )

    # Rolling 3-month CV of TotalRevenue
    roll_mean = agg.groupby(id_cols)["TotalRevenue"].transform(
        lambda x: x.rolling(3, min_periods=2).mean()
    )
    roll_std = agg.groupby(id_cols)["TotalRevenue"].transform(
        lambda x: x.rolling(3, min_periods=2).std()
    )
    agg["RevenueStability"] = roll_std / roll_mean.replace(0, np.nan)

    return agg

# --- Product-month level ---
pm = build_features(["StockCode", "YearMonth"], df)

# Filter to products with >= 6 months of data
month_counts = pm.groupby("StockCode")["YearMonth"].count()
valid_products = month_counts[month_counts >= 6].index
pm = pm[pm["StockCode"].isin(valid_products)].reset_index(drop=True)

print(f"Product-month rows (>=6 months history): {len(pm):,}")
print(f"Unique products kept: {pm['StockCode'].nunique():,}")

pm.to_csv("product_monthly_features.csv", index=False)
print("Saved → product_monthly_features.csv")

# --- Product-month-category level ---
pmc = build_features(["StockCode", "YearMonth", "CustomerCategory"], df)

# Keep same valid products
pmc = pmc[pmc["StockCode"].isin(valid_products)].reset_index(drop=True)

print(f"\nProduct-month-category rows: {len(pmc):,}")
pmc.to_csv("product_monthly_by_category.csv", index=False)
print("Saved → product_monthly_by_category.csv")
