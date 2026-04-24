"""
data_cleaning.py
----------------
Load the Online Retail II dataset (or generate synthetic equivalent),
clean it, engineer base columns, and export cleaned_pricing_data.csv.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

# ---------------------------------------------------------------------------
# 1. Load or generate data
# ---------------------------------------------------------------------------
RAW_FILE = "online_retail_II.xlsx"

if os.path.exists(RAW_FILE):
    print(f"Loading {RAW_FILE} ...")
    df = pd.concat(pd.read_excel(RAW_FILE, sheet_name=None), ignore_index=True)
else:
    print("Dataset not found — generating synthetic transactional data ...")
    N = 200_000
    rng = np.random.default_rng(42)

    customers = np.arange(1000, 5500)
    stock_codes = [f"S{str(i).zfill(4)}" for i in range(1, 301)]
    descriptions = {sc: f"Product {sc}" for sc in stock_codes}
    countries = np.array(
        ["United Kingdom"] * 70 + ["Germany"] * 8 + ["France"] * 7
        + ["EIRE"] * 5 + ["Spain"] * 3 + ["Netherlands"] * 3
        + ["Belgium"] * 2 + ["Switzerland"] * 2
    )

    start = pd.Timestamp("2009-12-01")
    end = pd.Timestamp("2011-12-09")
    date_range_days = (end - start).days

    invoice_dates = start + pd.to_timedelta(
        rng.integers(0, date_range_days, size=N), unit="D"
    )
    invoice_dates += pd.to_timedelta(rng.integers(8, 18, size=N), unit="h")

    chosen_stocks = rng.choice(stock_codes, size=N)
    base_prices = {sc: round(rng.uniform(0.5, 25.0), 2) for sc in stock_codes}

    prices = np.array([base_prices[sc] for sc in chosen_stocks])
    # Add time-varying noise to prices (±20 %)
    prices = prices * (1 + rng.normal(0, 0.08, size=N))
    prices = np.round(np.clip(prices, 0.1, 100.0), 2)

    quantities = rng.integers(1, 50, size=N)

    # Sprinkle ~5 % cancelled invoices
    n_cancelled = int(N * 0.05)
    cancel_idx = rng.choice(N, size=n_cancelled, replace=False)

    invoices = np.array([f"{i}" for i in rng.integers(536000, 600000, size=N)])
    invoices[cancel_idx] = np.array([f"C{inv}" for inv in invoices[cancel_idx]])
    quantities[cancel_idx] = -np.abs(quantities[cancel_idx])

    # Sprinkle ~8 % null Customer IDs
    cust_ids = rng.choice(customers, size=N).astype(float)
    null_idx = rng.choice(N, size=int(N * 0.08), replace=False)
    cust_ids[null_idx] = np.nan

    df = pd.DataFrame({
        "Invoice": invoices,
        "StockCode": chosen_stocks,
        "Description": [descriptions[sc] for sc in chosen_stocks],
        "Quantity": quantities,
        "InvoiceDate": invoice_dates,
        "Price": prices,
        "Customer ID": cust_ids,
        "Country": rng.choice(countries, size=N),
    })

print(f"Raw rows: {len(df):,}")

# ---------------------------------------------------------------------------
# 2. Clean
# ---------------------------------------------------------------------------
df = df.dropna(subset=["Customer ID"])
print(f"After dropping null Customer ID: {len(df):,}")

# Remove cancelled orders (invoice starts with 'C')
df = df[~df["Invoice"].astype(str).str.startswith("C")]
print(f"After removing cancellations: {len(df):,}")

# Filter positive Quantity and Price
df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
print(f"After filtering Qty>0 & Price>0: {len(df):,}")

# ---------------------------------------------------------------------------
# 3. Derived columns
# ---------------------------------------------------------------------------
df["TotalRevenue"] = (df["Quantity"] * df["Price"]).round(2)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)

# Customer lifetime spend categories
cust_spend = df.groupby("Customer ID")["TotalRevenue"].sum()
q80 = cust_spend.quantile(0.80)
q50 = cust_spend.quantile(0.50)

def categorize(cid):
    s = cust_spend.get(cid, 0)
    if s >= q80:
        return "High"
    elif s >= q50:
        return "Medium"
    else:
        return "Low"

df["CustomerCategory"] = df["Customer ID"].map(categorize)

# ---------------------------------------------------------------------------
# 4. Export
# ---------------------------------------------------------------------------
df.to_csv("cleaned_pricing_data.csv", index=False)
print("\n=== Cleaned Data Stats ===")
print(f"  Rows:             {len(df):,}")
print(f"  Unique products:  {df['StockCode'].nunique():,}")
print(f"  Unique customers: {df['Customer ID'].nunique():,.0f}")
print(f"  Date range:       {df['InvoiceDate'].min().date()} to {df['InvoiceDate'].max().date()}")
print(f"  Customer categories: {df['CustomerCategory'].value_counts().to_dict()}")
print("Saved → cleaned_pricing_data.csv")
