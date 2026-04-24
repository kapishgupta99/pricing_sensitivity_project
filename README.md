# Pricing Sensitivity & Demand Response Modeling

## Objective

This project estimates how price adjustments influence demand variability across customer segments using transactional retail data. It builds OLS-based elasticity models, simulates pricing scenarios, and presents trade-off analysis through a polished Excel workbook for data-driven pricing decisions.

## Dataset

- **Source**: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (Kaggle mirror available)
- **Size**: ~1 million transactional records (2009–2011) from a UK online retailer
- **Key columns**: `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`

## Methodology

1. **Data Cleaning**: Remove nulls, cancellations, and invalid rows. Assign customer lifetime-spend categories (High / Medium / Low).
2. **Feature Engineering**: Aggregate to product-month level. Compute price changes, demand changes, rolling price volatility, revenue stability (CV), and lagged transaction features.
3. **OLS Regression**: Estimate overall and category-specific demand elasticity (`DemandChange ~ PriceChange + controls`). A separate model predicts revenue stability from pricing factors.
4. **Scenario Simulation**: Apply elasticity coefficients to five pricing scenarios (−15% to +15%) and project revenue, margin, and stability impacts per customer segment.
5. **Excel Export**: Four-sheet workbook with conditional formatting, charts, and summary tables.

## Key Findings

- [ ] Overall demand elasticity coefficient and statistical significance
- [ ] Comparison of price sensitivity across High / Medium / Low customer categories
- [ ] Which pricing scenario maximises projected revenue vs. margin trade-off
- [ ] Key drivers of revenue stability (volatility, customer breadth, transaction frequency)

## Tech Stack

Python 3.10+, Pandas, NumPy, statsmodels, openpyxl, Excel

## How to Run

Execute scripts sequentially from the project root:

```bash
python data_cleaning.py
python feature_engineering.py
python pricing_model.py
python scenario_analysis.py
python excel_export.py
```

Outputs:
- `cleaned_pricing_data.csv` — cleaned transactional data
- `product_monthly_features.csv` — product-month analytical features
- `product_monthly_by_category.csv` — features by customer category
- `model_results_summary.csv` — regression results
- `elasticity_by_category.csv` — category-level elasticity
- `scenario_results.csv` / `scenario_summary_for_excel.csv` — scenario projections
- `pricing_analysis.xlsx` — final Excel workbook with charts and formatting
