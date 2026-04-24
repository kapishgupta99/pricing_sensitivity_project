"""
excel_export.py
---------------
Create a polished Excel workbook (pricing_analysis.xlsx) with four sheets:
  1. Scenario Comparison
  2. Category Elasticity
  3. Margin Sensitivity
  4. Model Summary
"""

import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side, numbers
from openpyxl.chart import BarChart, Reference
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule

np.random.seed(42)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
HEADER_FONT = Font(name="Arial", bold=True, size=11, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="2F5496")
SUBHEADER_FILL = PatternFill("solid", fgColor="D6E4F0")
SUBHEADER_FONT = Font(name="Arial", bold=True, size=10)
BODY_FONT = Font(name="Arial", size=10)
GREEN_FILL = PatternFill("solid", fgColor="C6EFCE")
RED_FILL = PatternFill("solid", fgColor="FFC7CE")
THIN_BORDER = Border(
    left=Side(style="thin"), right=Side(style="thin"),
    top=Side(style="thin"), bottom=Side(style="thin"),
)
PCT_FMT = '0.00"%"'
NUM_FMT = '#,##0.00'


def style_header_row(ws, row, max_col):
    for col in range(1, max_col + 1):
        c = ws.cell(row=row, column=col)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = THIN_BORDER


def style_body(ws, start_row, end_row, max_col):
    for r in range(start_row, end_row + 1):
        for col in range(1, max_col + 1):
            c = ws.cell(row=r, column=col)
            c.font = BODY_FONT
            c.border = THIN_BORDER
            c.alignment = Alignment(horizontal="center")


def auto_width(ws, max_col, min_width=12, max_width=22):
    for col in range(1, max_col + 1):
        ws.column_dimensions[get_column_letter(col)].width = min(
            max(min_width, max(len(str(ws.cell(row=r, column=col).value or ""))
                                for r in range(1, ws.max_row + 1)) + 3),
            max_width,
        )


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
results = pd.read_csv("scenario_results.csv")
elast_cat = pd.read_csv("elasticity_by_category.csv")
model_results = pd.read_csv("model_results_summary.csv")

wb = Workbook()

# ===================================================================
# SHEET 1 — Scenario Comparison
# ===================================================================
ws1 = wb.active
ws1.title = "Scenario Comparison"

overall = results[results["Segment"] == "Overall"].copy()
overall = overall.sort_values("PriceChangePct").reset_index(drop=True)

headers = ["Scenario", "Price Change %", "Demand Change %",
           "Projected Revenue", "Revenue vs Baseline %",
           "Projected Margin", "Margin vs Baseline %", "Stability Score"]
ws1.append(headers)
style_header_row(ws1, 1, len(headers))

for _, row in overall.iterrows():
    ws1.append([
        row["Scenario"],
        row["PriceChangePct"],
        row["ProjectedDemandChangePct"],
        row["ProjectedRevenue"],
        row["RevenueVsBaseline"],
        row["ProjectedMargin"],
        row["MarginVsBaseline"],
        row["StabilityScore"],
    ])

data_end = ws1.max_row
style_body(ws1, 2, data_end, len(headers))

# Conditional formatting on revenue & margin vs baseline columns (E, G)
for col_letter in ["E", "G"]:
    for r in range(2, data_end + 1):
        cell = ws1[f"{col_letter}{r}"]
        try:
            val = float(cell.value) if cell.value is not None else 0
        except (ValueError, TypeError):
            val = 0
        cell.fill = GREEN_FILL if val >= 0 else RED_FILL

# Grouped bar chart — projected revenue by scenario
chart1 = BarChart()
chart1.type = "col"
chart1.title = "Projected Revenue by Scenario"
chart1.y_axis.title = "Revenue"
chart1.x_axis.title = "Scenario"
chart1.style = 10
chart1.width = 18
chart1.height = 12
data_ref = Reference(ws1, min_col=4, min_row=1, max_row=data_end, max_col=4)
cats_ref = Reference(ws1, min_col=1, min_row=2, max_row=data_end)
chart1.add_data(data_ref, titles_from_data=True)
chart1.set_categories(cats_ref)
chart1.shape = 4
ws1.add_chart(chart1, "A" + str(data_end + 3))

auto_width(ws1, len(headers))

# ===================================================================
# SHEET 2 — Category Elasticity
# ===================================================================
ws2 = wb.create_sheet("Category Elasticity")

headers2 = ["Customer Category", "Elasticity", "CI Lower", "CI Upper",
            "R²", "p-value", "Observations"]
ws2.append(headers2)
style_header_row(ws2, 1, len(headers2))

for _, row in elast_cat.iterrows():
    ws2.append([
        row["CustomerCategory"],
        row["Elasticity"],
        row["CI_lower"],
        row["CI_upper"],
        row["R_squared"],
        row["p_value"],
        int(row["Observations"]),
    ])

style_body(ws2, 2, ws2.max_row, len(headers2))

# Bar chart
chart2 = BarChart()
chart2.type = "col"
chart2.title = "Price Elasticity by Customer Category"
chart2.y_axis.title = "Elasticity Coefficient"
chart2.style = 10
chart2.width = 14
chart2.height = 10
data_ref2 = Reference(ws2, min_col=2, min_row=1, max_row=ws2.max_row, max_col=2)
cats_ref2 = Reference(ws2, min_col=1, min_row=2, max_row=ws2.max_row)
chart2.add_data(data_ref2, titles_from_data=True)
chart2.set_categories(cats_ref2)
ws2.add_chart(chart2, "A" + str(ws2.max_row + 3))

auto_width(ws2, len(headers2))

# ===================================================================
# SHEET 3 — Margin Sensitivity
# ===================================================================
ws3 = wb.create_sheet("Margin Sensitivity")

categories = ["Overall", "High", "Medium", "Low"]
scenario_order = ["Aggressive Cut", "Moderate Cut", "Status Quo",
                  "Moderate Increase", "Aggressive Increase"]

# Build matrix
ws3.append(["Scenario"] + categories)
style_header_row(ws3, 1, len(categories) + 1)

for sc in scenario_order:
    row_vals = [sc]
    for seg in categories:
        val = results.loc[(results["Scenario"] == sc) & (results["Segment"] == seg), "ProjectedMargin"]
        row_vals.append(round(float(val.iloc[0]), 2) if len(val) else "")
    ws3.append(row_vals)

style_body(ws3, 2, ws3.max_row, len(categories) + 1)

# Color-scale conditional formatting on data cells
for col in range(2, len(categories) + 2):
    col_letter = get_column_letter(col)
    cell_range = f"{col_letter}2:{col_letter}{ws3.max_row}"
    ws3.conditional_formatting.add(
        cell_range,
        ColorScaleRule(
            start_type="min", start_color="F8696B",
            mid_type="percentile", mid_value=50, mid_color="FFEB84",
            end_type="max", end_color="63BE7B",
        ),
    )

auto_width(ws3, len(categories) + 1)

# ===================================================================
# SHEET 4 — Model Summary
# ===================================================================
ws4 = wb.create_sheet("Model Summary")

display_cols = ["Model", "R_squared", "Adj_R_squared", "Observations"]
# Add coefficient columns that exist
coef_cols = [c for c in model_results.columns if c.startswith("coef_") or c.startswith("pval_")]
extra = ["Elasticity", "Elasticity_CI_lo", "Elasticity_CI_hi", "Interpretation"]
all_cols = display_cols + coef_cols + [e for e in extra if e in model_results.columns]

ws4.append(all_cols)
style_header_row(ws4, 1, len(all_cols))

for _, row in model_results.iterrows():
    ws4.append([row.get(c, "") for c in all_cols])

style_body(ws4, 2, ws4.max_row, len(all_cols))
auto_width(ws4, len(all_cols), max_width=30)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
OUT = "pricing_analysis.xlsx"
wb.save(OUT)
print(f"Saved → {OUT}")
