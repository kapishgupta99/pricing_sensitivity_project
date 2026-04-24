"""
pricing_model.py
----------------
OLS regression models for demand elasticity estimation and revenue
stability prediction.  Uses NumPy/SciPy OLS (no statsmodels dependency).
Exports summary CSVs.
"""

import pandas as pd
import numpy as np
from scipy import stats as sp_stats
import warnings

warnings.filterwarnings("ignore")
np.random.seed(42)

# ---------------------------------------------------------------------------
# NumPy OLS implementation
# ---------------------------------------------------------------------------
class OLSResult:
    """Lightweight OLS result container."""
    def __init__(self, y, X, feature_names):
        self.feature_names = feature_names
        self.nobs = len(y)
        self.k = X.shape[1]

        XtX_inv = np.linalg.pinv(X.T @ X)
        self.params = XtX_inv @ X.T @ y

        self.fitted = X @ self.params
        self.resid = y - self.fitted

        ss_res = np.sum(self.resid ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        self.rsquared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        n, k = self.nobs, self.k
        self.rsquared_adj = 1 - (1 - self.rsquared) * (n - 1) / max(n - k, 1)

        mse = ss_res / max(n - k, 1)
        var_b = mse * np.diag(XtX_inv)
        self.bse = np.sqrt(np.maximum(var_b, 0))

        self.tvalues = np.where(self.bse > 0, self.params / self.bse, 0)
        self.pvalues = 2 * (1 - sp_stats.t.cdf(np.abs(self.tvalues), df=max(n - k, 1)))

        t_crit = sp_stats.t.ppf(0.975, df=max(n - k, 1))
        self.conf_int_lo = self.params - t_crit * self.bse
        self.conf_int_hi = self.params + t_crit * self.bse

    def summary_str(self):
        lines = [
            f"OLS Regression  |  N={self.nobs}  R²={self.rsquared:.4f}  Adj-R²={self.rsquared_adj:.4f}",
            "-" * 75,
            f"{'Variable':<25} {'Coef':>10} {'Std Err':>10} {'t':>8} {'P>|t|':>8} {'[0.025':>10} {'0.975]':>10}",
            "-" * 75,
        ]
        for i, name in enumerate(self.feature_names):
            lines.append(
                f"{name:<25} {self.params[i]:>10.4f} {self.bse[i]:>10.4f} "
                f"{self.tvalues[i]:>8.3f} {self.pvalues[i]:>8.4f} "
                f"{self.conf_int_lo[i]:>10.4f} {self.conf_int_hi[i]:>10.4f}"
            )
        return "\n".join(lines)

    def param_dict(self):
        return dict(zip(self.feature_names, self.params))

    def pval_dict(self):
        return dict(zip(self.feature_names, self.pvalues))


def run_ols(endog, exog, label):
    """Fit OLS with constant, print summary, return OLSResult."""
    df_work = pd.DataFrame(exog).copy()
    df_work["__y__"] = endog.values if hasattr(endog, "values") else endog
    df_work = df_work.replace([np.inf, -np.inf], np.nan).dropna()

    y = df_work["__y__"].values.astype(float)
    feature_names_raw = [c for c in df_work.columns if c != "__y__"]
    X_raw = df_work[feature_names_raw].values.astype(float)

    X = np.column_stack([np.ones(len(y)), X_raw])
    feature_names = ["const"] + feature_names_raw

    result = OLSResult(y, X, feature_names)
    print(f"\n{'='*75}")
    print(f"  MODEL: {label}")
    print(f"{'='*75}")
    print(result.summary_str())
    return result


def model_row(name, result, key_var="PriceChange"):
    params = result.param_dict()
    pvals = result.pval_dict()
    row = {
        "Model": name,
        "R_squared": round(result.rsquared, 4),
        "Adj_R_squared": round(result.rsquared_adj, 4),
        "Observations": int(result.nobs),
    }
    for v in result.feature_names:
        row[f"coef_{v}"] = round(params[v], 6)
        row[f"pval_{v}"] = round(pvals[v], 6)
    if key_var in params:
        row["Elasticity"] = round(params[key_var], 4)
        idx = result.feature_names.index(key_var)
        row["Elasticity_CI_lo"] = round(result.conf_int_lo[idx], 4)
        row["Elasticity_CI_hi"] = round(result.conf_int_hi[idx], 4)
        row["Interpretation"] = (
            f"A 1 pp price increase is associated with a "
            f"{params[key_var]:.4f} pp change in demand."
        )
    return row


# ---------------------------------------------------------------------------
# 1. Load features
# ---------------------------------------------------------------------------
pm = pd.read_csv("product_monthly_features.csv")
pmc = pd.read_csv("product_monthly_by_category.csv")

pm["TransactionCount_lag1"] = pm.groupby("StockCode")["TransactionCount"].shift(1)
pm["AvgOrderSize_lag1"] = pm.groupby("StockCode")["AvgOrderSize"].shift(1)

results_rows = []

# ---------------------------------------------------------------------------
# 2. Model 1 — Overall Demand Elasticity
# ---------------------------------------------------------------------------
m1 = run_ols(
    pm["DemandChange"],
    pm[["PriceChange", "PriceVolatility", "TransactionCount_lag1", "AvgOrderSize_lag1"]],
    "Overall Demand Elasticity",
)
results_rows.append(model_row("Overall Elasticity", m1))

# ---------------------------------------------------------------------------
# 3. Model 2 — Category-Specific Elasticity
# ---------------------------------------------------------------------------
elasticity_rows = []
for cat in ["High", "Medium", "Low"]:
    sub = pmc[pmc["CustomerCategory"] == cat].copy()
    sub["TransactionCount_lag1"] = sub.groupby("StockCode")["TransactionCount"].shift(1)
    sub["AvgOrderSize_lag1"] = sub.groupby("StockCode")["AvgOrderSize"].shift(1)

    mc = run_ols(
        sub["DemandChange"],
        sub[["PriceChange", "PriceVolatility", "TransactionCount_lag1", "AvgOrderSize_lag1"]],
        f"Elasticity — {cat} Customers",
    )
    results_rows.append(model_row(f"Elasticity_{cat}", mc))

    idx = mc.feature_names.index("PriceChange") if "PriceChange" in mc.feature_names else None
    elasticity_rows.append({
        "CustomerCategory": cat,
        "Elasticity": round(mc.param_dict()["PriceChange"], 4) if idx else np.nan,
        "CI_lower": round(mc.conf_int_lo[idx], 4) if idx else np.nan,
        "CI_upper": round(mc.conf_int_hi[idx], 4) if idx else np.nan,
        "R_squared": round(mc.rsquared, 4),
        "p_value": round(mc.pval_dict().get("PriceChange", np.nan), 6),
        "Observations": int(mc.nobs),
    })

# ---------------------------------------------------------------------------
# 4. Model 3 — Revenue Stability Prediction
# ---------------------------------------------------------------------------
m3 = run_ols(
    pm["RevenueStability"],
    pm[["PriceVolatility", "PriceChange", "UniqueCustomers", "TransactionCount"]],
    "Revenue Stability Prediction",
)
results_rows.append(model_row("Revenue Stability", m3, key_var="PriceVolatility"))

# ---------------------------------------------------------------------------
# 5. Export
# ---------------------------------------------------------------------------
results_df = pd.DataFrame(results_rows)
results_df.to_csv("model_results_summary.csv", index=False)
print("\nSaved → model_results_summary.csv")

elast_df = pd.DataFrame(elasticity_rows)
elast_df.to_csv("elasticity_by_category.csv", index=False)
print("Saved → elasticity_by_category.csv")
