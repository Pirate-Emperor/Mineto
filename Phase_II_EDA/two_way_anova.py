# =========================================================
# OPTIMIZED: MINERAL-WISE EXIM + TWO-WAY ANOVA
# (Reduced dimensionality to avoid timeout)
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.formula.api import ols

# -----------------------------
# LOAD DATA
# -----------------------------
exp_v = pd.read_csv("exports_monthly_value.csv")
imp_v = pd.read_csv("imports_monthly_value.csv")

# -----------------------------
# CLEAN NUMERIC
# -----------------------------
def clean_numeric(df):
    df["value_current_month"] = (
        df["value_current_month"].astype(str)
        .str.replace(",", "", regex=False)
        .replace("-", "0")
        .astype(float)
    )
    return df

exp_v = clean_numeric(exp_v)
imp_v = clean_numeric(imp_v)

# -----------------------------
# FINANCIAL YEAR
# -----------------------------
def assign_fy(df):
    df["FY"] = np.where(
        df["month"].isin(["January", "February", "March"]),
        "FY " + (df["year"] - 1).astype(str) + "-" + df["year"].astype(str).str[-2:],
        "FY " + df["year"].astype(str) + "-" + (df["year"] + 1).astype(str).str[-2:]
    )
    return df

exp_v = assign_fy(exp_v)
imp_v = assign_fy(imp_v)

# -----------------------------
# AGGREGATE TO FY × MINERAL
# -----------------------------
exp_fy = exp_v.groupby(["FY", "description"], as_index=False)["value_current_month"].sum()
imp_fy = imp_v.groupby(["FY", "description"], as_index=False)["value_current_month"].sum()

# Merge EXIM
exim = pd.merge(
    exp_fy, imp_fy,
    on=["FY", "description"],
    how="outer",
    suffixes=("_Export", "_Import")
).fillna(0)

# -----------------------------
# EXIM METRICS
# -----------------------------
exim["Trade_Balance"] = exim["value_current_month_Export"] - exim["value_current_month_Import"]
exim["Dependency_Ratio"] = (
    exim["value_current_month_Import"] /
    (exim["value_current_month_Import"] + exim["value_current_month_Export"])
)

# -----------------------------
# SELECT TOP 10 MINERALS (BY TOTAL TRADE)
# -----------------------------
top10 = (
    exim.groupby("description")[
        ["value_current_month_Export", "value_current_month_Import"]
    ].sum().sum(axis=1)
    .sort_values(ascending=False)
    .head(10)
    .index
)

exim_top = exim[exim["description"].isin(top10)].copy()

# -----------------------------
# PERIOD LABEL
# -----------------------------
exim_top["Period"] = exim_top["FY"].apply(
    lambda x: "Pre-COVID" if x <= "FY 2019-20" else "Post-COVID"
)

# -----------------------------
# TWO-WAY ANOVA (Mineral × Trade × Period)
# -----------------------------
anova_df = pd.concat([
    exim_top[["FY", "description", "Period", "value_current_month_Export"]]
        .rename(columns={"value_current_month_Export": "Trade_Value"})
        .assign(Trade="Export"),
    exim_top[["FY", "description", "Period", "value_current_month_Import"]]
        .rename(columns={"value_current_month_Import": "Trade_Value"})
        .assign(Trade="Import")
])

model = ols(
    "Trade_Value ~ C(description) + C(Trade) + C(Period) "
    "+ C(description):C(Trade) + C(Trade):C(Period)",
    data=anova_df
).fit()

anova_table = sm.stats.anova_lm(model, typ=2)

# -----------------------------
# FIGURES
# -----------------------------

# Figure 1: Mineral-wise EXIM decomposition
exim_top.groupby("description")[
    ["value_current_month_Export", "value_current_month_Import"]
].sum().plot(kind="bar")
plt.title("Mineral-wise Import vs Export (Top 10 Minerals)")
plt.ylabel("USD Million")
plt.show()

# Figure 2: Dependency Ratio
exim_top.groupby("description")["Dependency_Ratio"].mean().plot(kind="bar")
plt.title("Average Import Dependency Ratio (Top 10 Minerals)")
plt.ylabel("Dependency Ratio")
plt.show()

# -----------------------------
# OUTPUT
# -----------------------------
print("\nTWO-WAY ANOVA RESULTS (Mineral × Trade × Period):")
print(anova_table)

print("\nSAMPLE EXIM DECOMPOSITION:")
print(exim_top.head())
