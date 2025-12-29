# =========================================================
# THREE-WAY ANOVA INCLUDING QUANTITY
# Mineral × Trade × Period (DV = Quantity)
# Optimized with Top 10 Minerals
# =========================================================

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.formula.api import ols
import matplotlib.pyplot as plt

# -----------------------------
# LOAD DATA
# -----------------------------
exp_q = pd.read_csv("exports_monthly_quantity.csv")
imp_q = pd.read_csv("imports_monthly_quantity.csv")

# -----------------------------
# CLEAN NUMERIC
# -----------------------------
def clean_numeric(df):
    df["quantity_current_month"] = (
        df["quantity_current_month"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .replace("-", "0")
        .astype(float)
    )
    return df

exp_q = clean_numeric(exp_q)
imp_q = clean_numeric(imp_q)

# -----------------------------
# FINANCIAL YEAR ASSIGNMENT
# -----------------------------
def assign_fy(df):
    df["FY"] = np.where(
        df["month"].isin(["January", "February", "March"]),
        "FY " + (df["year"] - 1).astype(str) + "-" + df["year"].astype(str).str[-2:],
        "FY " + df["year"].astype(str) + "-" + (df["year"] + 1).astype(str).str[-2:]
    )
    return df

exp_q = assign_fy(exp_q)
imp_q = assign_fy(imp_q)

# -----------------------------
# AGGREGATE TO FY × MINERAL
# -----------------------------
exp_fy_q = (
    exp_q.groupby(["FY", "description"], as_index=False)["quantity_current_month"]
    .sum()
    .rename(columns={"quantity_current_month": "Quantity"})
)

imp_fy_q = (
    imp_q.groupby(["FY", "description"], as_index=False)["quantity_current_month"]
    .sum()
    .rename(columns={"quantity_current_month": "Quantity"})
)

# -----------------------------
# SELECT TOP 10 MINERALS (BY TOTAL QUANTITY)
# -----------------------------
top10 = (
    pd.concat([exp_fy_q, imp_fy_q])
    .groupby("description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .index
)

exp_fy_q = exp_fy_q[exp_fy_q["description"].isin(top10)].copy()
imp_fy_q = imp_fy_q[imp_fy_q["description"].isin(top10)].copy()

# -----------------------------
# PERIOD LABEL
# -----------------------------
def period_label(fy):
    return "Pre-COVID" if fy <= "FY 2019-20" else "Post-COVID"

exp_fy_q["Period"] = exp_fy_q["FY"].apply(period_label)
imp_fy_q["Period"] = imp_fy_q["FY"].apply(period_label)

# -----------------------------
# BUILD ANOVA DATAFRAME
# -----------------------------
anova_q = pd.concat([
    exp_fy_q.assign(Trade="Export"),
    imp_fy_q.assign(Trade="Import")
])

# -----------------------------
# THREE-WAY ANOVA MODEL (QUANTITY)
# -----------------------------
model_q = ols(
    "Quantity ~ C(description) + C(Trade) + C(Period) "
    "+ C(description):C(Trade) "
    "+ C(description):C(Period) "
    "+ C(Trade):C(Period)",
    data=anova_q
).fit()

anova_quantity = sm.stats.anova_lm(model_q, typ=2)

# -----------------------------
# FIGURE: IMPORT vs EXPORT QUANTITY (TOP 10)
# -----------------------------
anova_q.groupby(["description", "Trade"])["Quantity"].mean().unstack().plot(kind="bar")
plt.title("Average Import vs Export Quantity (Top 10 Minerals)")
plt.ylabel("Quantity")
plt.show()

# -----------------------------
# OUTPUT RESULTS
# -----------------------------
print("\nTHREE-WAY ANOVA RESULTS (DV = Quantity):")
print(anova_quantity)

print("\nSAMPLE DATA USED FOR ANOVA:")
print(anova_q.head())
