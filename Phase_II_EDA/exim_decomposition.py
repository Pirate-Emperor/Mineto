# =========================================================
# MINERAL-WISE EXIM DECOMPOSITION + TWO-WAY ANOVA
# DGCI&S | Critical Minerals | FY 2017–18 onwards
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.formula.api import ols

# -----------------------------
# 1. LOAD DATA
# -----------------------------
exp_v = pd.read_csv("exports_monthly_value.csv")
imp_v = pd.read_csv("imports_monthly_value.csv")

# -----------------------------
# 2. CLEAN NUMERIC
# -----------------------------
def clean_numeric(df, col):
    df[col] = (
        df[col].astype(str)
        .str.replace(",", "", regex=False)
        .replace("-", "0")
        .astype(float)
    )
    return df

exp_v = clean_numeric(exp_v, "value_current_month")
imp_v = clean_numeric(imp_v, "value_current_month")

# -----------------------------
# 3. FINANCIAL YEAR ASSIGNMENT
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
# 4. MINERAL-WISE FY AGGREGATION
# -----------------------------
exp_mineral_fy = (
    exp_v.groupby(["FY", "description"])["value_current_month"]
    .sum()
    .reset_index()
    .rename(columns={"value_current_month": "Export_Value"})
)

imp_mineral_fy = (
    imp_v.groupby(["FY", "description"])["value_current_month"]
    .sum()
    .reset_index()
    .rename(columns={"value_current_month": "Import_Value"})
)

# Merge
exim = pd.merge(
    exp_mineral_fy,
    imp_mineral_fy,
    on=["FY", "description"],
    how="outer"
).fillna(0)

# -----------------------------
# 5. EXIM DECOMPOSITION
# -----------------------------
exim["Trade_Balance"] = exim["Export_Value"] - exim["Import_Value"]
exim["Dependency_Ratio"] = np.where(
    (exim["Export_Value"] + exim["Import_Value"]) > 0,
    exim["Import_Value"] / (exim["Export_Value"] + exim["Import_Value"]),
    np.nan
)

# -----------------------------
# 6. PERIOD LABEL
# -----------------------------
exim["Period"] = exim["FY"].apply(
    lambda x: "Pre-COVID" if x <= "FY 2019-20" else "Post-COVID"
)

# -----------------------------
# 7. TWO-WAY ANOVA: Mineral × Trade × Period
# -----------------------------
anova_df = pd.concat([
    exim[["FY", "description", "Period", "Export_Value"]]
        .rename(columns={"Export_Value": "Trade_Value"})
        .assign(Trade="Export"),
    exim[["FY", "description", "Period", "Import_Value"]]
        .rename(columns={"Import_Value": "Trade_Value"})
        .assign(Trade="Import")
])

model = ols(
    "Trade_Value ~ C(description) + C(Trade) + C(Period) "
    "+ C(description):C(Trade) "
    "+ C(description):C(Period) "
    "+ C(Trade):C(Period)",
    data=anova_df
).fit()

anova_table = sm.stats.anova_lm(model, typ=2)

# -----------------------------
# 8. FIGURES
# -----------------------------

# Top 10 Minerals by Total Trade Value
top_minerals = (
    exim.groupby("description")[["Export_Value", "Import_Value"]]
    .sum()
    .sum(axis=1)
    .sort_values(ascending=False)
    .head(10)
)

plt.figure()
top_minerals.plot(kind="bar")
plt.title("Top 10 Critical Minerals by Total Trade Value")
plt.ylabel("USD Million")
plt.show()

# Dependency Ratio Distribution
plt.figure()
exim["Dependency_Ratio"].dropna().hist(bins=20)
plt.title("Distribution of Import Dependency Ratios")
plt.xlabel("Dependency Ratio")
plt.show()

# -----------------------------
# 9. OUTPUT KEY TABLES
# -----------------------------
print("\nTWO-WAY ANOVA RESULTS (Mineral × Trade × Period):")
print(anova_table)

print("\nTOP 10 MINERALS BY TRADE VALUE:")
print(top_minerals)

print("\nSAMPLE EXIM DECOMPOSITION (First 10 rows):")
print(exim.head(10))
