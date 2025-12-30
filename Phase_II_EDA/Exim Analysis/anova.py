import pandas as pd
import numpy as np
from statsmodels.formula.api import ols
import statsmodels.api as sm

# -----------------------------
# Load data
# -----------------------------
export_val = pd.read_csv("export_value.csv")
import_val = pd.read_csv("import_value.csv")

for df_ in [export_val, import_val]:
    df_.columns = df_.columns.str.strip().str.lower()

# -----------------------------
# Aggregate yearly mineral-wise values
# -----------------------------
exp_v = (
    export_val
    .groupby(["year", "mineral"])["value_current_month"]
    .sum()
    .reset_index(name="export_value")
)

imp_v = (
    import_val
    .groupby(["year", "mineral"])["value_current_month"]
    .sum()
    .reset_index(name="import_value")
)

# -----------------------------
# Merge export & import
# -----------------------------
df = (
    exp_v.merge(imp_v, on=["year", "mineral"], how="outer")
    .fillna(0)
)

# -----------------------------
# Trade balance
# -----------------------------
df["trade_balance"] = df["export_value"] - df["import_value"]

# -----------------------------
# Count number of months per year–mineral
# -----------------------------
exp_months = (
    export_val
    .groupby(["year", "mineral"])["month"]
    .nunique()
    .reset_index(name="months")
)

imp_months = (
    import_val
    .groupby(["year", "mineral"])["month"]
    .nunique()
    .reset_index(name="months")
)

months_df = (
    exp_months.merge(
        imp_months,
        on=["year", "mineral"],
        how="outer",
        suffixes=("_exp", "_imp")
    )
)

# Take maximum months available (safe for missing trade flows)
months_df["months"] = months_df[["months_exp", "months_imp"]].max(axis=1)
months_df = months_df[["year", "mineral", "months"]]

# Merge month counts
df = df.merge(months_df, on=["year", "mineral"], how="left")

# -----------------------------
# Annualize trade balance
# -----------------------------
df["trade_balance_annualized"] = df["trade_balance"] * (12 / df["months"])

# -----------------------------
# Create time-period factor
# -----------------------------
df["period"] = pd.cut(
    df["year"],
    bins=[2017, 2020, 2023, 2026],
    labels=["Pre-COVID", "COVID & Recovery", "Post-COVID"]
)

# -----------------------------
# Two-way ANOVA (annualized)
# -----------------------------
model = ols(
    "trade_balance_annualized ~ C(mineral) + C(period) + C(mineral):C(period)",
    data=df
).fit()

anova_table = sm.stats.anova_lm(model, typ=2)

print(anova_table)
