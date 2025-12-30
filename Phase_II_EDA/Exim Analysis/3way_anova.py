import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.formula.api import ols

# -----------------------------
# Load datasets
# -----------------------------
export_qty = pd.read_csv("export_quantity.csv")
import_qty = pd.read_csv("import_quantity.csv")
export_val = pd.read_csv("export_value.csv")
import_val = pd.read_csv("import_value.csv")

# Standardize columns
for df_ in [export_qty, import_qty, export_val, import_val]:
    df_.columns = df_.columns.str.strip().str.lower()

# -----------------------------
# Effective quantity logic
# -----------------------------
def effective_qty(row):
    return row["quantity_previous_month"] if row["year"] == 2017 else row["quantity_current_month"]

export_qty["effective_qty"] = export_qty.apply(effective_qty, axis=1)
import_qty["effective_qty"] = import_qty.apply(effective_qty, axis=1)

# -----------------------------
# Aggregate yearly mineral-wise quantities
# -----------------------------
exp_q = (
    export_qty
    .groupby(["year", "mineral"])["effective_qty"]
    .sum()
    .reset_index(name="qty_exp")
)

imp_q = (
    import_qty
    .groupby(["year", "mineral"])["effective_qty"]
    .sum()
    .reset_index(name="qty_imp")
)

# -----------------------------
# Aggregate yearly mineral-wise values
# -----------------------------
exp_v = (
    export_val
    .groupby(["year", "mineral"])["value_current_month"]
    .sum()
    .reset_index(name="val_exp")
)

imp_v = (
    import_val
    .groupby(["year", "mineral"])["value_current_month"]
    .sum()
    .reset_index(name="val_imp")
)

# -----------------------------
# Merge everything
# -----------------------------
df = (
    exp_q.merge(imp_q, on=["year", "mineral"], how="outer")
         .merge(exp_v, on=["year", "mineral"], how="outer")
         .merge(imp_v, on=["year", "mineral"], how="outer")
         .fillna(0)
)

# -----------------------------
# Raw trade balance
# -----------------------------
df["trade_balance"] = df["val_exp"] - df["val_imp"]

# -----------------------------
# Count months per year–mineral (value data)
# -----------------------------
exp_months = (
    export_val
    .groupby(["year", "mineral"])["month"]
    .nunique()
    .reset_index(name="months_exp")
)

imp_months = (
    import_val
    .groupby(["year", "mineral"])["month"]
    .nunique()
    .reset_index(name="months_imp")
)

months_df = (
    exp_months.merge(imp_months, on=["year", "mineral"], how="outer")
)

months_df["months"] = months_df[["months_exp", "months_imp"]].max(axis=1)
months_df = months_df[["year", "mineral", "months"]]

# Merge month counts
df = df.merge(months_df, on=["year", "mineral"], how="left")

# -----------------------------
# Annualize trade balance
# -----------------------------
df["trade_balance_annualized"] = df["trade_balance"] * (12 / df["months"])

# -----------------------------
# Time periods
# -----------------------------
df["period"] = pd.cut(
    df["year"],
    bins=[2017, 2020, 2023, 2026],
    labels=["Pre-COVID", "COVID & Recovery", "Post-COVID"]
)

# -----------------------------
# Quantity classification (tertiles)
# -----------------------------
df["total_qty"] = df["qty_exp"] + df["qty_imp"]

df["qty_class"] = pd.qcut(
    df["total_qty"],
    q=3,
    labels=["Low-Quantity", "Mid-Quantity", "High-Quantity"]
)

# -----------------------------
# Three-way ANOVA (annualized)
# -----------------------------
model = ols(
    "trade_balance_annualized ~ C(mineral) * C(period) * C(qty_class)",
    data=df
).fit()

anova_3way = sm.stats.anova_lm(model, typ=2)

print(anova_3way)
