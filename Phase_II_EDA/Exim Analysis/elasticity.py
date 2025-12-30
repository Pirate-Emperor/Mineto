# Elasticity of Trade Balance w.r.t Import Prices
# Using log-log regression: ln(|Trade Balance|) ~ ln(Unit Import Price)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# ------------------ Load data ------------------
export_qty = pd.read_csv("export_quantity.csv")
import_qty = pd.read_csv("import_quantity.csv")
export_val = pd.read_csv("export_value.csv")
import_val = pd.read_csv("import_value.csv")

for df in [export_qty, import_qty, export_val, import_val]:
    df.columns = df.columns.str.strip().str.lower()

# ------------------ Effective quantity ------------------
def effective_qty(row):
    return row["quantity_previous_month"] if row["year"] == 2017 else row["quantity_current_month"]

export_qty["effective_qty"] = export_qty.apply(effective_qty, axis=1)
import_qty["effective_qty"] = import_qty.apply(effective_qty, axis=1)

# ------------------ Aggregate year–mineral ------------------
exp_q = export_qty.groupby(["year", "mineral"])["effective_qty"].sum().reset_index()
imp_q = import_qty.groupby(["year", "mineral"])["effective_qty"].sum().reset_index()
exp_v = export_val.groupby(["year", "mineral"])["value_current_month"].sum().reset_index()
imp_v = import_val.groupby(["year", "mineral"])["value_current_month"].sum().reset_index()

df = exp_q.merge(imp_q, on=["year","mineral"], how="outer", suffixes=("_exp","_imp")) \
          .merge(exp_v, on=["year","mineral"], how="outer") \
          .merge(imp_v, on=["year","mineral"], how="outer", suffixes=("_exp","_imp")) \
          .fillna(0)

# ------------------ Construct variables ------------------
df["trade_balance"] = df["value_current_month_exp"] - df["value_current_month_imp"]
df["unit_import_price"] = np.where(
    df["effective_qty_imp"] > 0,
    df["value_current_month_imp"] / df["effective_qty_imp"],
    np.nan
)

# Keep only deficit observations (economically meaningful)
elastic_df = df[(df["trade_balance"] < 0) & (df["unit_import_price"] > 0)].copy()

elastic_df["ln_deficit"] = np.log(np.abs(elastic_df["trade_balance"]))
elastic_df["ln_price"] = np.log(elastic_df["unit_import_price"])

# ------------------ Elasticity estimation ------------------
slope, intercept, r_value, p_value, std_err = linregress(
    elastic_df["ln_price"],
    elastic_df["ln_deficit"]
)

# ------------------ Plot ------------------
plt.figure()
plt.scatter(elastic_df["ln_price"], elastic_df["ln_deficit"], alpha=0.6)
plt.plot(
    elastic_df["ln_price"],
    intercept + slope * elastic_df["ln_price"]
)
plt.xlabel("ln(Unit Import Price)")
plt.ylabel("ln(|Trade Deficit|)")
plt.title("Elasticity of Trade Deficit w.r.t Import Price")
plt.show()

print(slope)
print(r_value)
print(p_value)
