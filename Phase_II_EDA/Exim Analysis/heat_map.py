# Time-varying Dependency Ratios + Link with Trade Balance & Price Inflation

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------ Load data ------------------
export_qty = pd.read_csv("export_quantity.csv")
import_qty = pd.read_csv("import_quantity.csv")
export_val = pd.read_csv("export_value.csv")
import_val = pd.read_csv("import_value.csv")

for df in [export_qty, import_qty, export_val, import_val]:
    df.columns = df.columns.str.strip().str.lower()

# ------------------ Effective quantity logic ------------------
def effective_qty(row):
    return row["quantity_previous_month"] if row["year"] == 2017 else row["quantity_current_month"]

export_qty["effective_qty"] = export_qty.apply(effective_qty, axis=1)
import_qty["effective_qty"] = import_qty.apply(effective_qty, axis=1)

# ------------------ Year-wise dependency ratio ------------------
exp_y = export_qty.groupby(["year", "mineral"])["effective_qty"].sum().reset_index()
imp_y = import_qty.groupby(["year", "mineral"])["effective_qty"].sum().reset_index()

dep = pd.merge(exp_y, imp_y, on=["year", "mineral"], how="outer", suffixes=("_exp", "_imp")).fillna(0)
dep["dependency_ratio"] = dep["effective_qty_imp"] / (
    dep["effective_qty_imp"] + dep["effective_qty_exp"] + 1e-9
)

# Pivot for heatmap
heatmap_data = dep.pivot(index="mineral", columns="year", values="dependency_ratio")

# ------------------ Plot Heatmap ------------------
plt.figure(figsize=(14, 8))
plt.imshow(heatmap_data, aspect="auto")
plt.colorbar(label="Import Dependency Ratio")
plt.yticks(range(len(heatmap_data.index)), heatmap_data.index)
plt.xticks(range(len(heatmap_data.columns)), heatmap_data.columns, rotation=45)
plt.title("Year-wise Import Dependency Ratio Heatmap (2017–Present)")
plt.show()

# ------------------ Trade balance (value-based) ------------------
exp_val_y = export_val.groupby(["year", "mineral"])["value_current_month"].sum().reset_index()
imp_val_y = import_val.groupby(["year", "mineral"])["value_current_month"].sum().reset_index()

trade_val = pd.merge(exp_val_y, imp_val_y, on=["year", "mineral"], how="outer",
                     suffixes=("_exp", "_imp")).fillna(0)
trade_val["trade_balance"] = trade_val["value_current_month_exp"] - trade_val["value_current_month_imp"]

# ------------------ Approximate price proxy ------------------
price_proxy = pd.merge(dep, trade_val, on=["year", "mineral"], how="inner")
price_proxy["unit_import_price"] = (
    import_val.groupby(["year", "mineral"])["value_current_month"].sum().values /
    import_qty.groupby(["year", "mineral"])["effective_qty"].sum().values
)

# ------------------ Scatter: Dependency vs Trade Balance ------------------
plt.figure()
plt.scatter(price_proxy["dependency_ratio"], price_proxy["trade_balance"])
plt.xlabel("Dependency Ratio")
plt.ylabel("Trade Balance (Value)")
plt.title("Dependency Ratio vs Trade Balance")
plt.show()

# ------------------ Scatter: Dependency vs Import Price ------------------
plt.figure()
plt.scatter(price_proxy["dependency_ratio"], price_proxy["unit_import_price"])
plt.xlabel("Dependency Ratio")
plt.ylabel("Unit Import Price (Proxy)")
plt.title("Dependency Ratio vs Import Price Inflation")
plt.show()
