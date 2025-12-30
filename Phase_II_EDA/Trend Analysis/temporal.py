# Temporal Analysis of Critical Mineral Trade Flows (2017–Present)

import pandas as pd
import matplotlib.pyplot as plt

# Load datasets
export_qty = pd.read_csv("export_quantity.csv")
import_qty = pd.read_csv("import_quantity.csv")
export_val = pd.read_csv("export_value.csv")
import_val = pd.read_csv("import_value.csv")

# Normalize column names
for df in [export_qty, import_qty, export_val, import_val]:
    df.columns = df.columns.str.strip().str.lower()

# Effective quantity logic
def effective_qty(row):
    if row["year"] == 2017:
        return row["quantity_previous_month"]
    return row["quantity_current_month"]

def effective_val(row):
    if row["year"] == 2017:
        return row["value_previous_month"]
    return row["value_current_month"]

export_qty["effective_qty"] = export_qty.apply(effective_qty, axis=1)
import_qty["effective_qty"] = import_qty.apply(effective_qty, axis=1)
export_val["effective_val"] = export_val.apply(effective_val, axis=1)
import_val["effective_val"] = import_val.apply(effective_val, axis=1)

# Aggregate yearly quantities
exp_qty_year = export_qty.groupby("year")["effective_qty"].sum().reset_index()
imp_qty_year = import_qty.groupby("year")["effective_qty"].sum().reset_index()

# Aggregate yearly values
exp_val_year = export_val.groupby("year")["effective_val"].sum().reset_index()
imp_val_year = import_val.groupby("year")["effective_val"].sum().reset_index()

# Merge value data and compute trade balance
trade_year = exp_val_year.merge(
    imp_val_year, on="year", how="outer", suffixes=("_export", "_import")
).fillna(0)

trade_year["trade_balance"] = (
    trade_year["effective_val_export"]
    - trade_year["effective_val_import"]
)

# Plot: Quantity Trends
plt.figure()
plt.plot(exp_qty_year["year"], exp_qty_year["effective_qty"], label="Export Quantity")
plt.plot(imp_qty_year["year"], imp_qty_year["effective_qty"], label="Import Quantity")
plt.xlabel("Year")
plt.ylabel("Quantity")
plt.title("Year-wise Trade Quantity Trends (All Critical Minerals)")
plt.legend()
plt.show()

# Plot: Value Trends
plt.figure()
plt.plot(trade_year["year"], trade_year["effective_val_export"], label="Export Value")
plt.plot(trade_year["year"], trade_year["effective_val_import"], label="Import Value")
plt.xlabel("Year")
plt.ylabel("Trade Value")
plt.title("Year-wise Trade Value Trends (All Critical Minerals)")
plt.legend()
plt.show()

# Plot: Trade Balance
plt.figure()
plt.plot(trade_year["year"], trade_year["trade_balance"])
plt.axhline(0)
plt.xlabel("Year")
plt.ylabel("Trade Balance")
plt.title("Year-wise Trade Balance Trend (All Critical Minerals)")
plt.show()

print(trade_year)
