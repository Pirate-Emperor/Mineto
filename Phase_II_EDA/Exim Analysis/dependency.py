# Dependency Ratio Analysis: Mineral-wise (Imports / (Imports + Exports))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load datasets
export_qty = pd.read_csv("export_quantity.csv")
import_qty = pd.read_csv("import_quantity.csv")

# Standardize columns
export_qty.columns = export_qty.columns.str.strip().str.lower()
import_qty.columns = import_qty.columns.str.strip().str.lower()

# Effective monthly quantity logic
def effective_qty(row):
    if row["year"] == 2017:
        return row["quantity_previous_month"]
    else:
        return row["quantity_current_month"]

export_qty["effective_qty"] = export_qty.apply(effective_qty, axis=1)
import_qty["effective_qty"] = import_qty.apply(effective_qty, axis=1)

# Aggregate mineral-wise over all years
exp_mineral = export_qty.groupby("mineral")["effective_qty"].sum().reset_index(name="exports")
imp_mineral = import_qty.groupby("mineral")["effective_qty"].sum().reset_index(name="imports")

dependency = pd.merge(exp_mineral, imp_mineral, on="mineral", how="outer").fillna(0)
dependency["dependency_ratio"] = dependency["imports"] / (
    dependency["imports"] + dependency["exports"] + 1e-9
)

# Sort by dependency ratio
dependency = dependency.sort_values("dependency_ratio", ascending=False)

# Plot
plt.figure(figsize=(12, 6))
plt.bar(dependency["mineral"], dependency["dependency_ratio"])
plt.xticks(rotation=90)
plt.ylabel("Dependency Ratio (Imports / Total Trade)")
plt.title("India's Import Dependency Ratio by Critical Mineral (2017–Present)")
plt.ylim(0, 1)
plt.show()

print(dependency)
save_path = "dependency_ratio_by_mineral.csv"
dependency.to_csv(save_path, index=False)
