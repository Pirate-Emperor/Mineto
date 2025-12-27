import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data
exp_v = pd.read_csv("exports_monthly_value.csv")
imp_v = pd.read_csv("imports_monthly_value.csv")

# Clean numeric
for df in [exp_v, imp_v]:
    df["value_current_month"] = (
        df["value_current_month"].astype(str)
        .str.replace(",", "", regex=False)
        .replace("-", "0")
        .astype(float)
    )

# Financial year assignment
def assign_fy(df):
    df["FY"] = np.where(
        df["month"].isin(["January","February","March"]),
        "FY " + (df["year"]-1).astype(str) + "-" + df["year"].astype(str).str[-2:],
        "FY " + df["year"].astype(str) + "-" + (df["year"]+1).astype(str).str[-2:]
    )
    return df

exp_v = assign_fy(exp_v)
imp_v = assign_fy(imp_v)

# Aggregate
exp_fy = exp_v.groupby("FY")["value_current_month"].sum()
imp_fy = imp_v.groupby("FY")["value_current_month"].sum()

# Plot
plt.figure()
exp_fy.plot(label="Exports")
imp_fy.plot(label="Imports")
plt.legend()
plt.ylabel("USD Million")
plt.title("FY-wise Critical Mineral Trade Value")
plt.show()


# Seasonal & Cyclical Pattern Analysis (Monthly)
season_exp = exp_v.groupby("month")["value_current_month"].mean()
season_imp = imp_v.groupby("month")["value_current_month"].mean()

plt.figure()
season_exp.plot(label="Exports")
season_imp.plot(label="Imports")
plt.legend()
plt.ylabel("Average Monthly Value (USD Mn)")
plt.title("Seasonality in Critical Mineral Trade")
plt.show()

# Cyclical Trends & Structural Breaks
# Rolling Mean (Cycle Detection)
rolling_imp = imp_fy.rolling(2).mean()
rolling_exp = exp_fy.rolling(2).mean()

plt.figure()
rolling_imp.plot(label="Imports (2-yr MA)")
rolling_exp.plot(label="Exports (2-yr MA)")
plt.legend()
plt.title("Cyclical Trends (Rolling Mean)")
plt.ylabel("USD Million")
plt.show()


# Price Variation & Global Market Correlation
# Unit Value (Price Proxy)
exp_q = pd.read_csv("exports_monthly_quantity.csv")
imp_q = pd.read_csv("imports_monthly_quantity.csv")

# Clean quantity
for df in [exp_q, imp_q]:
    df["quantity_current_month"] = (
        df["quantity_current_month"].astype(str)
        .str.replace(",", "", regex=False)
        .replace("-", "0")
        .astype(float)
    )
    df = assign_fy(df)

# FY quantity
exp_q_fy = exp_q.groupby("FY")["quantity_current_month"].sum()
imp_q_fy = imp_q.groupby("FY")["quantity_current_month"].sum()

# Unit values
export_unit_value = exp_fy / exp_q_fy
import_unit_value = imp_fy / imp_q_fy

plt.figure()
export_unit_value.plot(label="Export Unit Value")
import_unit_value.plot(label="Import Unit Value")
plt.legend()
plt.ylabel("USD per unit")
plt.title("Price Variation (Unit Value Proxy)")
plt.show()
