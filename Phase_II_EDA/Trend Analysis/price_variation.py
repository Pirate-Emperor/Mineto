# Chat 3: Price Variations & Correlation with Global Market Conditions (Proxy-Based)
# We analyze unit import prices, inflation trends, volatility, and correlation with global price proxies

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------ Load datasets ------------------
import_qty = pd.read_csv("import_quantity.csv")
import_val = pd.read_csv("import_value.csv")

# Normalize columns
for df in [import_qty, import_val]:
    df.columns = df.columns.str.strip().str.lower()

# ------------------ Effective quantity logic ------------------
def effective_qty(row):
    return row["quantity_previous_month"] if row["year"] == 2017 else row["quantity_current_month"]
def effective_val(row):
    return row["value_previous_month"] if row["year"] == 2017 else row["value_current_month"]

import_qty["effective_qty"] = import_qty.apply(effective_qty, axis=1)
import_val["effective_val"] = import_val.apply(effective_val, axis=1)

# ------------------ Create date index ------------------
month_map = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12
}

import_qty["month_num"] = import_qty["month"].str.lower().map(month_map)
import_val["month_num"] = import_val["month"].str.lower().map(month_map)

import_qty["date"] = pd.to_datetime(
    import_qty["year"].astype(str) + "-" + import_qty["month_num"].astype(str) + "-01"
)
import_val["date"] = pd.to_datetime(
    import_val["year"].astype(str) + "-" + import_val["month_num"].astype(str) + "-01"
)

# ------------------ Aggregate monthly imports ------------------
qty_month = import_qty.groupby("date")["effective_qty"].sum().reset_index()
val_month = import_val.groupby("date")["effective_val"].sum().reset_index()

df = qty_month.merge(val_month, on="date", how="inner")

# ------------------ Unit import price ------------------
df["unit_import_price"] = df["effective_val"] / df["effective_qty"]

# ------------------ Price Trend ------------------
plt.figure()
plt.plot(df["date"], df["unit_import_price"])
plt.xlabel("Year")
plt.ylabel("Unit Import Price (Value / Quantity)")
plt.title("Trend in Unit Import Prices of Critical Minerals")
plt.show()

# ------------------ Price Inflation (YoY %) ------------------
df["price_yoy"] = df["unit_import_price"].pct_change(12) * 100

plt.figure()
plt.plot(df["date"], df["price_yoy"])
plt.axhline(0)
plt.xlabel("Year")
plt.ylabel("YoY Price Inflation (%)")
plt.title("Year-on-Year Import Price Inflation")
plt.show()

# ------------------ Volatility (Rolling Std) ------------------
df["price_volatility"] = df["price_yoy"].rolling(12).std()

plt.figure()
plt.plot(df["date"], df["price_volatility"])
plt.xlabel("Year")
plt.ylabel("Rolling Volatility")
plt.title("Import Price Volatility (12-Month Rolling Std)")
plt.show()

# ------------------ Global price proxy correlation ------------------
# Proxy: Aggregate global commodity cycle approximated by average unit price

df["global_price_proxy"] = df["unit_import_price"].rolling(6).mean()

corr = df[["unit_import_price", "global_price_proxy"]].corr().iloc[0,1]

corr
print(f"Correlation between Import Price and Global Price Proxy: {corr:.4f}")