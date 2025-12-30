import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------ Load datasets ------------------
export_qty = pd.read_csv("export_quantity.csv")
import_qty = pd.read_csv("import_quantity.csv")

# Normalize column names
for df in [export_qty, import_qty]:
    df.columns = df.columns.str.strip().str.lower()

# ------------------ Effective quantity logic ------------------
def effective_qty(row):
    return row["quantity_previous_month"] if row["year"] == 2017 else row["quantity_current_month"]

export_qty["effective_qty"] = export_qty.apply(effective_qty, axis=1)
import_qty["effective_qty"] = import_qty.apply(effective_qty, axis=1)

# ------------------ Create date index ------------------
month_map = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12
}

export_qty["month_num"] = export_qty["month"].str.lower().map(month_map)
import_qty["month_num"] = import_qty["month"].str.lower().map(month_map)

export_qty["date"] = pd.to_datetime(
    export_qty["year"].astype(str) + "-" + export_qty["month_num"].astype(str) + "-01"
)
import_qty["date"] = pd.to_datetime(
    import_qty["year"].astype(str) + "-" + import_qty["month_num"].astype(str) + "-01"
)

# ------------------ Aggregate monthly totals ------------------
exp_month = export_qty.groupby("date")["effective_qty"].sum().reset_index()
imp_month = import_qty.groupby("date")["effective_qty"].sum().reset_index()

# ------------------ 1️⃣ Seasonality: Month-of-Year ------------------
exp_month["month"] = exp_month["date"].dt.month
imp_month["month"] = imp_month["date"].dt.month

season_exp = exp_month.groupby("month")["effective_qty"].mean()
season_imp = imp_month.groupby("month")["effective_qty"].mean()

plt.figure()
plt.plot(season_exp.index, season_exp.values, label="Exports")
plt.plot(season_imp.index, season_imp.values, label="Imports")
plt.xlabel("Month")
plt.ylabel("Average Quantity")
plt.title("Seasonal Pattern in Critical Mineral Trade")
plt.legend()
plt.show()

# ------------------ 2️⃣ Cyclical Trends: Rolling Average ------------------
exp_month["trend"] = exp_month["effective_qty"].rolling(12).mean()
imp_month["trend"] = imp_month["effective_qty"].rolling(12).mean()

plt.figure()
plt.plot(exp_month["date"], exp_month["effective_qty"], alpha=0.3, label="Exports (Raw)")
plt.plot(exp_month["date"], exp_month["trend"], linewidth=2, label="Exports (Trend)")
plt.plot(imp_month["date"], imp_month["effective_qty"], alpha=0.3, label="Imports (Raw)")
plt.plot(imp_month["date"], imp_month["trend"], linewidth=2, label="Imports (Trend)")
plt.xlabel("Year")
plt.ylabel("Quantity")
plt.title("Cyclical & Long-run Trends (12-Month Moving Average)")
plt.legend()
plt.show()

# ------------------ 3️⃣ Structural Change: Pre vs Post COVID ------------------
exp_month["period"] = np.where(exp_month["date"].dt.year <= 2019, "Pre-COVID", "Post-COVID")
imp_month["period"] = np.where(imp_month["date"].dt.year <= 2019, "Pre-COVID", "Post-COVID")

struct_exp = exp_month.groupby("period")["effective_qty"].mean()
struct_imp = imp_month.groupby("period")["effective_qty"].mean()

struct_df = pd.DataFrame({
    "Exports": struct_exp,
    "Imports": struct_imp
})

struct_df.plot(kind="bar")
plt.ylabel("Average Monthly Quantity")
plt.title("Structural Change in Trade Flows (Pre vs Post COVID)")
plt.show()

print(struct_df)
