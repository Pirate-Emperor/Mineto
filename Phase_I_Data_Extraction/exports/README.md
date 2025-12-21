# 🇮🇳 Exports Data of 30 Critical Minerals from India (2017–2025)

This repository contains **monthly export data for 30 critical minerals and their related product families from India**, covering the period **January 2017 to October 2025**.

The dataset is compiled from official trade statistics and is structured to support **economic analysis, policy research, supply-chain studies, and data-science applications**.

---

## 📊 Dataset Overview

* **Geography**: India
* **Trade Flow**: Exports
* **Time Period**: January 2017 – October 2025
* **Frequency**: Monthly
* **Coverage**: 30 critical minerals and associated ores / processed materials
* **Format**: CSV

Each mineral is identified using its **HS Code (Harmonized System Code)**, an internationally standardized classification system maintained by the **World Customs Organization (WCO)**.

---

## 📁 Files Structure

The repository contains **two types of CSV files** for each mineral group:

1. **Quantity-based exports**
2. **Value-based exports (USD Million)**

---

## 📘 Column Definitions

### 🔹 Common Columns

| Column        | Description                                         |
| ------------- | --------------------------------------------------- |
| `month`       | Month of export (January–December)                  |
| `year`        | Calendar year                                       |
| `hs_code`     | Harmonized System (HS) code identifying the product |
| `description` | Mineral name, ore type, or combined material        |

---

## ⚖️ Quantity-Based Export Data

**File columns:**

```text
month,
year,
hs_code,
description,
unit,
quantity_previous_month,
quantity_current_month,
percentage_change,
prevoious_year_quantity,
current_year_quantity,
yearly_percentage_change
```

### Column Details

| Column                     | Description                                                                               |
| -------------------------- | ----------------------------------------------------------------------------------------- |
| `unit`                     | Unit of measurement: `KGS` (kilograms), `TON` (1,000 kg), `NOS` (numbers), `MTR` (meters) |
| `quantity_previous_month`  | Exported quantity in the **same month of the previous year**                              |
| `quantity_current_month`   | Exported quantity in the **current month**                                                |
| `percentage_change`        | Percentage change between `quantity_previous_month` and `quantity_current_month`          |
| `prevoious_year_quantity`  | Cumulative quantity exported in the **previous financial year** (April → same month)      |
| `current_year_quantity`    | Cumulative quantity exported in the **current financial year** (April → current month)    |
| `yearly_percentage_change` | Percentage change between previous and current financial year cumulative quantities       |

---

## 💰 Value-Based Export Data

**File columns:**

```text
month,
year,
hs_code,
description,
value_previous_month,
value_current_month,
percentage_change,
prevoious_year_value,
current_year_value,
yearly_percentage_change
```

### Column Details

| Column                     | Description                                                                       |
| -------------------------- | --------------------------------------------------------------------------------- |
| `value_previous_month`     | Export value (USD Million) in the **same month of the previous year**             |
| `value_current_month`      | Export value (USD Million) in the **current month**                               |
| `percentage_change`        | Percentage change between previous and current month values                       |
| `prevoious_year_value`     | Cumulative export value in the **previous financial year** (April → same month)   |
| `current_year_value`       | Cumulative export value in the **current financial year** (April → current month) |
| `yearly_percentage_change` | Percentage change between previous and current financial year cumulative values   |

---

## 📌 Financial Year Convention

* **Financial Year (FY)**: April to March
* Cumulative yearly columns follow the Indian financial year format:

  * From **April of the respective year** to the **current month**

---

## 🎯 Potential Use Cases

* Critical minerals supply-chain analysis
* Export trend forecasting
* Policy and trade research
* Economic and industrial planning
* Data-science / ML modeling on trade flows

---

## ⚠️ Notes

* Missing values may indicate **no reported exports** for that period.
* HS codes may include **ores, concentrates, refined products, and intermediate forms**.
* All monetary values are expressed in **USD Million**.

---

