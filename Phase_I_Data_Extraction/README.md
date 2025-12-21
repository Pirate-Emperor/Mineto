---
# 🇮🇳 India Trade Data for 30 Critical Minerals (Imports & Exports)

This repository contains **monthly import and export trade data for 30 critical minerals and their related product families in India**, covering the period **January 2017 to October 2025**.

The dataset is compiled from **publicly available trade statistics** published by the Government of India and structured to support **research, policy analysis, supply-chain studies, and data-driven modeling**.
---

## 📊 Dataset Coverage

- **Country**: India
- **Trade Flows**: Imports & Exports
- **Time Period**: January 2017 – October 2025
- **Frequency**: Monthly
- **Minerals Covered**: 30 critical minerals (including ores, concentrates, refined and intermediate products)
- **Format**: CSV

Products are identified using **HS Codes (Harmonized System Codes)**, an internationally standardized classification system maintained by the **World Customs Organization (WCO)**.

---

## 📁 Data Types

The repository contains **four logical datasets**:

1. **Export – Quantity**
2. **Export – Value (USD Million)**
3. **Import – Quantity**
4. **Import – Value (USD Million)**

Each dataset follows a consistent schema to enable direct comparison across time and between imports and exports.

---

## 🔹 Common Columns (All Files)

| Column        | Description                                  |
| ------------- | -------------------------------------------- |
| `month`       | Month of trade (January–December)            |
| `year`        | Calendar year                                |
| `hs_code`     | Harmonized System (HS) product code          |
| `description` | Mineral name, ore type, or combined material |

---

## ⚖️ Quantity-Based Data (Imports & Exports)

**Columns:**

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

### Column Description

| Column                     | Meaning                                                                                   |
| -------------------------- | ----------------------------------------------------------------------------------------- |
| `unit`                     | Unit of measurement: `KGS` (kilograms), `TON` (1,000 kg), `NOS` (numbers), `MTR` (meters) |
| `quantity_previous_month`  | Quantity traded in the **same month of the previous year**                                |
| `quantity_current_month`   | Quantity traded in the **current month**                                                  |
| `percentage_change`        | Percentage change between previous and current month quantities                           |
| `prevoious_year_quantity`  | Cumulative quantity in the **previous financial year** (April → same month)               |
| `current_year_quantity`    | Cumulative quantity in the **current financial year** (April → current month)             |
| `yearly_percentage_change` | Percentage change between previous and current financial year totals                      |

---

## 💰 Value-Based Data (Imports & Exports)

**Columns:**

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

### Column Description

| Column                     | Meaning                                                                    |
| -------------------------- | -------------------------------------------------------------------------- |
| `value_previous_month`     | Trade value (USD Million) in the **same month of the previous year**       |
| `value_current_month`      | Trade value (USD Million) in the **current month**                         |
| `percentage_change`        | Percentage change between previous and current month values                |
| `prevoious_year_value`     | Cumulative value in the **previous financial year** (April → same month)   |
| `current_year_value`       | Cumulative value in the **current financial year** (April → current month) |
| `yearly_percentage_change` | Percentage change between previous and current financial year totals       |

---

## 📌 Financial Year Convention

- **Indian Financial Year (FY)**: April to March
- All cumulative yearly columns follow this convention.

---

## 🎯 Potential Use Cases

- Critical minerals import dependency analysis
- Export competitiveness and trend analysis
- Supply-chain and resource security studies
- Trade policy evaluation
- Economic forecasting and data-science modeling

---

## 📜 License & Source

**Source:**
Data is derived from publicly available trade statistics published by the Government of India (Ministry of Commerce & Industry):

- [https://tradestat.commerce.gov.in/meidb/commoditywise_export](https://tradestat.commerce.gov.in/meidb/commoditywise_export)
- [https://tradestat.commerce.gov.in/meidb/commoditywise_import](https://tradestat.commerce.gov.in/meidb/commoditywise_import)

**License:**
See the `LICENSE` file in this repository.
The dataset is intended for **research, academic, and educational use**, with appropriate attribution to the original data source.

---
