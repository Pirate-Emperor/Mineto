# Trend Analysis of India’s Critical Mineral Trade (2017–Present)

This module performs a comprehensive **trend analysis** of India’s critical mineral trade using EXIM data from **2017–18 to 2024–25**. The analysis focuses on **temporal trends, seasonality, cyclical behavior, structural changes, and price dynamics**, supported by reproducible figures and summary tables.

---

## 📌 Objectives

The trend analysis aims to:

1. Examine long-term **import–export and trade balance trends**
2. Identify **seasonal patterns and cyclical movements** in trade flows
3. Detect **structural changes** in trade dynamics (Pre- vs Post-COVID)
4. Analyze **import price variation, inflation, and volatility**

---

## 📊 Data Overview

- **Source:** DGCI&S / Indian Trade EXIM datasets
- **Coverage:** 30 critical minerals
- **Period:** 2017–18 to 2024–25
- **Frequency:** Monthly (aggregated to annual where required)

### Key Variables

- `value_current_month_export`
- `value_current_month_import`
- `trade_balance = exports − imports`
- Effective quantities adjusted for 2017 using previous-year reference

---

## 📈 Figures Included

### 1️⃣ Temporal Trade Trends

- **trade_quantity_trend.png** – Year-wise Export & Import Quantities
  ![Year-wise Export & Import Quantities](trade_quantity_trend.png)
- **trade_value_trend.png** – Year-wise Export & Import Values
  ![Year-wise Export & Import Values](trade_value_trend.png)
- **trade_balance_trend.png** – Year-wise Trade Balance Trend
  ![Year-wise Trade Balance Trend](trade_balance_trend.png)

These figures illustrate the long-run evolution of trade flows and the persistence of trade deficits.

---

### 2️⃣ Seasonality, Cycles & Structural Change

- **seasonal_trend.png** – Month-wise average trade quantities (seasonality)
  ![Month-wise average trade quantities (seasonality)](seasonal_pattern.png)
- **cyclic_trend.png** – 12-month rolling average showing cyclical movements
  ![12-month rolling average showing cyclical movements](cyclic_trend.png)
- **structural_pattern.png** – Comparison of Pre-COVID vs Post-COVID trade levels
  ![Comparison of Pre-COVID vs Post-COVID trade levels](structural_change.png)

---

### 3️⃣ Price Dynamics

- **price_trend.png** – Unit import price trend over time
  ![Unit import price trend over time](price_trend.png)
- **price_inflation.png** – Year-on-year import price inflation
  ![Year-on-year import price inflation](price_inflation.png)
- **price_volatility.png** – 12-month rolling volatility of import prices
  ![12-month rolling volatility of import prices](price_volatility.png)

These figures capture global price transmission and post-COVID volatility.

---

## 📋 Summary Tables

### 🔹 Annual Trade Balance (Value)

| Year |  Exports |   Imports | Trade Balance |
| ---: | -------: | --------: | ------------: |
| 2018 | 1,191.53 |  7,598.85 |     -6,407.32 |
| 2019 | 1,467.94 |  6,524.52 |     -5,056.58 |
| 2020 | 1,343.41 |  6,668.13 |     -5,324.72 |
| 2021 | 2,065.57 | 11,148.71 |     -9,083.14 |
| 2022 | 2,620.88 | 16,337.06 |    -13,716.18 |
| 2023 | 2,713.02 | 14,438.65 |    -11,725.63 |
| 2024 | 2,887.96 | 16,045.44 |    -13,157.48 |
| 2025 | 2,966.15 | 18,247.76 |    -15,281.61 |

---

### 🔹 Structural Comparison (Average Monthly Trade)

| Period     |    Exports |    Imports |
| ---------- | ---------: | ---------: |
| Pre-COVID  | 3.99 × 10⁷ | 5.03 × 10⁸ |
| Post-COVID | 1.27 × 10⁸ | 3.02 × 10⁹ |

---

## 🔍 Key Findings

### Temporal Trends

- Imports grow **significantly faster than exports**
- Trade balance remains **negative throughout**
- Post-2021 period shows **sharp widening of deficits**

### Seasonality & Cycles

- Trade peaks around **March** and **July–September**
- Cyclical volatility exists, but **long-run trend dominates**
- Imports show stronger cyclical amplification than exports

### Structural Change

- Clear **structural break post-COVID**
- Post-COVID imports are **~6× higher** than Pre-COVID levels
- No evidence of mean reversion to pre-pandemic trade patterns

### Price Dynamics

- Import prices exhibit **high volatility post-2021**
- Extreme YoY price inflation observed during 2022–23
- Sustained high volatility indicates a **new risk regime**

---

## 🧠 Interpretation

The combined evidence indicates that India’s critical mineral trade imbalance is:

- **Structural rather than cyclical**
- Driven by **import dependency and global price transmission**
- Amplified in the post-COVID period by demand acceleration and supply rigidity

Market mechanisms alone are insufficient to correct these imbalances.

---
