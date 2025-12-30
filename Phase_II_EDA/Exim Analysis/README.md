# Mineral Import Dependency Analysis

This project analyzes **India’s mineral import dependency** using trade data (exports and imports) across multiple minerals and time periods.  
It combines **descriptive statistics, visualization, regression insights, and ANOVA-based hypothesis testing** to understand structural dependence patterns.

---

## 📌 Objectives

- Quantify **import dependency ratios** for critical minerals
- Visualize dependency concentration and relationships
- Study elasticity and trend behavior
- Test whether **mineral type, time period, and quantity class** significantly affect dependency using **ANOVA**

---

## 📊 Dependency Ratio Definition

\[
\text{Dependency Ratio} = \frac{\text{Imports}}{\text{Imports} + \text{Exports}}
\]

- Values close to **1** → highly import dependent
- Values close to **0** → export dominant

---

## 🧾 Dataset Overview

| Mineral   | Exports | Imports | Dependency Ratio |
| --------- | ------- | ------- | ---------------- |
| Zirconium | 1.8M    | 607M    | **0.997**        |
| Lithium   | 21.8M   | 5.5B    | **0.996**        |
| Copper    | 7.1B    | 205.9B  | **0.966**        |
| Graphite  | 336M    | 931M    | **0.734**        |
| Nickel    | 659M    | 1.21B   | **0.647**        |
| Tin       | 57M     | 41M     | **0.424**        |

📌 _Most critical minerals show extremely high import dependency._

---

## 📈 Visualizations

### 1️⃣ Dependency Ratio Bar Chart

![Dependency Ratio](dependency_ratio.png)

- Lithium, Zirconium, and Beryllium show **near-total import reliance**
- Tin and Cobalt are relatively less dependent

---

### 2️⃣ Heatmap Analysis

![Heatmap](heat_map.png)

- Highlights concentration of imports across minerals
- Reveals structural clustering of high-dependency minerals

![Dependency Ratio vs Trade Balance](ratio_trade-balance.png)
![Dependency Ratio vs Import Price Inflation](ratio_inflation.png)

---

### 3️⃣ Elasticity & Trend Analysis

![Elasticity](elasticity.png)

**Regression Statistics**

- **Slope**: `-0.0517`
- **R-value**: `-0.0495`
- **P-value**: `0.5201`

📌 Interpretation:

- Very weak negative relationship
- Statistically **insignificant**
- Dependency is **structural**, not trend-driven

---

## 📐 Statistical Analysis (ANOVA)

### 🔹 Two-Way ANOVA (Mineral × Period)

| Factor      | F-value | p-value      |
| ----------- | ------- | ------------ |
| Mineral     | 61.83   | **1.28e-55** |
| Period      | 28.99   | **5.34e-11** |
| Interaction | 5.75    | **7.23e-15** |

✅ **Strong evidence** that:

- Dependency differs by mineral
- Changes across periods
- Interaction effects are significant

---

### 🔹 Three-Way ANOVA (Mineral × Period × Quantity Class)

| Factor              | F-value | p-value      |
| ------------------- | ------- | ------------ |
| Mineral             | 7.09    | **2.08e-06** |
| Mineral × Period    | 2.17    | **0.0207**   |
| Mineral × Qty Class | 33.32   | **2.76e-31** |
| 3-Way Interaction   | 6.32    | **4.11e-14** |

📌 Key Insight:

> **Quantity class dramatically amplifies mineral-level dependency differences**

---

## 🧠 Key Findings

- India is **structurally dependent** on imports for most strategic minerals
- Dependency is **mineral-specific**, not uniform
- Time effects exist but are **secondary**
- Quantity scale plays a **critical moderating role**

---

## 🛠 Tools & Libraries Used

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Statsmodels (OLS, ANOVA)

---
