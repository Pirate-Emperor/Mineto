# Phase IV: Interactive User Interface

## Overview

Phase IV delivers a comprehensive **Gradio-based web application** that provides an intuitive interface for exploring India's critical mineral trade data, conducting statistical analyses, and generating machine learning forecasts. The application integrates all previous phases into a unified platform with interactive visualizations and real-time forecasting capabilities.

**Application URL:** `http://localhost:7860`

![Gradio app](public/gradio_app.png)
---

## Application Architecture

The MineTo platform consists of **8 integrated tabs**, each serving a specific analytical purpose:

| Tab | Feature | Description |
|-----|---------|-------------|
| **1** | 📊 Dataset Visualization | Interactive exploration of 30 minerals with time-series charts and statistical summaries |
| **2** | 🌐 EXIM Analysis | Trade patterns, dependency ratios, ANOVA statistics, and top import/export categories |
| **3** | 📈 Trend Analysis | Seasonal patterns, growth metrics, volatility analysis, and long-term trends |
| **4** | 🚀 ML Training | Train 4 advanced approaches (Hierarchical, Multivariate, Combined, XGBoost) with progress tracking |
| **5** | 🔮 ML Forecasting | Generate forecasts using trained models with confidence intervals and detailed statistics |
| **6** | 📉 Legacy Forecasting | Traditional ARIMA, LSTM, and Hybrid forecasting models for baseline comparison |
| **7** | 📊 Comparison | Multi-mineral side-by-side analysis with customizable metrics |
| **8** | ℹ️ About | System documentation, technical stack, and feature overview |

---

## Visual Gallery

### Tab 1: Dataset Visualization

The Dataset Visualization tab provides comprehensive temporal analysis of trade data with interactive Plotly charts supporting zoom, pan, and hover interactions.

#### **Copper Imports - Value**
![Copper Imports Value](public/copper_imports_value.png)
*Time series visualization of copper import values showing temporal patterns and trends*

#### **Copper Imports - Quantity**
![Copper Imports Quantity](public/copper_imports_quantity.png)
*Copper import quantities demonstrating volume fluctuations over time*

#### **Copper Exports - Value**
![Copper Exports Value](public/copper_exports_value.png)
*Copper export value trends revealing export dynamics and patterns*

#### **Copper Exports - Quantity**
![Copper Exports Quantity](public/copper_exports_quantity.png)
*Copper export quantity analysis showing shipment volumes*

---

### Tab 2: EXIM Analysis

EXIM Analysis provides comprehensive import-export comparisons with statistical significance testing and dependency metrics.

#### **Copper EXIM Analysis**
![Copper EXIM](public/exim_copper.png)

**Trade Summary:**
- Total Imports Value: $35,887.08M
- Total Exports Value: $7,181.03M
- Trade Balance: $28,706.05M (Import-dependent)
- Dependency Ratio: 83.33%

**Statistical Significance (ANOVA):**
- F-Statistic: 162.0121
- P-Value: 0.000000
- Interpretation: Significant difference between imports and exports

**Top Import Categories:**
1. Copper Ores and Concentrates: $14,500.29M
2. Unrefined Copper; Copper Anodes: $5,534.32M
3. Copper Scrap (ISRI Codes): $4,359.86M
4. Tubes and Pipes of Refined Copper: $3,850.66M
5. Blister Copper: $3,686.01M

**Top Export Categories:**
1. Billets of Refined Copper: $976.50M
2. Copper Ores and Concentrates: $781.21M
3. Winding Wire of Copper: $765.98M
4. Copper-Zinc Base Alloys (Brass): $622.42M
5. Copper Scrap (ISRI Codes): $476.67M

**Key Metrics:**
- Avg Monthly Imports: $381.78M
- Avg Monthly Exports: $76.39M
- Import Volatility: $230.36M
- Export Volatility: $32.30M

---

#### **Lithium EXIM Analysis**
![Lithium EXIM](public/exim_lithium.png)

**Trade Summary:**
- Total Imports Value: $12,783.27M
- Total Exports Value: $482.21M
- Trade Balance: $12,301.06M (Highly import-dependent)
- Dependency Ratio: 96.36%

**Statistical Significance (ANOVA):**
- F-Statistic: 137.1666
- P-Value: 0.000000
- Interpretation: Significant difference between imports and exports

**Top Import Categories:**
1. Lithium-Ion Batteries: $12,334.70M
2. Lithium (Element): $205.63M
3. Lithium Oxide and Hydroxide: $176.76M
4. Lithium Carbonates: $66.14M
5. Lithium Perfluorooctane Sulphonate: $0.04M

**Top Export Categories:**
1. Lithium-Ion Batteries: $385.08M
2. Lithium Oxide and Hydroxide: $33.19M
3. Lithium (Element): $31.99M
4. Lithium Carbonates: $31.95M
5. Lithium Perfluorooctane Sulphonate: $0.00M

**Key Metrics:**
- Avg Monthly Imports: $135.99M
- Avg Monthly Exports: $5.13M
- Import Volatility: $109.76M
- Export Volatility: $4.88M

---

#### **Graphite EXIM Analysis**
![Graphite EXIM](public/exim_graphite.png)

**Trade Summary:**
- Total Imports Value: $1,980.87M
- Total Exports Value: $3,516.63M
- Trade Balance: -$1,535.76M (Export surplus)
- Dependency Ratio: 36.03%

**Statistical Significance (ANOVA):**
- F-Statistic: 33.4693
- P-Value: 0.000000
- Interpretation: Significant difference between imports and exports

**Top Import Categories:**
1. Other Electrodes: $453.34M
2. Others: $441.67M
3. Electrodes for Furnaces: $293.34M
4. Graphite-Based Preparations: $244.54M
5. Artificial Graphite: $226.97M

**Top Export Categories:**
1. Electrodes for Furnaces: $2,997.41M
2. Artificial Graphite: $220.42M
3. Graphite-Based Preparations: $197.48M
4. Brushes: $32.46M
5. Baller Carbons: $30.24M

**Key Metrics:**
- Avg Monthly Imports: $21.07M
- Avg Monthly Exports: $37.41M
- Import Volatility: $9.31M
- Export Volatility: $25.75M

---

### Tab 3: Trend Analysis

Trend Analysis provides seasonal decomposition, growth metrics, and volatility analysis with comprehensive statistical insights.

#### **Copper Trend Analysis**
![Copper Trend](public/trend_copper.png)

**Long-term Trend:**
- Direction: Increasing
- Overall Change: 135.87%
- First Year Average: $285.57M
- Latest Year Average: $673.60M

**Seasonality:**
- Seasonal Coefficient: 47.82%
- Peak Season: May ($487.33M)
- Trough Season: November ($305.41M)
- Seasonal Range: $181.93M

**Volatility:**
- Coefficient of Variation: 60.34%
- Standard Deviation: $230.36M
- Average Value: $381.78M

---

#### **Lithium Trend Analysis**
![Lithium Trend](public/trend_lithium.png)

**Long-term Trend:**
- Direction: Increasing
- Overall Change: 184.76%
- First Year Average: $93.14M
- Latest Year Average: $265.24M

**Seasonality:**
- Seasonal Coefficient: 90.42%
- Peak Season: August ($201.67M)
- Trough Season: December ($78.95M)
- Seasonal Range: $122.72M

**Volatility:**
- Coefficient of Variation: 80.71%
- Standard Deviation: $109.76M
- Average Value: $135.99M

---

#### **Graphite Trend Analysis**
![Graphite Trend](public/trend_graphite.png)

**Long-term Trend:**
- Direction: Increasing
- Overall Change: 22.17%
- First Year Average: $20.33M
- Latest Year Average: $24.84M

**Seasonality:**
- Seasonal Coefficient: 52.88%
- Peak Season: December ($27.20M)
- Trough Season: April ($16.02M)
- Seasonal Range: $11.18M

**Volatility:**
- Coefficient of Variation: 44.16%
- Standard Deviation: $9.31M
- Average Value: $21.07M

---

### Tab 4: ML Training

The ML Training tab enables training of 4 advanced forecasting approaches with real-time progress tracking and model persistence capabilities.

**Supported Approaches:**
1. **Hierarchical Bottom-Up:** Separate LSTM per HS code with aggregated predictions
2. **Multivariate LSTM:** Joint modeling of value and quantity features
3. **Combined Enhanced:** Per-HS-code multivariate modeling
4. **XGBoost:** Gradient boosting with lag features

**Training Results for Copper:**

| Flow | Metric | Approach | MAPE | R² | MAE | RMSE |
|------|--------|----------|------|-----|-----|------|
| Imports | Value | Hierarchical | 83.89% | -0.6731 | 189.12 | 229.75 |
| Imports | Value | Multivariate | **45.01%** | -0.8768 | 195.08 | 243.33 |
| Imports | Value | Combined | 86.36% | -0.7525 | 196.10 | 235.14 |
| Imports | Value | XGBoost | 60.21% | -2.5764 | 276.10 | 335.91 |
| Imports | Quantity | Hierarchical | 1668.78% | -0.1879 | 2.79B | 3.07B |
| Imports | Quantity | Multivariate | **44.12%** | -0.9566 | 196.80 | 248.46 |
| Imports | Quantity | Combined | 88.48% | -0.8555 | 198.85 | 241.95 |
| Imports | Quantity | XGBoost | 201.84% | -0.3171 | 1.91B | 3.24B |
| Exports | Value | Hierarchical | 18.44% | -0.5028 | 22.52 | 31.02 |
| Exports | Value | Multivariate | **14.36%** | **-0.0630** | **17.84** | **26.09** |
| Exports | Value | Combined | 20.03% | -0.6664 | 24.30 | 32.66 |
| Exports | Value | XGBoost | 23.29% | -1.0222 | 27.61 | 35.98 |
| Exports | Quantity | Hierarchical | 509.47% | -69.5471 | 447.57M | 832.06M |
| Exports | Quantity | Multivariate | 13.90% | -0.0449 | 17.48 | 25.86 |
| Exports | Quantity | Combined | **13.61%** | **0.2120** | **16.44** | **22.46** |
| Exports | Quantity | XGBoost | 60.73% | -0.7103 | 106.10M | 129.56M |

**Best Performers:**
- **Imports Value:** Multivariate LSTM (MAPE: 45.01%)
- **Imports Quantity:** Multivariate LSTM (MAPE: 44.12%)
- **Exports Value:** Multivariate LSTM (MAPE: 14.36%)
- **Exports Quantity:** Combined Enhanced (MAPE: 13.61%, R²: 0.2120)

---

### Tab 5: ML Forecasting

ML Forecasting generates predictions using trained models with interactive visualizations and confidence intervals.

#### **Copper Imports Value Forecasts**

![Hierarchical Forecast](public/forecasting_copper_imports_value_hierarchical.png)
*Figure 1: Hierarchical Bottom-Up forecasting for copper import values*

![Multivariate Forecast](public/forecasting_copper_imports_value_multivariate.png)
*Figure 2: Multivariate LSTM forecasting (Best performer: MAPE 45.01%)*

![Combined Forecast](public/forecasting_copper_imports_value_combined.png)
*Figure 3: Combined Enhanced forecasting for copper import values*

![XGBoost Forecast](public/forecasting_copper_imports_value_xgboost.png)
*Figure 4: XGBoost ensemble forecasting for copper import values*

---

#### **Copper Imports Quantity Forecasts**

![Hierarchical Forecast](public/forecasting_copper_imports_quantity_hierarchical.png)
*Figure 5: Hierarchical forecasting for copper import quantities*

![Multivariate Forecast](public/forecasting_copper_imports_quantity_multivariate.png)
*Figure 6: Multivariate LSTM forecasting (Best performer: MAPE 44.12%)*

![Combined Forecast](public/forecasting_copper_imports_quantity_combined.png)
*Figure 7: Combined Enhanced forecasting for copper import quantities*

![XGBoost Forecast](public/forecasting_copper_imports_quantity_xgboost.png)
*Figure 8: XGBoost forecasting for copper import quantities*

---

#### **Copper Exports Value Forecasts**

![Hierarchical Forecast](public/forecasting_copper_exports_value_hierarchical.png)
*Figure 9: Hierarchical forecasting for copper export values*

![Multivariate Forecast](public/forecasting_copper_exports_value_multivariate.png)
*Figure 10: Multivariate LSTM forecasting (Best performer: MAPE 14.36%)*

![Combined Forecast](public/forecasting_copper_exports_value_combined.png)
*Figure 11: Combined Enhanced forecasting for copper export values*

![XGBoost Forecast](public/forecasting_copper_exports_value_xgboost.png)
*Figure 12: XGBoost forecasting for copper export values*

---

#### **Copper Exports Quantity Forecasts**

![Hierarchical Forecast](public/forecasting_copper_exports_quantity_hierarchical.png)
*Figure 13: Hierarchical forecasting for copper export quantities*

![Multivariate Forecast](public/forecasting_copper_exports_quantity_multivariate.png)
*Figure 14: Multivariate LSTM forecasting for copper export quantities*

![Combined Forecast](public/forecasting_copper_exports_quantity_combined.png)
*Figure 15: Combined Enhanced forecasting (Best performer: MAPE 13.61%, R²: 0.2120)*

![XGBoost Forecast](public/forecasting_copper_exports_quantity_xgboost.png)
*Figure 16: XGBoost forecasting for copper export quantities*

---

### Tab 6: Legacy Forecasting

Legacy Forecasting provides traditional ARIMA, LSTM, and Hybrid models for baseline comparison and validation.

#### **Copper Imports Value - Legacy Forecast**
![Legacy Forecast - Imports Value](public/legacy_forecast_copper_imports_value.png)

**Model Performance Metrics:**

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| ARIMA | 263.04 | 304.92 | 52.64% | -0.6838 |
| LSTM | **239.77** | **273.21** | **39.89%** | **-0.3518** |
| Hybrid | 285.42 | 321.84 | 53.00% | -0.8759 |

**6-Month Forecast Values:**

| Date | ARIMA | LSTM | Hybrid |
|------|-------|------|--------|
| 2025-11-01 | 299.11 | 198.92 | 127.56 |
| 2025-12-01 | 682.31 | 199.43 | 518.48 |
| 2026-01-01 | 596.06 | 187.96 | 426.87 |
| 2026-02-01 | 648.18 | 175.54 | 473.08 |
| 2026-03-01 | 751.93 | 158.68 | 568.82 |
| 2026-04-01 | 599.56 | 147.48 | 410.47 |

**Analysis:** LSTM achieved best performance with MAPE of 39.89%, demonstrating competitive accuracy with advanced ML approaches.

---

#### **Copper Imports Quantity - Legacy Forecast**
![Legacy Forecast - Imports Quantity](public/legacy_forecast_copper_imports_quantity.png)

**Model Performance Metrics:**

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| ARIMA | 3.82B | 4.20B | 254.66% | -0.4304 |
| LSTM | 3.83B | 4.13B | 341.57% | -0.3842 |
| Hybrid | 4.02B | 4.47B | **211.37%** | -0.6228 |

**6-Month Forecast Values:**

| Date | ARIMA | LSTM | Hybrid |
|------|-------|------|--------|
| 2025-11-01 | 3.36B | -1.05B | 2.33B |
| 2025-12-01 | 4.81B | -1.02B | 3.83B |
| 2026-01-01 | 3.55B | -1.06B | 2.58B |
| 2026-02-01 | 3.30B | -1.16B | 2.19B |
| 2026-03-01 | 1.49B | -1.18B | 0.30B |
| 2026-04-01 | 2.20B | -1.31B | 1.00B |

**Analysis:** All models struggled with quantity forecasting; Hybrid achieved lowest MAPE (211.37%) but LSTM produced negative predictions.

---

#### **Copper Exports Value - Legacy Forecast**
![Legacy Forecast - Exports Value](public/legacy_forecast_copper_exports_value.png)

**Model Performance Metrics:**

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| ARIMA | **24.39** | **33.90** | **17.58%** | -0.9500 |
| LSTM | 33.01 | 40.91 | 24.39% | -1.8395 |
| Hybrid | 24.99 | 34.42 | 18.07% | -1.0107 |

**6-Month Forecast Values:**

| Date | ARIMA | LSTM | Hybrid |
|------|-------|------|--------|
| 2025-11-01 | 112.51 | 20.95 | 96.56 |
| 2025-12-01 | 104.13 | 20.96 | 88.66 |
| 2026-01-01 | 111.21 | 19.29 | 95.23 |
| 2026-02-01 | 87.91 | 16.71 | 71.48 |
| 2026-03-01 | 82.11 | 14.05 | 65.02 |
| 2026-04-01 | 94.01 | 10.68 | 75.97 |

**Analysis:** ARIMA achieved best MAPE (17.58%); LSTM predictions appear significantly underestimated.

---

#### **Copper Exports Quantity - Legacy Forecast**
![Legacy Forecast - Exports Quantity](public/legacy_forecast_copper_exports_quantity.png)

**Model Performance Metrics:**

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| ARIMA | 105.33M | 131.04M | **61.23%** | **-0.0267** |
| LSTM | 110.82M | 133.43M | 61.19% | -0.0645 |
| Hybrid | 108.85M | 133.67M | 66.68% | -0.0684 |

**6-Month Forecast Values:**

| Date | ARIMA | LSTM | Hybrid |
|------|-------|------|--------|
| 2026-01-01 | 192.28M | 121.72M | 177.76M |
| 2026-02-01 | 186.77M | 114.22M | 170.84M |
| 2026-03-01 | 200.69M | 100.38M | 187.16M |
| 2026-04-01 | 142.54M | 90.09M | 128.39M |
| 2026-05-01 | 245.66M | 81.99M | 230.84M |
| 2026-06-01 | 173.47M | 73.35M | 156.60M |

**Analysis:** ARIMA and LSTM achieved nearly identical MAPE (~61%); R² values closest to zero indicate moderate predictive capability.

---

### Tab 7: Comparison

Multi-mineral comparison enables side-by-side analysis of trade patterns across different critical minerals.

#### **Imports Value Comparison**
![Comparison - Imports Value](public/comparison_imports_value.png)
*Comparative analysis of copper, lithium, and graphite import values revealing relative trade magnitudes and trends*

#### **Imports Quantity Comparison**
![Comparison - Imports Quantity](public/comparison_imports_quantity.png)
*Comparative analysis of import quantities across three strategic minerals*

#### **Exports Value Comparison**
![Comparison - Exports Value](public/comparison_exports_value.png)
*Comparative export value analysis highlighting differential export capabilities*

#### **Exports Quantity Comparison**
![Comparison - Exports Quantity](public/comparison_exports_quantity.png)
*Comparative export quantity analysis showing volume differences across minerals*

---

## Getting Started

### Launch Application

```bash
python Phase_IV_UI/app.py
```

The application will be available at: **http://localhost:7860**

---

## Usage Workflow

### 1. **Data Exploration**
- Navigate to **Tab 1: Dataset Visualization**
- Select mineral, flow type, and data type
- Click "Visualize" to generate interactive charts
- Explore statistical summaries

### 2. **Statistical Analysis**
- **Tab 2: EXIM Analysis** - Analyze trade patterns and dependency ratios
- **Tab 3: Trend Analysis** - Examine seasonal patterns and growth metrics

### 3. **Machine Learning Training**
- Navigate to **Tab 4: ML Training**
- Select mineral, flow type, data type, and epochs
- Click "Start Training" to train all 4 approaches
- Models automatically saved to `Phase_III_ML_Training/models/v2/`

### 4. **Generate Forecasts**
- **Tab 5: ML Forecasting** - Use trained models for predictions
- **Tab 6: Legacy Forecasting** - Generate ARIMA/LSTM/Hybrid forecasts
- Configure forecast horizon and approach
- Visualize results with confidence intervals

### 5. **Comparative Analysis**
- Navigate to **Tab 7: Comparison**
- Select multiple minerals for side-by-side comparison
- Analyze relative trade patterns

---

## Key Features

### Interactive Visualizations
- **Plotly Charts:** Zoom, pan, hover interactions
- **Real-time Updates:** Dynamic chart generation
- **Export Capabilities:** Download charts as PNG/HTML
- **Responsive Design:** Adapts to different screen sizes

### Statistical Analysis
- **ANOVA Testing:** F-statistics and p-values
- **Dependency Ratios:** Import/export dependency metrics
- **Seasonal Decomposition:** Peak/trough identification
- **Volatility Metrics:** Coefficient of variation

### Machine Learning Integration
- **4 Advanced Approaches:** Hierarchical, Multivariate, Combined, XGBoost
- **Model Persistence:** Save/load trained models
- **Progress Tracking:** Real-time training logs
- **Confidence Intervals:** Uncertainty quantification

### User Experience
- **Intuitive Interface:** Clean, organized tab structure
- **Comprehensive Documentation:** In-app help text
- **Error Handling:** Graceful failure messages
- **Performance Metrics:** Detailed model evaluation


---

## Performance Insights

### Best Performing Models

| Scenario | Best Approach | MAPE |
|----------|---------------|------|
| Copper Imports Value | Multivariate LSTM | 45.01% |
| Copper Imports Quantity | Multivariate LSTM | 44.12% |
| Copper Exports Value | Multivariate LSTM | 14.36% |
| Copper Exports Quantity | Combined Enhanced | 13.61% |

### Trade Insights

| Mineral | Trade Status | Dependency Ratio |
|---------|--------------|------------------|
| Copper | Import-dependent | 83.33% |
| Lithium | Highly import-dependent | 96.36% |
| Graphite | Export surplus | 36.03% |

---

## Future Enhancements

1. **Real-time Data Integration:** Connect to live trade APIs
2. **Advanced Analytics:** Add correlation analysis and causality testing
3. **Export Reports:** Generate PDF/Word reports with findings
4. **User Authentication:** Multi-user access with role-based permissions
5. **Dashboard Customization:** User-defined layouts and preferences
6. **Mobile Optimization:** Responsive design for tablet/mobile devices

---

## Author

**Rahul Kumar Singh**  
Version: v14.0 – December 2025  
License: MIT License

---

## License

Copyright (c) 2025 Rahul Kumar Singh. All rights reserved.

Unauthorized commercial use is prohibited without prior permission.

**Disclaimer:** This code is provided for academic and research purposes only. It is not intended for use in production or real-world trading systems without proper validation and risk assessment.
