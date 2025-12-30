# Phase III: Machine Learning Training & Forecasting

## Overview

Phase III implements a comprehensive machine learning framework for forecasting critical mineral trade patterns using both traditional and advanced deep learning approaches. The system evaluates multiple forecasting methodologies to identify optimal predictive models for import/export value and quantity forecasting.

---

## Table of Contents

- [Architecture](#architecture)
- [Forecasting Approaches](#forecasting-approaches)
  - [Legacy Forecasting Methods](#legacy-forecasting-methods)
  - [Advanced ML Approaches](#advanced-ml-approaches)
- [Performance Results](#performance-results)
- [Forecasting Visualizations](#forecasting-visualizations)
- [Implementation Details](#implementation-details)
- [Usage](#usage)

---

## Architecture

The Phase III ML training pipeline consists of two distinct forecasting frameworks:

### **Legacy Forecasting** (`train_models.py`)
Traditional time series models including ARIMA, LSTM, and Hybrid ARIMA-LSTM approaches. These models provide baseline forecasting capabilities with well-established statistical methods.

### **Advanced ML Training** (`train_models_v2.py`)
State-of-the-art hierarchical and multivariate forecasting approaches designed to capture complex patterns in mineral trade data through:
- Hierarchical bottom-up aggregation
- Multivariate feature integration
- Combined hierarchical-multivariate modeling
- Alternative machine learning methods (XGBoost)

---

## Forecasting Approaches

### Legacy Forecasting Methods

The legacy forecasting system implements three complementary modeling strategies to capture different temporal patterns in critical mineral trade data.

#### **1. ARIMA (AutoRegressive Integrated Moving Average)**

ARIMA models capture linear temporal dependencies and seasonal patterns through statistical decomposition. The model employs SARIMA (Seasonal ARIMA) configuration to account for cyclical trade patterns.

**Architecture:**
- Order: (p, d, q) = (1, 1, 1)
- Seasonal Order: (P, D, Q, s) = (1, 1, 1, 12)
- Stationarity enforcement: Disabled for flexibility
- Invertibility enforcement: Disabled for stability

**Strengths:**
- Effective for capturing long-term trends
- Interpretable model parameters
- Computationally efficient

**Limitations:**
- Assumes linear relationships
- Limited capacity for non-linear patterns
- Sensitive to outliers and structural breaks

#### **2. LSTM (Long Short-Term Memory)**

LSTM networks leverage recurrent neural architecture to model complex non-linear temporal dependencies through memory cells and gating mechanisms.

**Architecture:**
- Input: Sequence of 12 previous time steps
- Layer 1: LSTM(128) with ReLU activation + Return sequences
- Dropout: 20% regularization
- Layer 2: LSTM(64) with ReLU activation
- Dropout: 20% regularization
- Dense Layer: 32 neurons with ReLU activation
- Output: Single value prediction

**Training Configuration:**
- Optimizer: Adam (learning_rate=0.001)
- Loss Function: Mean Squared Error (MSE)
- Epochs: 50-100 with early stopping
- Batch Size: 8-16
- Callbacks: Early stopping (patience=10), Learning rate reduction

**Strengths:**
- Captures non-linear patterns effectively
- Learns long-term dependencies
- Adaptive to complex temporal structures

**Limitations:**
- Requires substantial training data
- Prone to overfitting on small datasets
- Computationally intensive

#### **3. Hybrid ARIMA-LSTM**

The hybrid approach combines ARIMA's linear modeling capabilities with LSTM's non-linear pattern recognition through residual modeling.

**Methodology:**
1. **ARIMA Component:** Models primary linear trends and seasonality
2. **Residual Extraction:** Calculates differences between actual values and ARIMA predictions
3. **LSTM Component:** Models residual patterns to capture non-linear dynamics
4. **Final Prediction:** Combines ARIMA forecast with LSTM residual forecast

**Formula:**
```
Final Forecast = ARIMA Prediction + LSTM Residual Prediction
```

**Strengths:**
- Combines linear and non-linear modeling
- Reduces prediction bias
- Often achieves superior accuracy

**Limitations:**
- Increased model complexity
- Longer training time
- Requires careful hyperparameter tuning

---

### Advanced ML Approaches

The advanced forecasting framework implements four sophisticated approaches designed to handle hierarchical trade data structures and multivariate feature interactions.

#### **Approach 1: Hierarchical Bottom-Up Forecaster**

This approach trains individual LSTM models for each HS (Harmonized System) code and aggregates predictions to generate total trade forecasts.

**Architecture:**
- **Per HS-Code LSTM:**
  - LSTM(8) with ReLU activation
  - Dropout: 20% regularization
  - Dense output layer
- **Sequence Length:** 6 time steps
- **Batch Size:** 2 (adaptive to data size)
- **Aggregation:** Summation across all HS-code predictions

**Methodology:**
1. Partition dataset by HS codes
2. Train separate LSTM model for each HS code
3. Generate individual forecasts
4. Aggregate predictions to obtain total trade value/quantity

**Strengths:**
- Captures HS-code-specific patterns
- Robust to sparse data at individual code level
- Scalable to new HS codes

**Limitations:**
- Requires sufficient data per HS code
- Computational cost scales with number of codes
- May miss cross-code interactions

#### **Approach 2: Multivariate LSTM Forecaster**

Single LSTM model trained on aggregated time series with multiple input features (value and quantity) to capture inter-feature relationships.

**Architecture:**
- **Input Features:** Value + Quantity (2 features)
- **Layer 1:** LSTM(16) with ReLU activation + Return sequences
- **Dropout:** 20% regularization
- **Layer 2:** Dense(8) with ReLU activation
- **Output:** Single value prediction
- **Feature Scaling:** MinMaxScaler applied independently to each feature

**Methodology:**
1. Aggregate trade data by date (sum across HS codes)
2. Create multivariate sequences [value, quantity]
3. Train LSTM on joint feature space
4. Predict target metric (value or quantity)

**Strengths:**
- Leverages correlations between value and quantity
- Reduces dimensionality compared to hierarchical approach
- Faster training on aggregated data

**Limitations:**
- Loses HS-code-level granularity
- Requires both value and quantity data
- May underperform if features are weakly correlated

#### **Approach 3: Combined Hierarchical-Multivariate Forecaster**

Integrates hierarchical modeling with multivariate features, training separate LSTM models for each HS code using both value and quantity inputs.

**Architecture:**
- **Per HS-Code Multivariate LSTM:**
  - LSTM(8) with ReLU activation
  - Dropout: 20% regularization
  - Dense(4) with ReLU activation
  - Dense output layer
- **Input Features:** Value + Quantity per HS code
- **Sequence Length:** 6 time steps
- **Aggregation:** Summation across HS-code predictions

**Methodology:**
1. Partition dataset by HS codes
2. For each HS code, create multivariate sequences
3. Train LSTM model with [value, quantity] inputs
4. Generate predictions per HS code
5. Aggregate predictions

**Strengths:**
- Captures both HS-code-specific and inter-feature patterns
- Most comprehensive approach
- Often achieves best accuracy

**Limitations:**
- High computational cost
- Requires complete data (value + quantity) per HS code
- Complex training pipeline

#### **Approach 4: XGBoost Forecaster**

Gradient boosting ensemble method that transforms time series forecasting into supervised learning using lag features.

**Architecture:**
- **Algorithm:** XGBoost Regressor
- **Estimators:** 50 trees
- **Max Depth:** 4
- **Learning Rate:** 0.1
- **Lag Features:** 6 previous time steps

**Methodology:**
1. Aggregate trade data by date
2. Create lag feature matrix [t-6, t-5, ..., t-1]
3. Train XGBoost regressor
4. Predict next time step iteratively

**Strengths:**
- Fast training and inference
- Robust to outliers
- Effective for non-linear patterns

**Limitations:**
- Iterative forecasting can accumulate errors
- Less effective for long-term forecasting
- Requires careful feature engineering

---

## Performance Results

### Advanced ML Training Results

Performance metrics for copper trade forecasting across four advanced approaches:

#### **Copper Imports - Value**

| Approach | MAPE | R² | MAE | RMSE |
|----------|------|-----|-----|------|
| **Hierarchical Bottom-Up** | 83.89% | -0.6731 | 189.12 | 229.75 |
| **Multivariate LSTM** | 45.01% | -0.8768 | 195.08 | 243.33 |
| **Combined Enhanced** | 86.36% | -0.7525 | 196.10 | 235.14 |
| **XGBoost** | 60.21% | -2.5764 | 276.10 | 335.91 |

**Analysis:** Multivariate LSTM achieved the lowest MAPE (45.01%), indicating superior short-term forecasting accuracy. All approaches exhibited negative R² values, suggesting challenges in capturing the complex volatility of copper import values.

#### **Copper Imports - Quantity**

| Approach | MAPE | R² | MAE | RMSE |
|----------|------|-----|-----|------|
| **Hierarchical Bottom-Up** | 1668.78% | -0.1879 | 2,794,508,898.79 | 3,073,329,081.44 |
| **Multivariate LSTM** | 44.12% | -0.9566 | 196.80 | 248.46 |
| **Combined Enhanced** | 88.48% | -0.8555 | 198.85 | 241.95 |
| **XGBoost** | 201.84% | -0.3171 | 1,914,010,684.68 | 3,236,146,801.55 |

**Analysis:** Multivariate LSTM significantly outperformed other approaches with MAPE of 44.12%. The hierarchical approach struggled with quantity forecasting, likely due to high variance in individual HS-code quantities.

#### **Copper Exports - Value**

| Approach | MAPE | R² | MAE | RMSE |
|----------|------|-----|-----|------|
| **Hierarchical Bottom-Up** | 18.44% | -0.5028 | 22.52 | 31.02 |
| **Multivariate LSTM** | **14.36%** | **-0.0630** | **17.84** | **26.09** |
| **Combined Enhanced** | 20.03% | -0.6664 | 24.30 | 32.66 |
| **XGBoost** | 23.29% | -1.0222 | 27.61 | 35.98 |

**Analysis:** Multivariate LSTM achieved the best performance across all metrics. Export value forecasting demonstrated lower MAPE compared to imports, suggesting more predictable export patterns.

#### **Copper Exports - Quantity**

| Approach | MAPE | R² | MAE | RMSE |
|----------|------|-----|-----|------|
| **Hierarchical Bottom-Up** | 509.47% | -69.5471 | 447,572,587.74 | 832,061,671.03 |
| **Multivariate LSTM** | 13.90% | -0.0449 | 17.48 | 25.86 |
| **Combined Enhanced** | **13.61%** | **0.2120** | **16.44** | **22.46** |
| **XGBoost** | 60.73% | -0.7103 | 106,096,717.84 | 129,556,125.54 |

**Analysis:** Combined Enhanced approach achieved the best performance with MAPE of 13.61% and the only positive R² value (0.2120), demonstrating effective modeling of export quantity patterns.

---

### Legacy Forecasting Results

#### **Copper Imports - Value**

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| **ARIMA** | 263.04 | 304.92 | 52.64% | -0.6838 |
| **LSTM** | 239.77 | 273.21 | **39.89%** | -0.3518 |
| **Hybrid** | 285.42 | 321.84 | 53.00% | -0.8759 |

**6-Month Forecast (2025-11 to 2026-04):**

| Date | ARIMA | LSTM | Hybrid |
|------|-------|------|--------|
| 2025-11-01 | 299.11 | 198.92 | 127.56 |
| 2025-12-01 | 682.31 | 199.43 | 518.48 |
| 2026-01-01 | 596.06 | 187.96 | 426.87 |
| 2026-02-01 | 648.18 | 175.54 | 473.08 |
| 2026-03-01 | 751.93 | 158.68 | 568.82 |
| 2026-04-01 | 599.56 | 147.48 | 410.47 |

**Analysis:** LSTM achieved the lowest MAPE (39.89%), demonstrating competitive performance with advanced approaches. The model forecasts show declining trends for LSTM predictions while ARIMA predictions exhibit higher volatility.

#### **Copper Imports - Quantity**

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| **ARIMA** | 3,819,243,964.75 | 4,200,103,360.66 | 254.66% | -0.4304 |
| **LSTM** | 3,832,373,726.20 | 4,131,711,868.14 | 341.57% | -0.3842 |
| **Hybrid** | 4,020,562,636.75 | 4,473,751,854.23 | **211.37%** | -0.6228 |

**6-Month Forecast (2025-11 to 2026-04):**

| Date | ARIMA | LSTM | Hybrid |
|------|-------|------|--------|
| 2025-11-01 | 3.36B | -1.05B | 2.33B |
| 2025-12-01 | 4.81B | -1.02B | 3.83B |
| 2026-01-01 | 3.55B | -1.06B | 2.58B |
| 2026-02-01 | 3.30B | -1.16B | 2.19B |
| 2026-03-01 | 1.49B | -1.18B | 0.30B |
| 2026-04-01 | 2.20B | -1.31B | 1.00B |

**Analysis:** All models struggled with quantity forecasting, with LSTM producing negative predictions (indicating model limitations). Hybrid achieved the lowest MAPE despite high absolute error values.

#### **Copper Exports - Value**

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| **ARIMA** | 24.39 | 33.90 | **17.58%** | -0.9500 |
| **LSTM** | 33.01 | 40.91 | 24.39% | -1.8395 |
| **Hybrid** | 24.99 | 34.42 | 18.07% | -1.0107 |

**6-Month Forecast (2025-11 to 2026-04):**

| Date | ARIMA | LSTM | Hybrid |
|------|-------|------|--------|
| 2025-11-01 | 112.51 | 20.95 | 96.56 |
| 2025-12-01 | 104.13 | 20.96 | 88.66 |
| 2026-01-01 | 111.21 | 19.29 | 95.23 |
| 2026-02-01 | 87.91 | 16.71 | 71.48 |
| 2026-03-01 | 82.11 | 14.05 | 65.02 |
| 2026-04-01 | 94.01 | 10.68 | 75.97 |

**Analysis:** ARIMA achieved the best MAPE (17.58%) for export value forecasting. LSTM predictions show significant underestimation, while ARIMA and Hybrid forecasts exhibit more realistic magnitudes.

#### **Copper Exports - Quantity**

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| **ARIMA** | 105,327,747.61 | 131,035,089.30 | **61.23%** | -0.0267 |
| **LSTM** | 110,816,860.60 | 133,425,259.69 | 61.19% | -0.0645 |
| **Hybrid** | 108,849,856.21 | 133,669,678.85 | 66.68% | -0.0684 |

**6-Month Forecast (2026-01 to 2026-06):**

| Date | ARIMA | LSTM | Hybrid |
|------|-------|------|--------|
| 2026-01-01 | 192.28M | 121.72M | 177.76M |
| 2026-02-01 | 186.77M | 114.22M | 170.84M |
| 2026-03-01 | 200.69M | 100.38M | 187.16M |
| 2026-04-01 | 142.54M | 90.09M | 128.39M |
| 2026-05-01 | 245.66M | 81.99M | 230.84M |
| 2026-06-01 | 173.47M | 73.35M | 156.60M |

**Analysis:** ARIMA and LSTM achieved nearly identical MAPE (~61%), with R² values closest to zero indicating moderate predictive capability. Export quantity forecasting proved challenging for all legacy models.

---

## Forecasting Visualizations

### Advanced ML Forecasting (train_models_v2.py)

#### Copper Imports - Value

![Hierarchical Forecasting](public/forecasting_copper_imports_value_hierarchical.png)
*Figure 1: Hierarchical Bottom-Up approach forecasting for copper import values showing aggregated predictions from individual HS-code models*

![Multivariate Forecasting](public/forecasting_copper_imports_value_multivariate.png)
*Figure 2: Multivariate LSTM forecasting leveraging both value and quantity features for improved prediction accuracy*

![Combined Forecasting](public/forecasting_copper_imports_value_combined.png)
*Figure 3: Combined Hierarchical-Multivariate approach integrating HS-code-level modeling with multivariate features*

![XGBoost Forecasting](public/forecasting_copper_imports_value_xgboost.png)
*Figure 4: XGBoost ensemble forecasting using gradient boosting on lag feature representations*

#### Copper Imports - Quantity

![Hierarchical Forecasting](public/forecasting_copper_imports_quantity_hierarchical.png)
*Figure 5: Hierarchical forecasting for copper import quantities demonstrating challenges with high-variance quantity data*

![Multivariate Forecasting](public/forecasting_copper_imports_quantity_multivariate.png)
*Figure 6: Multivariate approach achieving superior quantity forecasting through joint value-quantity modeling*

![Combined Forecasting](public/forecasting_copper_imports_quantity_combined.png)
*Figure 7: Combined approach forecasting for import quantities with enhanced pattern recognition*

![XGBoost Forecasting](public/forecasting_copper_imports_quantity_xgboost.png)
*Figure 8: XGBoost forecasting for import quantities showing alternative non-neural approach performance*

#### Copper Exports - Value

![Hierarchical Forecasting](public/forecasting_copper_exports_value_hierarchical.png)
*Figure 9: Hierarchical forecasting for copper export values capturing HS-code-specific export patterns*

![Multivariate Forecasting](public/forecasting_copper_exports_value_multivariate.png)
*Figure 10: Multivariate LSTM achieving optimal export value forecasting with lowest MAPE (14.36%)*

![Combined Forecasting](public/forecasting_copper_exports_value_combined.png)
*Figure 11: Combined approach for export values demonstrating comprehensive modeling capabilities*

![XGBoost Forecasting](public/forecasting_copper_exports_value_xgboost.png)
*Figure 12: XGBoost export value forecasting providing baseline comparison for neural approaches*

#### Copper Exports - Quantity

![Hierarchical Forecasting](public/forecasting_copper_exports_quantity_hierarchical.png)
*Figure 13: Hierarchical forecasting for export quantities revealing limitations with sparse HS-code data*

![Multivariate Forecasting](public/forecasting_copper_exports_quantity_multivariate.png)
*Figure 14: Multivariate forecasting achieving competitive export quantity predictions*

![Combined Forecasting](public/forecasting_copper_exports_quantity_combined.png)
*Figure 15: Combined Enhanced approach achieving best export quantity performance (MAPE: 13.61%, R²: 0.2120)*

![XGBoost Forecasting](public/forecasting_copper_exports_quantity_xgboost.png)
*Figure 16: XGBoost export quantity forecasting demonstrating moderate predictive capability*

### Legacy Forecasting Visualizations

#### Copper Imports - Value

![Legacy Forecast - Imports Value](public/legacy_forecast_copper_imports_value.png)
*Figure 17: Legacy forecasting comparison for copper import values showing ARIMA, LSTM, and Hybrid predictions with LSTM achieving lowest MAPE (39.89%)*

#### Copper Imports - Quantity

![Legacy Forecast - Imports Quantity](public/legacy_forecast_copper_imports_quantity.png)
*Figure 18: Legacy forecasting for copper import quantities demonstrating challenges with high-magnitude quantity predictions*

#### Copper Exports - Value

![Legacy Forecast - Exports Value](public/legacy_forecast_copper_exports_value.png)
*Figure 19: Legacy forecasting for copper export values with ARIMA achieving optimal performance (MAPE: 17.58%)*

#### Copper Exports - Quantity

![Legacy Forecast - Exports Quantity](public/legacy_forecast_copper_exports_quantity.png)
*Figure 20: Legacy forecasting comparison for export quantities showing moderate predictive capabilities across all three models*

---

## Usage

### Legacy Forecasting

```python
from train_models import TimeSeriesForecaster

# Initialize forecaster
forecaster = TimeSeriesForecaster(
    mineral_name='copper',
    data_type='value',
    flow_type='imports'
)

# Load data
forecaster.load_data('imports_copper_value.csv')

# Prepare train-test split
forecaster.prepare_train_test_split(test_size=0.2)

# Train models
forecaster.train_arima_model()
forecaster.train_lstm_model(epochs=50)
forecaster.train_hybrid_model(epochs=50)

# Generate forecasts
forecast_6m = forecaster.forecast_future(horizon_months=6)
forecast_12m = forecaster.forecast_future(horizon_months=12)

# Save models and visualizations
forecaster.save_models()
forecaster.plot_results()
```

### Advanced ML Training

```python
from train_models_v2 import (
    DataLoader,
    HierarchicalBottomUpForecaster,
    MultivariateForecaster,
    CombinedHierarchicalMultivariateForecaster,
    AlternativeMLForecaster,
    compare_all_approaches
)

# Option 1: Compare all approaches
results, forecasters = compare_all_approaches(
    value_file='imports_copper_value.csv',
    quantity_file='imports_copper_quantity.csv',
    target_metric='value',
    epochs=50
)

# Option 2: Train individual approach
data = DataLoader.load_data('imports_copper_value.csv', 'imports_copper_quantity.csv')

# Hierarchical approach
h_forecaster = HierarchicalBottomUpForecaster(data, target_metric='value')
h_forecaster.train_hierarchical(epochs=50)
predictions, _ = h_forecaster.predict_hierarchical(steps=6)

# Multivariate approach
m_forecaster = MultivariateForecaster(data)
m_forecaster.train(epochs=50)
predictions = m_forecaster.predict(steps=6)
```

### Jupyter Notebook

The `train_models_notebook.ipynb` provides interactive training with step-by-step execution:

```bash
jupyter notebook train_models_notebook.ipynb
```

**Notebook Sections:**
1. Data loading and exploration
2. Train-test split visualization
3. ARIMA model training
4. LSTM model training
5. Hybrid model training
6. Model comparison
7. Multi-horizon forecasting
8. Results visualization
9. Batch processing for multiple minerals

---

## Key Findings

### Performance Summary

1. **Best Overall Approach:** Multivariate LSTM consistently achieved competitive MAPE scores across most scenarios
2. **Export Forecasting:** Generally more accurate than import forecasting (lower MAPE values)
3. **Value vs. Quantity:** Value forecasting significantly outperformed quantity forecasting
4. **Combined Enhanced:** Achieved the only positive R² value (0.2120) for copper export quantities

### Recommendations

1. **For Export Value Forecasting:** Use Multivariate LSTM (MAPE: 14.36%)
2. **For Export Quantity Forecasting:** Use Combined Enhanced approach (MAPE: 13.61%)
3. **For Import Forecasting:** Consider ensemble of Multivariate LSTM and legacy LSTM
4. **For Production Deployment:** Implement model selection based on recent validation performance

### Challenges Identified

1. **High Variance:** Quantity data exhibits extreme volatility
2. **Negative R² Values:** Indicates models perform worse than baseline mean predictions for many scenarios
3. **Hierarchical Limitations:** Struggles with sparse data at HS-code level
4. **Long-term Forecasting:** Accuracy degrades significantly beyond 6-month horizon

---

## Future Enhancements

1. **Ensemble Methods:** Combine predictions from multiple approaches using weighted averaging
2. **Attention Mechanisms:** Integrate transformer architecture for improved sequence modeling
3. **External Features:** Incorporate macroeconomic indicators, commodity prices, and policy changes
4. **Uncertainty Quantification:** Implement Bayesian approaches for confidence interval estimation
5. **Adaptive Models:** Develop online learning frameworks for continuous model updating

---

## Author

**Rahul Kumar Singh**  
Version: v2.0 – December 2025  
License: MIT License

---

## License

Copyright (c) 2025 Rahul Kumar Singh. All rights reserved.

Unauthorized commercial use is prohibited without prior permission.

**Disclaimer:** This code is provided for academic and research purposes only. It is not intended for use in production or real-world trading systems without proper validation and risk assessment.

---

## References

1. Box, G. E. P., & Jenkins, G. M. (1976). *Time Series Analysis: Forecasting and Control*
2. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation
3. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD
4. Zhang, G. P. (2003). *Time series forecasting using a hybrid ARIMA and neural network model*. Neurocomputing
