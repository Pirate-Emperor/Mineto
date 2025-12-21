# MineTo: Mineral Forecasting Platform

**Competition:** PLUTUS - Mineral Forecasting Hackathon | **Team:** PirateFleet | **Members:** 2

---

## Overview

MineTo is a data analytics and machine learning platform for forecasting India's critical mineral (Copper, Lithium, Graphite) trade patterns. Leveraging EXIM data from DGCI&S, it provides strategic insights on import dependency, trade trends, and supply-demand forecasts through advanced statistical analysis and predictive modelling.

---

## Objectives

**EXIM Analysis** — Analyze 30 critical minerals' trade data; identify patterns, volumes, values, and key partners; assess dependency ratios; apply ANOVA for comparative insights.

**Trend Analysis** — Temporal analysis (2017-18–present); identify seasonal patterns, cyclical trends, and price correlations with global markets.

**ML Forecasting** — Develop ARIMA/LSTM/hybrid predictive models; generate 6-12 month and 2-3 year forecasts; validate with MAE, MAPE, RMSE, R² metrics.

**Advanced Features** — State-level mineral extraction mapping; critical mineral framework; trade partner network analysis; demand-supply gap forecasting.

---

## Project Architecture

| Phase | Component | Deliverable |
|-------|-----------|-------------|
| **I** | Data Extraction | Structured EXIM dataset (Monthly/Yearly/Foreign) |
| **II** | EDA & Analysis | Statistical insights, ANOVA results, dependency mapping |
| **III** | ML Training | ARIMA, LSTM models with performance validation |
| **IV** | UI (Gradio) | Interactive MVP with filters, forecasts, visualizations |

---

## Tech Stack

**Data Processing:** Python, Selenium, Pandas, NumPy  
**Analysis:** Scikit-learn, ANOVA, Statistical modelling  
**ML/Forecasting:** ARIMA, LSTM (TensorFlow/Keras)  
**Visualization:** Matplotlib, Seaborn, Plotly  
**Interface:** Gradio  
**Data Source:** DGCI&S, Ministry of Commerce & Industry (Trade Statistics)

---

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Run pipeline
python Phase_I_Data_Extraction/extract.py      # Extract data
python Phase_II_EDA/analysis.py                # EDA & ANOVA
python Phase_III_ML_Training/train_models.py   # Train forecasts
python Phase_IV_UI/app.py                      # Launch dashboard
```

---

## Key Deliverables

- **Analysis Report** — EXIM trends, dependency assessment, model comparison, forecasts with confidence intervals
- **Critical Mineral Dashboard** — Import dependency matrix, state-wise mapping, trade networks, supply-gap forecasting
- **Working MVP** — Interactive Gradio interface for non-technical exploration, filtering, and real-time insights

---

## Project Structure

```
MineTo/
├── Phase_I_Data_Extraction/        # EXIM data extraction
├── Phase_II_EDA/                   # Statistical analysis & ANOVA
├── Phase_III_ML_Training/          # ARIMA/LSTM model development
├── Phase_IV_UI/                    # Gradio dashboard
├── data/                           # Raw & processed datasets
├── requirements.txt
└── README.md
```

---

**References:** DGCI&S, Ministry of Commerce & Industry (Trade Statistics) | **License:** Hackathon Submission | **Updated:** December 2025
