"""
Author: Rahul Kumar Singh
Version: v14.0 – December 2025
License: MIT License

Copyright (c) 2025 Rahul Kumar Singh. All rights reserved.
Unauthorized commercial use is prohibited without prior permission.

Disclaimer:
This code is provided for academic and research purposes only.
It is not intended for use in production or real-world security systems.

Critical Minerals Trade Forecasting System
Phase IV: Interactive Gradio Application with Enhanced ML Training

This application provides:
1. Dataset visualization and exploration
2. EXIM Analysis with dependency ratios and ANOVA
3. Trend Analysis with seasonal patterns and correlations
4. ML Training with 4 forecasting approaches (Hierarchical, Multivariate, Combined, XGBoost) + model persistence
5. ML Forecasting tab with visualization using saved models
6. Legacy ML Forecasting tab with ARIMA/LSTM/Hybrid
7. Model performance comparison
8. Export functionality for forecasts
9. Confidence intervals and detailed statistics
"""


import gradio as gr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import json
import pickle
from datetime import datetime
from scipy import stats
from scipy.stats import f_oneway
import warnings
warnings.filterwarnings('ignore')

# Import forecasting module
import sys
sys.path.append('Phase_III_ML_Training')

# Try importing enhanced ML training module
try:
    from train_models_v2 import compare_all_approaches, ProgressTracker
    from train_models import TimeSeriesForecaster
    ML_MODULE_AVAILABLE = True
except:
    try:
        from train_models import TimeSeriesForecaster
        ML_MODULE_AVAILABLE = True
    except:
        print("Warning: Could not import train_models. Forecasting may not work.")
        ML_MODULE_AVAILABLE = False


class MineralTradeApp:
    """
    Gradio application for critical minerals trade data visualization, forecasting,
    and comprehensive EXIM/Trend analysis with ML training and forecasting capabilities.
    """

    def __init__(self):
        self.minerals = [
            '8112', 'antimony', 'berylium', 'bismuth', 'cadmium', 'cobalt',
            'copper', 'germanium', 'graphite', 'lithium', 'molybdenum',
            'nickel', 'niobium', 'phosphorous', 'platinum', 'potash',
            'rare-earth', 'rhenium', 'selenium', 'silicon', 'strontium',
            'tantalum', 'tellurium', 'tin', 'titanium', 'tungsten',
            'vanadium', 'zirconium'
        ]
        self.data_cache = {}

    def load_mineral_data(self, mineral, flow_type, data_type):
        """Load data for a specific mineral."""
        cache_key = f"{flow_type}_{mineral}_{data_type}"
        if cache_key in self.data_cache:
            return self.data_cache[cache_key]

        # Try different possible paths
        possible_paths = [
            f'Phase_I_Data_Extraction/{flow_type}/{data_type}/{flow_type}_{mineral}_{data_type}.csv',
            f'../{flow_type}/{data_type}/{flow_type}_{mineral}_{data_type}.csv',
            f'{flow_type}_{mineral}_{data_type}.csv'
        ]

        for path in possible_paths:
            if os.path.exists(path):
                df = pd.read_csv(path)

                # Create date column
                df['date'] = pd.to_datetime(
                    df['year'].astype(str) + '-' + df['month'].astype(str),
                    format='%Y-%B',
                    errors='coerce'
                )

                # Clean numeric columns
                if data_type == 'value':
                    col = 'value_current_month'
                else:
                    col = 'quantity_current_month'

                df[col] = df[col].astype(str).str.replace(',', '').replace('-', '0')
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

                self.data_cache[cache_key] = df
                return df

        return None

    def visualize_dataset(self, mineral, flow_type, data_type, aggregation='total'):
        """Create interactive visualizations for the dataset."""
        df = self.load_mineral_data(mineral, flow_type, data_type)
        if df is None:
            return None, "Data file not found. Please check file paths."

        # Prepare data
        col = 'value_current_month' if data_type == 'value' else 'quantity_current_month'

        if aggregation == 'total':
            # Aggregate by date
            agg_df = df.groupby('date')[col].sum().reset_index()
            agg_df.columns = ['date', 'value']
            agg_df = agg_df.sort_values('date')

            # Create time series plot
            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=agg_df['date'],
                y=agg_df['value'],
                mode='lines+markers',
                name=f'{mineral.title()} {flow_type.title()}',
                line=dict(width=2, color='#1f77b4'),
                marker=dict(size=4)
            ))

            title = f"{mineral.title()} {flow_type.title()} - {data_type.title()} Over Time"
            yaxis_title = f'{data_type.title()} (USD Million)' if data_type == 'value' else f'{data_type.title()}'

        else:  # by_hs_code
            # Get top 10 HS codes by total value
            top_hs = df.groupby('hs_code')[col].sum().nlargest(10).index
            df_top = df[df['hs_code'].isin(top_hs)]

            # Aggregate by date and HS code
            agg_df = df_top.groupby(['date', 'hs_code', 'description'])[col].sum().reset_index()
            agg_df.columns = ['date', 'hs_code', 'description', 'value']
            agg_df = agg_df.sort_values('date')

            # Create stacked area chart
            fig = go.Figure()

            for hs_code in top_hs:
                hs_data = agg_df[agg_df['hs_code'] == hs_code]
                description = hs_data['description'].iloc[0][:50]

                fig.add_trace(go.Scatter(
                    x=hs_data['date'],
                    y=hs_data['value'],
                    mode='lines',
                    name=f'{hs_code}: {description}',
                    stackgroup='one',
                    hovertemplate='%{y:,.0f}'
                ))

            title = f"{mineral.title()} {flow_type.title()} - Top 10 HS Codes"
            yaxis_title = f'{data_type.title()} (USD Million)' if data_type == 'value' else f'{data_type.title()}'

        fig.update_layout(
            title=dict(text=title, font=dict(size=18, color='#2c3e50')),
            xaxis_title='Date',
            yaxis_title=yaxis_title,
            hovermode='x unified',
            template='plotly_white',
            height=600,
            showlegend=True,
            legend=dict(
                orientation='v',
                yanchor='top',
                y=1,
                xanchor='left',
                x=1.02
            )
        )

        # Generate summary statistics
        summary = f"""
### Dataset Summary

**Mineral:** {mineral.title()}
**Flow Type:** {flow_type.title()}
**Data Type:** {data_type.title()}

**Time Period:** {df['date'].min().strftime('%B %Y')} to {df['date'].max().strftime('%B %Y')}
**Total Observations:** {len(df):,}
**Unique HS Codes:** {df['hs_code'].nunique()}
**Date Range:** {(df['date'].max() - df['date'].min()).days // 30} months

**Value Statistics:**
- Mean: {df[col].mean():,.2f}
- Median: {df[col].median():,.2f}
- Min: {df[col].min():,.2f}
- Max: {df[col].max():,.2f}
- Std Dev: {df[col].std():,.2f}
"""

        return fig, summary

    def analyze_exim(self, mineral):
        """Comprehensive EXIM Analysis"""
        # Load both imports and exports data
        imports_val = self.load_mineral_data(mineral, 'imports', 'value')
        exports_val = self.load_mineral_data(mineral, 'exports', 'value')
        imports_qty = self.load_mineral_data(mineral, 'imports', 'quantity')
        exports_qty = self.load_mineral_data(mineral, 'exports', 'quantity')

        if imports_val is None or exports_val is None:
            return None, "Data not available for this mineral."

        # Aggregate time series
        col_val = 'value_current_month'
        col_qty = 'quantity_current_month'

        imports_val_agg = imports_val.groupby('date')[col_val].sum()
        exports_val_agg = exports_val.groupby('date')[col_val].sum()

        if imports_qty is not None and exports_qty is not None:
            imports_qty_agg = imports_qty.groupby('date')[col_qty].sum()
            exports_qty_agg = exports_qty.groupby('date')[col_qty].sum()

        # Create comparison figure
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Import vs Export Value', 'Trade Balance',
                           'Monthly Volume Comparison', 'Cumulative Trade'),
            specs=[[{'secondary_y': False}, {'secondary_y': False}],
                   [{'secondary_y': False}, {'secondary_y': False}]]
        )

        # Subplot 1: Value comparison
        fig.add_trace(
            go.Scatter(x=imports_val_agg.index, y=imports_val_agg.values,
                      name='Imports Value', line=dict(color='#e74c3c')),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(x=exports_val_agg.index, y=exports_val_agg.values,
                      name='Exports Value', line=dict(color='#2ecc71')),
            row=1, col=1
        )

        # Subplot 2: Trade Balance
        trade_balance = imports_val_agg - exports_val_agg
        colors = ['#e74c3c' if x > 0 else '#2ecc71' for x in trade_balance.values]

        fig.add_trace(
            go.Bar(x=trade_balance.index, y=trade_balance.values,
                  name='Trade Balance', marker=dict(color=colors)),
            row=1, col=2
        )

        # Subplot 3: Volume comparison
        if imports_qty is not None:
            fig.add_trace(
                go.Scatter(x=imports_qty_agg.index, y=imports_qty_agg.values,
                          name='Imports Qty', line=dict(color='#3498db')),
                row=2, col=1
            )

            fig.add_trace(
                go.Scatter(x=exports_qty_agg.index, y=exports_qty_agg.values,
                          name='Exports Qty', line=dict(color='#f39c12')),
                row=2, col=1
            )

        # Subplot 4: Cumulative trade
        cumsum_imports = imports_val_agg.cumsum()
        cumsum_exports = exports_val_agg.cumsum()

        fig.add_trace(
            go.Scatter(x=cumsum_imports.index, y=cumsum_imports.values,
                      name='Cumulative Imports', line=dict(color='#e74c3c', dash='dash')),
            row=2, col=2
        )

        fig.add_trace(
            go.Scatter(x=cumsum_exports.index, y=cumsum_exports.values,
                      name='Cumulative Exports', line=dict(color='#2ecc71', dash='dash')),
            row=2, col=2
        )

        fig.update_layout(height=900, title_text=f"{mineral.title()} - EXIM Analysis",
                         showlegend=True, hovermode='x unified')

        # Generate detailed analysis
        total_imports = imports_val_agg.sum()
        total_exports = exports_val_agg.sum()
        trade_balance_total = total_imports - total_exports
        dependency_ratio = (total_imports / (total_imports + total_exports)) * 100 if (total_imports + total_exports) > 0 else 0

        # ANOVA test
        f_stat, p_value = f_oneway(imports_val_agg[imports_val_agg > 0].values,
                                   exports_val_agg[exports_val_agg > 0].values)

        # HS Code breakdown
        top_import_hs = imports_val.groupby('description')[col_val].sum().nlargest(5)
        top_export_hs = exports_val.groupby('description')[col_val].sum().nlargest(5)

        analysis_text = f"""
### EXIM Analysis: {mineral.title()}

#### Trade Summary

- **Total Imports Value:** ${total_imports:,.2f}M
- **Total Exports Value:** ${total_exports:,.2f}M
- **Trade Balance:** ${trade_balance_total:,.2f}M
- **Dependency Ratio:** {dependency_ratio:.2f}%

#### Statistical Analysis (ANOVA)

- **F-Statistic:** {f_stat:.4f}
- **P-Value:** {p_value:.6f}
- **Interpretation:** {"Significant difference" if p_value < 0.05 else "No significant difference"}

#### Top 5 Import Categories
"""

        for desc, val in top_import_hs.items():
            analysis_text += f"- {desc[:60]}: ${val:,.2f}M\n"

        analysis_text += "\n#### Top 5 Export Categories\n"

        for desc, val in top_export_hs.items():
            analysis_text += f"- {desc[:60]}: ${val:,.2f}M\n"

        avg_monthly_import = imports_val_agg.mean()
        avg_monthly_export = exports_val_agg.mean()

        analysis_text += f"""
#### Key Metrics

- **Avg Monthly Imports:** ${avg_monthly_import:,.2f}M
- **Avg Monthly Exports:** ${avg_monthly_export:,.2f}M
- **Import Volatility:** ${imports_val_agg.std():,.2f}M
- **Export Volatility:** ${exports_val_agg.std():,.2f}M
"""

        return fig, analysis_text

    def analyze_trends(self, mineral):
        """Trend Analysis"""
        imports_val = self.load_mineral_data(mineral, 'imports', 'value')

        if imports_val is None:
            return None, "Data not available."

        col = 'value_current_month'

        # Aggregate by date
        imports_agg = imports_val.groupby('date')[col].sum().reset_index()
        imports_agg.columns = ['date', 'value']
        imports_agg = imports_agg.sort_values('date')

        # Extract components
        imports_agg['year'] = imports_agg['date'].dt.year
        imports_agg['month'] = imports_agg['date'].dt.month
        imports_agg['quarter'] = imports_agg['date'].dt.quarter

        # Calculate trends
        imports_agg['moving_avg_12'] = imports_agg['value'].rolling(window=12, min_periods=1).mean()
        imports_agg['moving_avg_6'] = imports_agg['value'].rolling(window=6, min_periods=1).mean()

        # Seasonal decomposition
        monthly_avg = imports_agg.groupby('month')['value'].mean()
        quarterly_avg = imports_agg.groupby('quarter')['value'].mean()
        yearly_avg = imports_agg.groupby('year')['value'].mean()

        # Create visualization
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Trend with Moving Averages', 'Seasonal Pattern (Monthly)',
                           'Quarterly Average', 'Yearly Trends',
                           'Year-over-Year Comparison', 'Growth Rate'),
            specs=[[{'secondary_y': False}, {'secondary_y': False}],
                   [{'secondary_y': False}, {'secondary_y': False}],
                   [{'secondary_y': False}, {'secondary_y': False}]]
        )

        # Subplot 1: Trend
        fig.add_trace(
            go.Scatter(x=imports_agg['date'], y=imports_agg['value'],
                      name='Monthly Value', line=dict(color='rgba(100,100,100,0.3)')),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(x=imports_agg['date'], y=imports_agg['moving_avg_12'],
                      name='12-Month MA', line=dict(color='#3498db', width=2)),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(x=imports_agg['date'], y=imports_agg['moving_avg_6'],
                      name='6-Month MA', line=dict(color='#e74c3c', width=2)),
            row=1, col=1
        )

        # Subplot 2: Monthly seasonal
        fig.add_trace(
            go.Bar(x=monthly_avg.index, y=monthly_avg.values,
                  name='Avg Monthly', marker=dict(color='#2ecc71')),
            row=1, col=2
        )

        # Subplot 3: Quarterly
        fig.add_trace(
            go.Bar(x=['Q1', 'Q2', 'Q3', 'Q4'], y=quarterly_avg.values,
                  name='Quarterly Avg', marker=dict(color='#f39c12')),
            row=2, col=1
        )

        # Subplot 4: Yearly
        fig.add_trace(
            go.Scatter(x=yearly_avg.index, y=yearly_avg.values,
                      mode='lines+markers', name='Yearly Avg',
                      line=dict(color='#9b59b6', width=3),
                      marker=dict(size=8)),
            row=2, col=2
        )

        # Subplot 5: YoY comparison
        years = sorted(imports_agg['year'].unique())[-3:] if len(imports_agg['year'].unique()) >= 3 else sorted(imports_agg['year'].unique())

        for year in years:
            year_data = imports_agg[imports_agg['year'] == year]
            fig.add_trace(
                go.Scatter(x=year_data['month'], y=year_data['value'],
                          name=f'Year {year}', mode='lines+markers'),
                row=3, col=1
            )

        # Subplot 6: Growth rate
        if len(yearly_avg) > 1:
            growth_rate = yearly_avg.pct_change() * 100
            colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in growth_rate.values]

            fig.add_trace(
                go.Bar(x=growth_rate.index[1:], y=growth_rate.values[1:],
                      name='YoY Growth %', marker=dict(color=colors)),
                row=3, col=2
            )

        fig.update_layout(height=1200, title_text=f"{mineral.title()} - Trend Analysis",
                         showlegend=True, hovermode='x unified')

        # Generate insights
        trend = "Increasing" if yearly_avg.iloc[-1] > yearly_avg.iloc[0] else "Decreasing"
        trend_strength = abs(yearly_avg.iloc[-1] - yearly_avg.iloc[0]) / yearly_avg.iloc[0] * 100
        seasonal_coefficient = (monthly_avg.max() - monthly_avg.min()) / monthly_avg.mean() * 100
        volatility = imports_agg['value'].std() / imports_agg['value'].mean() * 100
        peak_month = monthly_avg.idxmax()
        trough_month = monthly_avg.idxmin()

        month_names = {1: 'January', 2: 'February', 3: 'March', 4: 'April', 5: 'May',
                      6: 'June', 7: 'July', 8: 'August', 9: 'September', 10: 'October',
                      11: 'November', 12: 'December'}

        analysis_text = f"""
### Trend Analysis: {mineral.title()}

#### Long-term Trend
- **Direction:** {trend}
- **Overall Change:** {trend_strength:.2f}%
- **First Year Avg:** ${yearly_avg.iloc[0]:,.2f}M
- **Latest Year Avg:** ${yearly_avg.iloc[-1]:,.2f}M

#### Seasonality
- **Seasonal Coefficient:** {seasonal_coefficient:.2f}%
- **Peak Season:** {month_names[peak_month]} (${monthly_avg[peak_month]:,.2f}M)
- **Trough Season:** {month_names[trough_month]} (${monthly_avg[trough_month]:,.2f}M)
- **Seasonal Range:** ${monthly_avg.max() - monthly_avg.min():,.2f}M

#### Volatility
- **Coefficient of Variation:** {volatility:.2f}%
- **Standard Deviation:** ${imports_agg['value'].std():,.2f}M
- **Average Value:** ${imports_agg['value'].mean():,.2f}M
"""

        return fig, analysis_text

    def save_model(self, approach, mineral, flow_type, metric, forecasters_dict):
        """Save trained models and metadata"""
        model_dir = 'Phase_III_ML_Training/models/v2'
        os.makedirs(model_dir, exist_ok=True)

        model_file = f'{model_dir}/{approach}_{mineral}_{flow_type}_{metric}.pkl'
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        metadata = {
            'approach': approach,
            'mineral': mineral,
            'flow_type': flow_type,
            'metric': metric,
            'timestamp': timestamp,
            'forecasters': forecasters_dict
        }

        try:
            with open(model_file, 'wb') as f:
                pickle.dump(metadata, f)
            return True, f"Model saved: {model_file}"
        except Exception as e:
            return False, f"Failed to save: {str(e)}"

    def load_model(self, approach, mineral, flow_type, metric):
        """Load existing trained model"""
        model_file = f'Phase_III_ML_Training/models/v2/{approach}_{mineral}_{flow_type}_{metric}.pkl'

        if os.path.exists(model_file):
            try:
                with open(model_file, 'rb') as f:
                    metadata = pickle.load(f)
                return True, metadata['forecasters'], metadata['timestamp']
            except Exception as e:
                return False, None, None

        return False, None, None

    def run_ml_training(self, mineral, flow_type, data_type, epochs):
        """Run ML training with progress tracking and model saving"""
        if not ML_MODULE_AVAILABLE:
            return "ML Training module not available."

        try:
            # File paths
            value_file = f'Phase_I_Data_Extraction/{flow_type}/value/{flow_type}_{mineral}_value.csv'
            quantity_file = f'Phase_I_Data_Extraction/{flow_type}/quantity/{flow_type}_{mineral}_quantity.csv'

            if not os.path.exists(value_file):
                value_file = f'{flow_type}_{mineral}_value.csv'
            if not os.path.exists(quantity_file):
                quantity_file = f'{flow_type}_{mineral}_quantity.csv'

            if not os.path.exists(value_file):
                return f"Value file not found: {value_file}"

            # Create progress tracker
            progress = ProgressTracker(verbose=True)

            # Run training
            results, forecasters = compare_all_approaches(
                value_file=value_file,
                quantity_file=quantity_file if os.path.exists(quantity_file) else None,
                target_metric=data_type,
                epochs=int(epochs),
                progress=progress
            )

            # Format results
            output_text = progress.get_log()
            output_text += "\n\n" + "="*70 + "\n"
            output_text += "📊 FINAL RESULTS SUMMARY\n"
            output_text += "="*70 + "\n\n"

            approach_map = {
                'Hierarchical Bottom-Up': 'hierarchical',
                'Multivariate LSTM': 'multivariate',
                'Combined Enhanced': 'combined',
                'XGBoost': 'xgboost'
            }

            for approach, metrics in results.items():
                output_text += f"\n{approach}:\n"
                output_text += f" • MAPE: {metrics['MAPE']:.2f}%\n"
                output_text += f" • R^2: {metrics['R2']:.4f}\n"
                output_text += f" • MAE: {metrics['MAE']:,.2f}\n"
                output_text += f" • RMSE: {metrics['RMSE']:,.2f}\n"

                # Save model
                approach_key = approach_map.get(approach)
                if approach_key and approach_key in forecasters:
                    success, msg = self.save_model(
                        approach_key,
                        mineral,
                        flow_type,
                        data_type,
                        {approach_key: forecasters[approach_key]}
                    )
                    output_text += f" {msg}\n"

            output_text += f"\nModels saved! Use ML Forecasting tab to generate predictions.\n"
            return output_text

        except Exception as e:
            import traceback
            return f"Error: {str(e)}\n\n{traceback.format_exc()}"

    def run_ml_forecasting(self, mineral, flow_type, data_type, approach, months=6):
        """Run forecasting using saved ML models"""
        try:
            # Check for saved model
            model_exists, forecasters_dict, timestamp = self.load_model(approach, mineral, flow_type, data_type)

            if not model_exists or not forecasters_dict:
                return None, f"No trained model found for {approach}. Please train first in ML Training tab."

            output_text = f"Loaded model (trained: {timestamp})\n\n"

            # Load data
            df = self.load_mineral_data(mineral, flow_type, data_type)
            if df is None:
                return None, "Data file not found."

            col = 'value_current_month' if data_type == 'value' else 'quantity_current_month'
            df['date'] = pd.to_datetime(
                df['year'].astype(str) + '-' + df['month'].astype(str),
                format='%Y-%B', errors='coerce'
            )
            df[col] = df[col].astype(str).str.replace(',', '').replace('-', '0')
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

            # Aggregate historical data
            historical = df.groupby('date')[col].sum().reset_index()
            historical.columns = ['date', 'value']
            historical = historical.sort_values('date')

            # Get forecaster
            forecaster = forecasters_dict.get(approach)
            if not forecaster:
                return None, f"Forecaster {approach} not found."

            # Generate predictions
            output_text += f"{'='*70}\n"
            output_text += f"🔮 FORECAST: {approach.replace('_', ' ').title()}\n"
            output_text += f"{'='*70}\n\n"

            try:
                if hasattr(forecaster, 'predict_hierarchical'):
                    predictions, _ = forecaster.predict_hierarchical(steps=months)
                elif hasattr(forecaster, 'predict_aggregate'):
                    predictions, _ = forecaster.predict_aggregate(steps=months)
                elif hasattr(forecaster, 'predict'):
                    predictions = forecaster.predict(steps=months)
                else:
                    return None, "Forecaster method not recognized."
            except Exception as e:
                return None, f"Prediction error: {str(e)}"

            if predictions is None:
                return None, "Failed to generate predictions."

            # Create forecast dataframe
            last_date = historical['date'].max()
            forecast_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=months, freq='MS')
            forecast_df = pd.DataFrame({
                'date': forecast_dates,
                'forecast': predictions[:months]
            })

            # Create Plotly visualization
            fig = go.Figure()

            # Historical
            fig.add_trace(go.Scatter(
                x=historical['date'],
                y=historical['value'],
                mode='lines',
                name='Historical Data',
                line=dict(width=2, color='#2c3e50')
            ))

            # Forecast
            fig.add_trace(go.Scatter(
                x=forecast_df['date'],
                y=forecast_df['forecast'],
                mode='lines+markers',
                name=f'{approach.replace("_", " ").title()} Forecast',
                line=dict(width=2, color='#3498db', dash='dash'),
                marker=dict(size=8)
            ))

            # Confidence interval
            upper = forecast_df['forecast'] * 1.2
            lower = forecast_df['forecast'] * 0.8

            fig.add_trace(go.Scatter(
                x=list(forecast_df['date']) + list(forecast_df['date'][::-1]),
                y=list(upper) + list(lower[::-1]),
                fill='toself',
                fillcolor='rgba(52, 152, 219, 0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                name='Confidence (±20%)'
            ))

            fig.update_layout(
                title=f'{mineral.title()} {flow_type.title()} - {approach.replace("_", " ").title()} Forecast',
                xaxis_title='Date',
                yaxis_title=data_type.title(),
                hovermode='x unified',
                template='plotly_white',
                height=600
            )

            # Statistics
            output_text += f"\n📊 Forecast Statistics ({months} months):\n"
            output_text += f" • Start: {forecast_df['date'].iloc[0].strftime('%B %Y')}\n"
            output_text += f" • End: {forecast_df['date'].iloc[-1].strftime('%B %Y')}\n"
            output_text += f" • Mean: {forecast_df['forecast'].mean():,.2f}\n"
            output_text += f" • Min: {forecast_df['forecast'].min():,.2f}\n"
            output_text += f" • Max: {forecast_df['forecast'].max():,.2f}\n"
            output_text += f" • Std Dev: {forecast_df['forecast'].std():,.2f}\n"

            output_text += f"\n{'='*70}\n"
            output_text += "📈 Forecast Values:\n"
            output_text += f"{'='*70}\n\n"
            output_text += forecast_df.to_string(index=False)
            output_text += f"\n\nForecast complete!"

            return fig, output_text

        except Exception as e:
            import traceback
            return None, f"Error: {str(e)}\n\n{traceback.format_exc()}"

    def run_forecasting(self, mineral, testsize, flow_type, data_type, horizon, model_type):
        """Legacy forecasting function"""
        horizon_map = {
            '1-2 months': 2,
            '6-12 months': 9,
            '2-3 years': 30
        }

        months = horizon_map[horizon]

        df = self.load_mineral_data(mineral, flow_type, data_type)
        if df is None:
            return None, "Data file not found."

        try:
            if not ML_MODULE_AVAILABLE:
                return None, "Forecasting module not available."

            forecaster = TimeSeriesForecaster(mineral, data_type, flow_type)

            col = 'value_current_month' if data_type == 'value' else 'quantity_current_month'
            df['date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'].astype(str),
                                       format='%Y-%B', errors='coerce')

            df[col] = df[col].astype(str).str.replace(',', '').replace('-', '0')
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

            time_series = df.groupby('date')[col].sum().reset_index()
            time_series.columns = ['date', 'value']
            time_series = time_series.set_index('date').sort_index()

            forecaster.time_series = time_series
            train_data, test_data = forecaster.prepare_train_test_split(test_size=testsize)
            look_back = max((len(train_data)*2)//3,1)
            if model_type in ['ARIMA', 'All']:
                forecaster.train_arima_model()

            if model_type in ['LSTM', 'All']:
                forecaster.train_lstm_model(lookback=look_back, epochs=50, batch_size=8)

            if model_type in ['Hybrid', 'All']:
                forecaster.train_hybrid_model(lookback=look_back, epochs=50, batch_size=8)

            forecast_df = forecaster.forecast_future(months)

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=time_series.index,
                y=time_series['value'],
                mode='lines',
                name='Historical Data',
                line=dict(width=2, color='#2c3e50')
            ))

            colors = {'arima': '#e74c3c', 'lstm': '#3498db', 'hybrid': '#2ecc71'}

            for model_name in forecast_df.columns:
                if model_name in colors:
                    fig.add_trace(go.Scatter(
                        x=forecast_df.index,
                        y=forecast_df[model_name],
                        mode='lines+markers',
                        name=f'{model_name.upper()} Forecast',
                        line=dict(width=2, color=colors[model_name], dash='dash'),
                        marker=dict(size=6)
                    ))

            fig.update_layout(
                title=f'{mineral.title()} {flow_type.title()} - {horizon} Forecast',
                xaxis_title='Date',
                yaxis_title='Value',
                hovermode='x unified',
                template='plotly_white',
                height=600
            )

            metrics_summary = "### Model Performance Metrics\n\n"

            for model_name in ['arima', 'lstm', 'hybrid']:
                if model_name in forecaster.results and forecaster.results[model_name].get('metrics'):
                    metrics = forecaster.results[model_name]['metrics']
                    metrics_summary += f"**{model_name.upper()}:**\n"
                    metrics_summary += f"- MAE: {metrics['MAE']:,.2f}\n"
                    metrics_summary += f"- RMSE: {metrics['RMSE']:,.2f}\n"
                    metrics_summary += f"- MAPE: {metrics['MAPE']:.2f}%\n"
                    metrics_summary += f"- R^2: {metrics['R2']:.4f}\n\n"

            metrics_summary += "\n### Forecast Values (Next 6 Months)\n\n"
            metrics_summary += forecast_df.head(6).to_markdown()

            return fig, metrics_summary

        except Exception as e:
            return None, f"Forecasting error: {str(e)}"

    def create_comparison_chart(self, minerals_list, flow_type, data_type):
        """Compare multiple minerals"""
        if not minerals_list:
            return None, "Select at least one mineral."

        fig = go.Figure()

        for mineral in minerals_list:
            df = self.load_mineral_data(mineral, flow_type, data_type)
            if df is not None:
                col = 'value_current_month' if data_type == 'value' else 'quantity_current_month'
                agg_df = df.groupby('date')[col].sum().reset_index()
                agg_df.columns = ['date', 'value']
                agg_df = agg_df.sort_values('date')

                fig.add_trace(go.Scatter(
                    x=agg_df['date'],
                    y=agg_df['value'],
                    mode='lines',
                    name=mineral.title(),
                    line=dict(width=2)
                ))

        fig.update_layout(
            title=f'Comparison: {flow_type.title()} {data_type.title()}',
            xaxis_title='Date',
            yaxis_title='Value',
            hovermode='x unified',
            template='plotly_white',
            height=600
        )

        return fig, f"Comparing {len(minerals_list)} minerals"

    def build_interface(self):
        """Build the Gradio interface."""
        with gr.Blocks(title="MineTo", theme=gr.themes.Soft()) as app:
            gr.Markdown("""
# 🪨 MineTo: Critical Minerals Trade Forecasting System

### Interactive Data Visualization, Analysis & ML Forecasting Platform

Explore India's import/export data for 30 critical minerals with comprehensive
EXIM analysis, trend insights, and machine learning forecasting.
""")

            with gr.Tabs():

                # Tab 1: Dataset Visualization
                with gr.Tab("📊 Dataset Visualization"):
                    gr.Markdown("### Explore Trade Data")

                    with gr.Row():
                        viz_mineral = gr.Dropdown(
                            choices=self.minerals,
                            value='copper',
                            label="Select Mineral"
                        )

                    with gr.Row():
                        with gr.Column():
                            viz_flow = gr.Radio(
                                choices=['imports', 'exports'],
                                value='imports',
                                label="Flow Type"
                            )
                        with gr.Column():
                            viz_data = gr.Radio(
                                choices=['value', 'quantity'],
                                value='value',
                                label="Data Type"
                            )
                        with gr.Column():
                            viz_agg = gr.Radio(
                                choices=['total', 'by_hs_code'],
                                value='total',
                                label="Aggregation"
                            )

                    with gr.Row():
                        viz_btn = gr.Button("📈 Visualize", variant="primary")

                    with gr.Row():
                        viz_plot = gr.Plot(label="Interactive Chart")

                    with gr.Row():
                        viz_summary = gr.Markdown()

                    viz_btn.click(
                        fn=self.visualize_dataset,
                        inputs=[viz_mineral, viz_flow, viz_data, viz_agg],
                        outputs=[viz_plot, viz_summary]
                    )

                # Tab 2: EXIM Analysis
                with gr.Tab("🌐 EXIM Analysis"):
                    gr.Markdown("### Comprehensive Import-Export Analysis")

                    with gr.Row():
                        exim_mineral = gr.Dropdown(
                            choices=self.minerals,
                            value='copper',
                            label="Select Mineral"
                        )

                    with gr.Row():
                        exim_btn = gr.Button("🔍 Analyze EXIM", variant="primary")

                    with gr.Row():
                        exim_plot = gr.Plot(label="EXIM Analysis Charts")

                    with gr.Row():
                        exim_analysis = gr.Markdown()

                    exim_btn.click(
                        fn=self.analyze_exim,
                        inputs=[exim_mineral],
                        outputs=[exim_plot, exim_analysis]
                    )

                # Tab 3: Trend Analysis
                with gr.Tab("📈 Trend Analysis"):
                    gr.Markdown("### Temporal Analysis & Seasonal Patterns")

                    with gr.Row():
                        trend_mineral = gr.Dropdown(
                            choices=self.minerals,
                            value='copper',
                            label="Select Mineral"
                        )

                    with gr.Row():
                        trend_btn = gr.Button("📊 Analyze Trends", variant="primary")

                    with gr.Row():
                        trend_plot = gr.Plot(label="Trend Analysis Charts")

                    with gr.Row():
                        trend_analysis = gr.Markdown()

                    trend_btn.click(
                        fn=self.analyze_trends,
                        inputs=[trend_mineral],
                        outputs=[trend_plot, trend_analysis]
                    )

                # Tab 4: ML Training & Forecasting
                with gr.Tab("🚀 ML Training"):
                    gr.Markdown("""
### Train Multiple ML Models with Progress Tracking

**4 Different Forecasting Approaches:**
1. **Hierarchical Bottom-Up** - Separate models per HS code
2. **Multivariate LSTM** - Combined value + quantity
3. **Combined** - Best of both worlds
4. **XGBoost** - Gradient boosting
""")

                    with gr.Row():
                        ml_mineral = gr.Dropdown(
                            choices=self.minerals,
                            value='copper',
                            label="Select Mineral"
                        )

                    with gr.Row():
                        with gr.Column():
                            ml_flow = gr.Radio(
                                choices=['imports', 'exports'],
                                value='imports',
                                label="Flow Type"
                            )
                        with gr.Column():
                            ml_data = gr.Radio(
                                choices=['value', 'quantity'],
                                value='value',
                                label="Data Type"
                            )
                        with gr.Column():
                            ml_epochs = gr.Slider(
                                minimum=10,
                                maximum=200,
                                value=50,
                                step=10,
                                label="Epochs"
                            )

                    with gr.Row():
                        ml_train_btn = gr.Button("🔄 Start Training", variant="primary")

                    with gr.Row():
                        ml_output = gr.Textbox(
                            label="Training Progress & Results",
                            lines=20,
                            max_lines=50,
                            interactive=False
                        )

                    ml_train_btn.click(
                        fn=self.run_ml_training,
                        inputs=[ml_mineral, ml_flow, ml_data, ml_epochs],
                        outputs=[ml_output]
                    )

                # Tab 5: ML Forecasting
                with gr.Tab("🔮 ML Forecasting"):
                    gr.Markdown("""
### Generate Forecasts Using Trained ML Models

**Instructions:**
1. Train a model in "ML Training" tab
2. Select same mineral/flow/metric here
3. Choose approach and horizon
4. Click "Generate Forecast"
""")

                    with gr.Row():
                        fc_mineral = gr.Dropdown(
                            choices=self.minerals,
                            value='copper',
                            label="Select Mineral"
                        )

                    with gr.Row():
                        with gr.Column():
                            fc_flow = gr.Radio(
                                choices=['imports', 'exports'],
                                value='imports',
                                label="Flow Type"
                            )
                        with gr.Column():
                            fc_data = gr.Radio(
                                choices=['value', 'quantity'],
                                value='value',
                                label="Data Type"
                            )

                    with gr.Row():
                        with gr.Column():
                            fc_approach = gr.Dropdown(
                                choices=['hierarchical', 'multivariate', 'combined', 'xgboost'],
                                value='hierarchical',
                                label="Approach"
                            )
                        with gr.Column():
                            fc_months = gr.Slider(
                                minimum=1,
                                maximum=24,
                                value=6,
                                step=1,
                                label="Months"
                            )

                    with gr.Row():
                        fc_btn = gr.Button("🔮 Generate Forecast", variant="primary")

                    with gr.Row():
                        fc_plot = gr.Plot(label="Forecast Visualization")

                    with gr.Row():
                        fc_output = gr.Textbox(
                            label="Forecast Details",
                            lines=15,
                            max_lines=30,
                            interactive=False
                        )

                    fc_btn.click(
                        fn=self.run_ml_forecasting,
                        inputs=[fc_mineral, fc_flow, fc_data, fc_approach, fc_months],
                        outputs=[fc_plot, fc_output]
                    )

                # Tab 6: Legacy Forecasting
                with gr.Tab("🔮 Legacy Forecasting"):
                    gr.Markdown("### Generate Forecasts with Traditional Models (ARIMA, LSTM, Hybrid)")

                    with gr.Row():
                        with gr.Column():
                            legacy_mineral = gr.Dropdown(
                                choices=self.minerals,
                                value='copper',
                                label="Select Mineral"
                            )
                        with gr.Column():
                            legacy_testsize = gr.Slider(
                                minimum=0.01,
                                maximum=1.00,
                                value=0.20,
                                step=0.01,
                                label="Test Size"
                            )

                    with gr.Row():
                        with gr.Column():
                            legacy_flow = gr.Radio(
                                choices=['imports', 'exports'],
                                value='imports',
                                label="Flow Type"
                            )
                        with gr.Column():
                            legacy_data = gr.Radio(
                                choices=['value', 'quantity'],
                                value='value',
                                label="Data Type"
                            )

                    with gr.Row():
                        with gr.Column():
                            legacy_horizon = gr.Radio(
                                choices=['1-2 months', '6-12 months', '2-3 years'],
                                value='6-12 months',
                                label="Horizon"
                            )
                        with gr.Column():
                            legacy_model = gr.Radio(
                                choices=['ARIMA', 'LSTM', 'Hybrid', 'All'],
                                value='All',
                                label="Model"
                            )

                    with gr.Row():
                        legacy_btn = gr.Button("🚀 Run Forecast", variant="primary")

                    with gr.Row():
                        legacy_plot = gr.Plot(label="Forecast Chart")

                    with gr.Row():
                        legacy_metrics = gr.Markdown()

                    legacy_btn.click(
                        fn=self.run_forecasting,
                        inputs=[legacy_mineral, legacy_testsize, legacy_flow, legacy_data, legacy_horizon, legacy_model],
                        outputs=[legacy_plot, legacy_metrics]
                    )

                # Tab 7: Comparison
                with gr.Tab("📉 Comparison"):
                    gr.Markdown("### Compare Multiple Minerals")

                    with gr.Row():
                        cmp_minerals = gr.CheckboxGroup(
                            choices=self.minerals,
                            value=['copper', 'lithium'],
                            label="Select Minerals"
                        )

                    with gr.Row():
                        with gr.Column():
                            cmp_flow = gr.Radio(
                                choices=['imports', 'exports'],
                                value='imports',
                                label="Flow Type"
                            )
                        with gr.Column():
                            cmp_data = gr.Radio(
                                choices=['value', 'quantity'],
                                value='value',
                                label="Data Type"
                            )

                    with gr.Row():
                        cmp_btn = gr.Button("📊 Compare", variant="primary")

                    with gr.Row():
                        cmp_plot = gr.Plot(label="Comparison Chart")

                    with gr.Row():
                        cmp_info = gr.Markdown()

                    cmp_btn.click(
                        fn=self.create_comparison_chart,
                        inputs=[cmp_minerals, cmp_flow, cmp_data],
                        outputs=[cmp_plot, cmp_info]
                    )

                # Tab 8: About
                with gr.Tab("ℹ️ About"):
                    gr.Markdown("""
## About MineTo

Comprehensive critical minerals trade forecasting system for India.

### Features

- **Dataset Visualization** - Interactive exploration of 30 minerals
- **EXIM Analysis** - Trade patterns, dependency ratios, ANOVA
- **Trend Analysis** - Seasonal patterns, growth metrics
- **ML Training** - 4 approaches: Hierarchical, Multivariate, Combined, XGBoost
- **ML Forecasting** - Generate forecasts using trained models
- **Legacy Forecasting** - ARIMA, LSTM, Hybrid models
- **Comparison** - Multi-mineral side-by-side analysis

### ML Approaches

1. **Hierarchical Bottom-Up** - Separate LSTM per HS code
2. **Multivariate LSTM** - Uses value + quantity together
3. **Combined** - Per-HS-code with multivariate features
4. **XGBoost** - Gradient boosting alternative

### Data

Monthly trade data: January 2017 - October 2025 (30 minerals)

### Technical Stack

- Framework: Python, TensorFlow, Scikit-Learn, XGBoost
- Interface: Gradio
- Visualization: Plotly
- Data: Pandas, NumPy
""")

        return app


def main():
    """Launch the Gradio application."""
    app_instance = MineralTradeApp()
    app = app_instance.build_interface()

    app.launch(
        server_port=7860,
        share=False,
        show_error=True
    )


if __name__ == "__main__":
    main()
