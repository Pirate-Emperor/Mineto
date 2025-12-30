"""
Author: Rahul Kumar Singh
Version: v1.0 – December 2025
License: MIT License

Copyright (c) 2025 Rahul Kumar Singh. All rights reserved.
Unauthorized commercial use is prohibited without prior permission.

Disclaimer:
This code is provided for academic and research purposes only.
It is not intended for use in production or real-world security systems.

Critical Minerals Trade Forecasting System
Phase III: ML Model Training

This module implements ARIMA, LSTM, and Hybrid ARIMA-LSTM forecasting models
for predicting import/export values and quantities of critical minerals.

Models:
- ARIMA: Captures linear temporal patterns
- LSTM: Captures non-linear temporal dependencies  
- Hybrid ARIMA-LSTM: Combines both approaches for improved accuracy

Evaluation Metrics: MAE, MAPE, RMSE, R^2
"""

import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib
import json
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


class TimeSeriesForecaster:
    """
    Comprehensive forecasting system for critical minerals trade data.
    Supports ARIMA, LSTM, and Hybrid models with multiple forecasting horizons.
    """

    def __init__(self, mineral_name, data_type, flow_type):
        """
        Initialize the forecaster.

        Parameters:
        -----------
        mineral_name : str
            Name of the mineral (e.g., 'copper', 'lithium')
        data_type : str
            'value' or 'quantity'
        flow_type : str
            'imports' or 'exports'
        """
        self.mineral_name = mineral_name
        self.data_type = data_type
        self.flow_type = flow_type
        self.data = None
        self.time_series = None
        self.train_data = None
        self.test_data = None
        self.scaler = MinMaxScaler()

        # Model storage
        self.arima_model = None
        self.lstm_model = None
        self.hybrid_model = None

        # Results storage
        self.results = {
            'arima': {},
            'lstm': {},
            'hybrid': {}
        }

    def load_data(self, file_path):
        """Load and preprocess the time series data."""
        print(f"Loading data from {file_path}...")
        self.data = pd.read_csv(file_path)

        # Create date column
        self.data['date'] = pd.to_datetime(
            self.data['year'].astype(str) + '-' + 
            self.data['month'].astype(str),
            format='%Y-%B'
        )

        # Sort by date
        self.data = self.data.sort_values('date').reset_index(drop=True)

        # Aggregate by date (sum across all HS codes)
        if self.data_type == 'value':
            col = 'value_current_month'
        else:
            col = 'quantity_current_month'

        # Clean the data - remove commas and convert to float
        self.data[col] = self.data[col].astype(str).str.replace(',', '').replace('-', '0')
        self.data[col] = pd.to_numeric(self.data[col], errors='coerce').fillna(0)

        # Aggregate by date
        self.time_series = self.data.groupby('date')[col].sum().reset_index()
        self.time_series.columns = ['date', 'value']
        self.time_series = self.time_series.set_index('date')

        print(f"Loaded {len(self.time_series)} time points")
        print(f"Date range: {self.time_series.index.min()} to {self.time_series.index.max()}")

        return self.time_series

    def prepare_train_test_split(self, test_size=0.2):
        """Split data into training and testing sets."""
        split_idx = int(len(self.time_series) * (1 - test_size))
        self.train_data = self.time_series.iloc[:split_idx]
        self.test_data = self.time_series.iloc[split_idx:]

        print(f"\nTrain size: {len(self.train_data)}")
        print(f"Test size: {len(self.test_data)}")

        return self.train_data, self.test_data

    def calculate_metrics(self, y_true, y_pred, model_name):
        """Calculate evaluation metrics."""
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))

        # MAPE calculation (avoid division by zero)
        mask = y_true != 0
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.sum() > 0 else np.inf

        # R^2 score
        r2 = r2_score(y_true, y_pred)

        metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'R2': r2
        }

        print(f"\n{model_name} Metrics:")
        print(f"  MAE:  {mae:,.2f}")
        print(f"  RMSE: {rmse:,.2f}")
        print(f"  MAPE: {mape:.2f}%")
        print(f"  R^2:   {r2:.4f}")

        return metrics

    def train_arima_model(self, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)):
        """
        Train ARIMA/SARIMA model.

        Parameters:
        -----------
        order : tuple
            (p, d, q) order for ARIMA
        seasonal_order : tuple
            (P, D, Q, s) seasonal order
        """
        print(f"\n{'='*60}")
        print("Training ARIMA Model")
        print(f"{'='*60}")

        try:
            # Fit SARIMA model
            self.arima_model = SARIMAX(
                self.train_data['value'],
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )

            self.arima_model = self.arima_model.fit(disp=False)

            # Make predictions on test set
            arima_pred = self.arima_model.forecast(steps=len(self.test_data))

            # Calculate metrics
            metrics = self.calculate_metrics(
                self.test_data['value'].values,
                arima_pred.values,
                'ARIMA'
            )

            self.results['arima']['metrics'] = metrics
            self.results['arima']['predictions'] = arima_pred

        except Exception as e:
            print(f"Error training ARIMA model: {str(e)}")
            # Fallback to simpler ARIMA
            try:
                print("Trying simpler ARIMA(1,1,1)...")
                self.arima_model = ARIMA(
                    self.train_data['value'],
                    order=(1, 1, 1)
                )
                self.arima_model = self.arima_model.fit()
                arima_pred = self.arima_model.forecast(steps=len(self.test_data))

                metrics = self.calculate_metrics(
                    self.test_data['value'].values,
                    arima_pred,
                    'ARIMA'
                )

                self.results['arima']['metrics'] = metrics
                self.results['arima']['predictions'] = arima_pred
            except Exception as e2:
                print(f"ARIMA training failed: {str(e2)}")
                self.results['arima']['metrics'] = None

    def create_lstm_sequences(self, data, lookback=12):
        """Create sequences for LSTM training."""
        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i-lookback:i])
            y.append(data[i])
        return np.array(X), np.array(y)

    def train_lstm_model(self, lookback=12, epochs=100, batch_size=16):
        """
        Train LSTM model.

        Parameters:
        -----------
        lookback : int
            Number of previous time steps to use for prediction
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size for training
        """
        print(f"\n{'='*60}")
        print("Training LSTM Model")
        print(f"{'='*60}")

        # Normalize data
        train_scaled = self.scaler.fit_transform(self.train_data[['value']])
        test_scaled = self.scaler.transform(self.test_data[['value']])

        # Create sequences
        X_train, y_train = self.create_lstm_sequences(train_scaled, lookback)

        # Reshape for LSTM [samples, time steps, features]
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

        # Build LSTM model
        self.lstm_model = Sequential([
            LSTM(128, activation='relu', return_sequences=True, input_shape=(lookback, 1)),
            Dropout(0.2),
            LSTM(64, activation='relu', return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1)
        ])

        self.lstm_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )

        # Callbacks
        early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, min_lr=0.00001)

        # Train
        history = self.lstm_model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
            callbacks=[early_stop, reduce_lr]
        )

        # Make predictions on test set
        lstm_predictions = []
        current_sequence = train_scaled[-lookback:].reshape(1, lookback, 1)

        for i in range(len(self.test_data)):
            pred = self.lstm_model.predict(current_sequence, verbose=0)
            lstm_predictions.append(pred[0, 0])
            # Update sequence
            pred_3d = pred.reshape(pred.shape[0], 1, pred.shape[1])
            current_sequence = np.append(current_sequence[:, 1:, :], pred_3d, axis=1)


        # Inverse transform predictions
        lstm_predictions = self.scaler.inverse_transform(
            np.array(lstm_predictions).reshape(-1, 1)
        ).flatten()

        # Calculate metrics
        metrics = self.calculate_metrics(
            self.test_data['value'].values,
            lstm_predictions,
            'LSTM'
        )

        self.results['lstm']['metrics'] = metrics
        self.results['lstm']['predictions'] = lstm_predictions
        self.results['lstm']['history'] = history.history

    def train_hybrid_model(self, lookback=12, epochs=100, batch_size=16):
        """
        Train Hybrid ARIMA-LSTM model.

        The hybrid approach:
        1. ARIMA captures linear trends
        2. LSTM models the residuals (non-linear patterns)
        3. Final prediction = ARIMA prediction + LSTM residual prediction
        """
        print(f"\n{'='*60}")
        print("Training Hybrid ARIMA-LSTM Model")
        print(f"{'='*60}")

        # Step 1: Get ARIMA predictions on training data
        if self.arima_model is None:
            print("Training ARIMA component first...")
            self.train_arima_model()

        # Get in-sample ARIMA predictions
        arima_train_pred = self.arima_model.fittedvalues

        # Calculate residuals
        residuals = self.train_data['value'].values - arima_train_pred.values
        residuals_df = pd.DataFrame({'value': residuals}, index=self.train_data.index)

        # Step 2: Train LSTM on residuals
        print("\nTraining LSTM on residuals...")

        # Normalize residuals
        residuals_scaled = self.scaler.fit_transform(residuals_df[['value']])

        # Create sequences
        X_train, y_train = self.create_lstm_sequences(residuals_scaled, lookback)
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

        # Build LSTM model for residuals
        lstm_residual_model = Sequential([
            LSTM(128, activation='relu', return_sequences=True, input_shape=(lookback, 1)),
            Dropout(0.2),
            LSTM(64, activation='relu', return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1)
        ])

        lstm_residual_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )

        # Train
        early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, min_lr=0.00001)

        lstm_residual_model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
            callbacks=[early_stop, reduce_lr]
        )

        # Step 3: Make hybrid predictions on test set
        # Get ARIMA predictions
        arima_test_pred = self.arima_model.forecast(steps=len(self.test_data))

        # Get LSTM residual predictions
        lstm_residual_predictions = []
        current_sequence = residuals_scaled[-lookback:].reshape(1, lookback, 1)

        for i in range(len(self.test_data)):
            pred = lstm_residual_model.predict(current_sequence, verbose=0)
            lstm_residual_predictions.append(pred[0, 0])
            pred_3d = pred.reshape(pred.shape[0], 1, pred.shape[1])
            current_sequence = np.append(current_sequence[:, 1:, :], pred_3d, axis=1)

        # Inverse transform residual predictions
        lstm_residual_predictions = self.scaler.inverse_transform(
            np.array(lstm_residual_predictions).reshape(-1, 1)
        ).flatten()

        # Combine ARIMA and LSTM predictions
        hybrid_predictions = arima_test_pred.values + lstm_residual_predictions

        # Calculate metrics
        metrics = self.calculate_metrics(
            self.test_data['value'].values,
            hybrid_predictions,
            'Hybrid ARIMA-LSTM'
        )

        self.results['hybrid']['metrics'] = metrics
        self.results['hybrid']['predictions'] = hybrid_predictions
        self.hybrid_model = lstm_residual_model

    def forecast_future(self, horizon_months):
        """
        Generate future forecasts for specified horizon.

        Parameters:
        -----------
        horizon_months : int
            Number of months to forecast into the future

        Returns:
        --------
        dict : Forecasts from each model
        """
        print(f"\n{'='*60}")
        print(f"Generating {horizon_months}-Month Forecast")
        print(f"{'='*60}")

        forecasts = {}

        # ARIMA forecast
        if self.arima_model is not None:
            arima_forecast = self.arima_model.forecast(steps=horizon_months)
            forecasts['arima'] = arima_forecast.values

        # LSTM forecast
        if self.lstm_model is not None:
            # Use all available data for forecasting
            all_data_scaled = self.scaler.transform(self.time_series[['value']])
            lookback = 12

            lstm_forecast = []
            current_sequence = all_data_scaled[-lookback:].reshape(1, lookback, 1)

            for i in range(horizon_months):
                pred = self.lstm_model.predict(current_sequence, verbose=0)
                lstm_forecast.append(pred[0, 0])
                pred_3d = pred.reshape(pred.shape[0], 1, pred.shape[1])
                current_sequence = np.append(current_sequence[:, 1:, :], pred_3d, axis=1)

            lstm_forecast = self.scaler.inverse_transform(
                np.array(lstm_forecast).reshape(-1, 1)
            ).flatten()
            forecasts['lstm'] = lstm_forecast

        # Hybrid forecast
        if self.arima_model is not None and self.hybrid_model is not None:
            # Get ARIMA forecast
            arima_forecast = self.arima_model.forecast(steps=horizon_months)

            # Get residual forecast from LSTM
            # Retrain residuals with all data
            arima_full_pred = self.arima_model.fittedvalues
            residuals = self.time_series['value'].values[:len(arima_full_pred)] - arima_full_pred.values
            residuals_scaled = self.scaler.transform(residuals.reshape(-1, 1))

            lookback = 12
            lstm_residual_forecast = []
            current_sequence = residuals_scaled[-lookback:].reshape(1, lookback, 1)

            for i in range(horizon_months):
                pred = self.hybrid_model.predict(current_sequence, verbose=0)
                lstm_residual_forecast.append(pred[0, 0])
                pred_3d = pred.reshape(pred.shape[0], 1, pred.shape[1])
                current_sequence = np.append(current_sequence[:, 1:, :], pred_3d, axis=1)

            lstm_residual_forecast = self.scaler.inverse_transform(
                np.array(lstm_residual_forecast).reshape(-1, 1)
            ).flatten()

            # Combine
            hybrid_forecast = arima_forecast.values + lstm_residual_forecast
            forecasts['hybrid'] = hybrid_forecast

        # Create dates for forecast
        last_date = self.time_series.index[-1]
        forecast_dates = pd.date_range(
            start=last_date + pd.DateOffset(months=1),
            periods=horizon_months,
            freq='MS'
        )

        forecast_df = pd.DataFrame(forecasts, index=forecast_dates)

        print("\nForecast Summary:")
        print(forecast_df.head(10))

        return forecast_df

    def save_models(self, output_dir='Phase_III_ML_Training/models'):
        """Save trained models to disk."""
        os.makedirs(output_dir, exist_ok=True)

        base_name = f"{self.flow_type}_{self.mineral_name}_{self.data_type}"

        # Save ARIMA model
        if self.arima_model is not None:
            joblib.dump(self.arima_model, f"{output_dir}/{base_name}_arima.pkl")

        # Save LSTM model
        if self.lstm_model is not None:
            self.lstm_model.save(f"{output_dir}/{base_name}_lstm.h5")

        # Save Hybrid LSTM component
        if self.hybrid_model is not None:
            self.hybrid_model.save(f"{output_dir}/{base_name}_hybrid_lstm.h5")

        # Save scaler
        joblib.dump(self.scaler, f"{output_dir}/{base_name}_scaler.pkl")

        # Save results
        results_to_save = {
            'arima': {k: v for k, v in self.results['arima'].items() if k != 'predictions'},
            'lstm': {k: v for k, v in self.results['lstm'].items() if k not in ['predictions', 'history']},
            'hybrid': {k: v for k, v in self.results['hybrid'].items() if k != 'predictions'}
        }

        with open(f"{output_dir}/{base_name}_results.json", 'w') as f:
            json.dump(results_to_save, f, indent=4, default=str)

        print(f"\nModels saved to {output_dir}/")

    def plot_results(self, save_dir='Phase_III_ML_Training/plots'):
        """Generate visualization plots."""
        os.makedirs(save_dir, exist_ok=True)

        # Plot 1: Actual vs Predicted (Test Set)
        plt.figure(figsize=(15, 6))
        plt.plot(self.test_data.index, self.test_data['value'], 
                 label='Actual', linewidth=2, marker='o')

        if 'predictions' in self.results['arima']:
            plt.plot(self.test_data.index, self.results['arima']['predictions'], 
                     label='ARIMA', linewidth=2, marker='s', alpha=0.7)

        if 'predictions' in self.results['lstm']:
            plt.plot(self.test_data.index, self.results['lstm']['predictions'], 
                     label='LSTM', linewidth=2, marker='^', alpha=0.7)

        if 'predictions' in self.results['hybrid']:
            plt.plot(self.test_data.index, self.results['hybrid']['predictions'], 
                     label='Hybrid', linewidth=2, marker='d', alpha=0.7)

        plt.title(f'{self.mineral_name.title()} {self.flow_type.title()} - Model Comparison (Test Set)', 
                  fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        base_name = f"{self.flow_type}_{self.mineral_name}_{self.data_type}"
        plt.savefig(f"{save_dir}/{base_name}_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

        # Plot 2: Metrics Comparison
        metrics_data = []
        for model_name in ['arima', 'lstm', 'hybrid']:
            if self.results[model_name].get('metrics'):
                metrics = self.results[model_name]['metrics']
                metrics_data.append({
                    'Model': model_name.upper(),
                    'MAE': metrics['MAE'],
                    'RMSE': metrics['RMSE'],
                    'MAPE': metrics['MAPE'],
                    'R2': metrics['R2']
                })

        if metrics_data:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            metrics_df = pd.DataFrame(metrics_data)

            # MAE
            axes[0, 0].bar(metrics_df['Model'], metrics_df['MAE'], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
            axes[0, 0].set_title('Mean Absolute Error (MAE)', fontweight='bold')
            axes[0, 0].set_ylabel('MAE')
            axes[0, 0].grid(axis='y', alpha=0.3)

            # RMSE
            axes[0, 1].bar(metrics_df['Model'], metrics_df['RMSE'], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
            axes[0, 1].set_title('Root Mean Squared Error (RMSE)', fontweight='bold')
            axes[0, 1].set_ylabel('RMSE')
            axes[0, 1].grid(axis='y', alpha=0.3)

            # MAPE
            axes[1, 0].bar(metrics_df['Model'], metrics_df['MAPE'], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
            axes[1, 0].set_title('Mean Absolute Percentage Error (MAPE)', fontweight='bold')
            axes[1, 0].set_ylabel('MAPE (%)')
            axes[1, 0].grid(axis='y', alpha=0.3)

            # R^2
            axes[1, 1].bar(metrics_df['Model'], metrics_df['R2'], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
            axes[1, 1].set_title('R^2 Score', fontweight='bold')
            axes[1, 1].set_ylabel('R^2')
            axes[1, 1].grid(axis='y', alpha=0.3)
            axes[1, 1].axhline(y=0, color='k', linestyle='--', linewidth=0.5)

            plt.suptitle(f'{self.mineral_name.title()} {self.flow_type.title()} - Metrics Comparison', 
                        fontsize=16, fontweight='bold', y=1.00)
            plt.tight_layout()
            plt.savefig(f"{save_dir}/{base_name}_metrics.png", dpi=300, bbox_inches='tight')
            plt.close()

        print(f"\nPlots saved to {save_dir}/")


def main():
    """Main execution function."""
    print(f"\n{'='*70}")
    print("CRITICAL MINERALS TRADE FORECASTING SYSTEM")
    print("Phase III: ML Model Training")
    print(f"{'='*70}\n")

    # Example: Train models for copper imports (value)
    # You can modify this to loop through all minerals

    mineral = 'copper'
    data_type = 'value'
    flow_type = 'imports'

    # File path
    file_path = f'Phase_I_Data_Extraction/{flow_type}/{data_type}/{flow_type}_{mineral}_{data_type}.csv'

    # Check if file exists (for demo, we use the uploaded files)
    if not os.path.exists(file_path):
        file_path = f'{flow_type}_{mineral}_{data_type}.csv'

    # Initialize forecaster
    forecaster = TimeSeriesForecaster(mineral, data_type, flow_type)

    # Load data
    forecaster.load_data(file_path)

    # Prepare train-test split
    traindf, testdf = forecaster.prepare_train_test_split(test_size=0.2)

    # Train models
    forecaster.train_arima_model()
    forecaster.train_lstm_model(lookback=12, epochs=50, batch_size=8)
    forecaster.train_hybrid_model(lookback=12, epochs=50, batch_size=8)

    # Generate forecasts for different horizons
    print("\n" + "="*70)
    print("MULTI-HORIZON FORECASTING")
    print("="*70)

    horizons = {
        'short_term': 2,      # 1-2 months
        'medium_term': 9,     # 6-12 months  
        'long_term': 30       # 2-3 years (24-36 months)
    }

    all_forecasts = {}
    for horizon_name, months in horizons.items():
        print(f"\n{horizon_name.upper().replace('_', ' ')} ({months} months):")
        forecast = forecaster.forecast_future(months)
        all_forecasts[horizon_name] = forecast

    # Save models and results
    forecaster.save_models()

    # Generate plots
    forecaster.plot_results()

    # Save forecasts to CSV
    output_dir = 'Phase_III_ML_Training/forecasts'
    os.makedirs(output_dir, exist_ok=True)

    for horizon_name, forecast_df in all_forecasts.items():
        forecast_df.to_csv(
            f"{output_dir}/{flow_type}_{mineral}_{data_type}_{horizon_name}_forecast.csv"
        )

    print(f"\n{'='*70}")
    print(f"{'='*70}")
    print(f"\nModels saved to: Phase_III_ML_Training/models/")
    print(f"Plots saved to: Phase_III_ML_Training/plots/")
    print(f"Forecasts saved to: Phase_III_ML_Training/forecasts/")

    # Print final metrics comparison
    print(f"\n{'='*70}")
    print("FINAL METRICS COMPARISON")
    print(f"{'='*70}")

    for model_name in ['arima', 'lstm', 'hybrid']:
        if forecaster.results[model_name].get('metrics'):
            print(f"\n{model_name.upper()}:")
            metrics = forecaster.results[model_name]['metrics']
            for metric, value in metrics.items():
                if metric == 'MAPE':
                    print(f"  {metric}: {value:.2f}%")
                elif metric == 'R2':
                    print(f"  {metric}: {value:.4f}")
                else:
                    print(f"  {metric}: {value:,.2f}")


if __name__ == "__main__":
    main()
