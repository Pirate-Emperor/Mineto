"""
Author: Rahul Kumar Singh
Version: v2.0 – December 2025
License: MIT License

Copyright (c) 2025 Rahul Kumar Singh. All rights reserved.
Unauthorized commercial use is prohibited without prior permission.

Disclaimer:
This code is provided for academic and research purposes only.
It is not intended for use in production or real-world security systems.
"""

import os
import sys
import time
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

class ProgressTracker:
    """Track progress with formatted console output"""
    
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.progress_log = []
        self.start_time = None
    
    def start_section(self, section_name):
        """Start a new section"""
        if self.start_time is None:
            self.start_time = time.time()
        
        msg = f"\n{'='*70}"
        msg += f"\n🚀 {section_name}"
        msg += f"\n{'='*70}"
        self.log(msg)
        return msg
    
    def log(self, message, level="INFO", icon="ℹ️"):
        """Log message with timestamp"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        if level == "SUCCESS":
            icon = "✅"
            prefix = f"[{timestamp}] {icon} SUCCESS"
        elif level == "ERROR":
            icon = "❌"
            prefix = f"[{timestamp}] {icon} ERROR"
        elif level == "WARNING":
            icon = "⚠️"
            prefix = f"[{timestamp}] {icon} WARNING"
        elif level == "LOADING":
            icon = "⏳"
            prefix = f"[{timestamp}] {icon} LOADING"
        elif level == "TRAINING":
            icon = "🔄"
            prefix = f"[{timestamp}] {icon} TRAINING"
        else:
            prefix = f"[{timestamp}] {icon} {level}"
        
        full_msg = f"{prefix}: {message}"
        self.progress_log.append(full_msg)
        
        if self.verbose:
            print(full_msg)
        
        return full_msg
    
    def log_metric(self, metric_name, value, unit=""):
        """Log a metric value"""
        if isinstance(value, (int, float)):
            formatted = f"{value:,.2f}"
        else:
            formatted = str(value)

        msg = f"  → {metric_name}: {formatted} {unit}"

        self.progress_log.append(msg)
        if self.verbose:
            print(msg)
        return msg
    
    def log_progress(self, current, total, label=""):
        """Log progress bar"""
        percent = (current / total) * 100
        filled = int(50 * current / total)
        bar = "█" * filled + "░" * (50 - filled)
        msg = f"  [{bar}] {percent:.1f}% ({current}/{total}) {label}"
        if self.verbose:
            print(f"\r{msg}", end="", flush=True)
        return msg
    
    def end_section(self, message=""):
        """End section with timing"""
        elapsed = time.time() - self.start_time if self.start_time else 0
        msg = f"✓ Completed in {elapsed:.2f}s"
        if message:
            msg += f" - {message}"
        self.log(msg, level="SUCCESS")
        return msg
    
    def get_log(self):
        """Get full log as string"""
        return "\n".join(self.progress_log)

class DataLoader:
    """Load and preprocess mineral trade data from CSV pairs (value + quantity)"""
    
    @staticmethod
    def load_data(value_file_path, quantity_file_path=None, progress=None):
        """
        Load CSV files (value required, quantity optional)
        
        Args:
            value_file_path: Path to value CSV
            quantity_file_path: Path to quantity CSV (optional)
            progress: ProgressTracker instance
        
        Returns:
            DataFrame with [date, hs_code, value, quantity] or [date, hs_code, value]
        """
        if progress is None:
            progress = ProgressTracker()
        
        # Load value data
        progress.log(f"Loading value data from: {value_file_path}", level="LOADING")
        value_data = pd.read_csv(value_file_path)
        progress.log_metric("Rows loaded", len(value_data))
        
        # Create date column
        progress.log("Creating date column from year/month", level="LOADING")
        value_data['date'] = pd.to_datetime(
            value_data['year'].astype(str) + '-' +
            value_data['month'].astype(str),
            format='%Y-%B'
        )
        
        # Clean value column
        progress.log("Cleaning value column (removing commas, handling dashes)", level="LOADING")
        value_col = 'value_current_month'
        value_data[value_col] = value_data[value_col].astype(str).str.replace(',', '').replace('-', '0')
        value_data[value_col] = pd.to_numeric(value_data[value_col], errors='coerce').fillna(0)
        
        # Keep necessary columns
        data = value_data[['date', 'hs_code', value_col]].copy()
        data.columns = ['date', 'hs_code', 'value']
        progress.log_metric("Unique HS codes", data['hs_code'].nunique())
        
        # Load quantity if provided
        if quantity_file_path:
            progress.log(f"Loading quantity data from: {quantity_file_path}", level="LOADING")
            qty_data = pd.read_csv(quantity_file_path)
            progress.log_metric("Quantity rows loaded", len(qty_data))
            
            # Create date column
            qty_data['date'] = pd.to_datetime(
                qty_data['year'].astype(str) + '-' +
                qty_data['month'].astype(str),
                format='%Y-%B'
            )
            
            # Clean quantity column
            progress.log("Cleaning quantity column", level="LOADING")
            qty_col = 'quantity_current_month'
            qty_data[qty_col] = qty_data[qty_col].astype(str).str.replace(',', '').replace('-', '0')
            qty_data[qty_col] = pd.to_numeric(qty_data[qty_col], errors='coerce').fillna(0)
            
            # Keep necessary columns
            qty_data = qty_data[['date', 'hs_code', qty_col]].copy()
            qty_data.columns = ['date', 'hs_code', 'quantity']
            
            # Merge value and quantity
            progress.log("Merging value and quantity data", level="LOADING")
            data = data.merge(qty_data, on=['date', 'hs_code'], how='inner')
        
        # Sort by date and hs_code
        data = data.sort_values(['date', 'hs_code']).reset_index(drop=True)
        
        progress.log(f"Total records after processing: {len(data)}", level="SUCCESS")
        progress.log_metric("Date range", f"{data['date'].min().strftime('%B %Y')} to {data['date'].max().strftime('%B %Y')}")
        
        return data


# APPROACH 1: HIERARCHICAL BOTTOM-UP FORECASTER

class HierarchicalBottomUpForecaster:
    """
    Approach 1: Train separate models for each HS code, aggregate predictions
    Better for sparse data: More training samples per HS code
    """
    
    def __init__(self, data, target_metric='value'):
        self.data = data
        self.target_metric = target_metric
        self.models = {}
        self.scalers = {}
        self.hs_codes = data['hs_code'].unique()
        self.aggregated_data = None
        self.progress = ProgressTracker()
    
    def prepare_aggregated_data(self):
        """Prepare aggregated time series (sum across all HS codes)"""
        self.aggregated_data = self.data.groupby('date')[self.target_metric].sum().reset_index()
        self.aggregated_data.columns = ['date', 'value']
        self.aggregated_data = self.aggregated_data.sort_values('date')
        return self.aggregated_data
    
    def prepare_sequences(self, values, seq_length=6):
        """Create sequences for LSTM"""
        if len(values) < seq_length + 1:
            return None, None, None
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled = scaler.fit_transform(values.reshape(-1, 1))
        
        X, y = [], []
        for i in range(len(scaled) - seq_length):
            X.append(scaled[i:i+seq_length])
            y.append(scaled[i+seq_length])
        
        return np.array(X), np.array(y), scaler
    
    def train_hierarchical(self, epochs=50, batch_size=2, seq_length=6):
        """Train separate models for each HS code"""
        self.progress.start_section("APPROACH 1: HIERARCHICAL BOTTOM-UP FORECASTER")
        
        self.progress.log(f"Preparing aggregated data", level="LOADING")
        self.prepare_aggregated_data()
        
        trained_count = 0
        skipped_count = 0
        total_hs = len(self.hs_codes)
        
        self.progress.log(f"Training {total_hs} HS code models with {epochs} epochs each", level="TRAINING")
        self.progress.log(f"Sequence length: {seq_length}, Batch size: {batch_size}", level="INFO")
        
        for idx, hs_code in enumerate(self.hs_codes):
            self.progress.log_progress(idx + 1, total_hs, f"HS Code: {hs_code}")
            
            hs_data = self.data[self.data['hs_code'] == hs_code].sort_values('date')
            values = hs_data[self.target_metric].values
            
            if len(values) < seq_length + 1:
                skipped_count += 1
                continue
            
            X, y, scaler = self.prepare_sequences(values, seq_length)
            
            if X is None or len(X) < 2:
                skipped_count += 1
                continue
            
            # Build lightweight LSTM
            model = Sequential([
                LSTM(8, activation='relu', input_shape=(X.shape[1], X.shape[2])),
                Dropout(0.2),
                Dense(1)
            ])
            
            model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
            model.fit(X, y, epochs=epochs, batch_size=min(batch_size, len(X)//2), verbose=0)
            
            self.models[hs_code] = model
            self.scalers[hs_code] = (scaler, values)
            trained_count += 1
        
        print()  # New line after progress bar
        self.progress.log(f"Successfully trained {trained_count} models ({skipped_count} skipped)", level="SUCCESS")
        self.progress.end_section(f"{trained_count} models trained")
        
        return trained_count > 0
    
    def predict_hierarchical(self, steps=6):
        """Predict for each HS code and aggregate"""
        predictions = {}
        
        for hs_code, model in self.models.items():
            scaler, original = self.scalers[hs_code]
            last_seq = original[-6:].reshape(-1, 1)
            last_seq_scaled = scaler.transform(last_seq)
            last_seq_scaled = last_seq_scaled.reshape(1, 6, 1)
            
            preds = []
            current = last_seq_scaled.copy()
            
            for _ in range(steps):
                next_pred = model.predict(current, verbose=0)
                preds.append(next_pred[0, 0])
                current = np.append(current[:, 1:, :], next_pred.reshape(1, 1, 1), axis=1)
            
            preds_scaled = np.array(preds).reshape(-1, 1)
            preds_original = scaler.inverse_transform(preds_scaled)
            predictions[hs_code] = preds_original.flatten()
        
        if not predictions:
            return None, None
        
        aggregate_pred = np.sum([p for p in predictions.values()], axis=0)
        return aggregate_pred, predictions
    
    def evaluate(self, test_data):
        """Evaluate hierarchical approach"""
        test_agg = test_data.groupby('date')[self.target_metric].sum().reset_index()
        test_values = test_agg.iloc[:, 1].values
        
        result = self.predict_hierarchical(steps=len(test_values))
        
        if result is None or result[0] is None:
            return {'MAE': 0, 'RMSE': 0, 'MAPE': 0, 'R2': -1}
        
        agg_pred, _ = result
        
        mae = mean_absolute_error(test_values, agg_pred)
        rmse = np.sqrt(mean_squared_error(test_values, agg_pred))
        mape = mean_absolute_percentage_error(test_values, agg_pred) * 100
        r2 = r2_score(test_values, agg_pred)
        
        return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}


# APPROACH 2: MULTIVARIATE FORECASTER
class MultivariateForecaster:
    """
    Approach 2: Train single LSTM on aggregated value + quantity features
    Uses both metrics together for better predictions
    """
    
    def __init__(self, data):
        self.data = data
        self.model = None
        self.scalers = {}
        self.agg_data = None
        self.progress = ProgressTracker()
    
    def prepare_multivariate_data(self, seq_length=6):
        """Create aggregated time series with both value and quantity"""
        agg_data = self.data.groupby('date')[['value', 'quantity']].sum().reset_index()
        agg_data = agg_data.sort_values('date')
        
        values = agg_data[['value', 'quantity']].values
        
        scalers = {}
        scaled_features = []
        
        for i, col in enumerate(['value', 'quantity']):
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled = scaler.fit_transform(values[:, i].reshape(-1, 1))
            scalers[col] = scaler
            scaled_features.append(scaled)
        
        self.scalers = scalers
        scaled_data = np.hstack(scaled_features)
        
        X, y = [], []
        for i in range(len(scaled_data) - seq_length):
            X.append(scaled_data[i:i+seq_length])
            y.append(scaled_data[i+seq_length, 0])
        
        return np.array(X), np.array(y), agg_data
    
    def train(self, epochs=50, batch_size=4, seq_length=6):
        """Train multivariate LSTM"""
        self.progress.start_section("APPROACH 2: MULTIVARIATE LSTM")
        
        self.progress.log("Preparing multivariate data (value + quantity)", level="LOADING")
        X, y, agg_data = self.prepare_multivariate_data(seq_length)
        
        self.progress.log_metric("Time points", len(agg_data))
        self.progress.log_metric("Training samples", len(X))
        
        if len(X) < 2:
            self.progress.log("Not enough data for multivariate model", level="WARNING")
            return False
        
        self.progress.log(f"Building LSTM model with {epochs} epochs", level="TRAINING")
        
        model = Sequential([
            LSTM(16, activation='relu', input_shape=(X.shape[1], X.shape[2])),
            Dropout(0.2),
            Dense(8, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        
        self.progress.log("Training model...", level="TRAINING")
        model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=0)
        
        self.model = model
        self.agg_data = agg_data
        
        self.progress.log(f"Model trained successfully", level="SUCCESS")
        self.progress.end_section("Model training complete")
        
        return True
    
    def predict(self, steps=6):
        """Predict using multivariate LSTM"""
        if self.model is None:
            return None
        
        agg_data = self.agg_data
        values = agg_data[['value', 'quantity']].values
        
        scaled_features = []
        for i, col in enumerate(['value', 'quantity']):
            scaler = self.scalers[col]
            scaled = scaler.transform(values[:, i].reshape(-1, 1))
            scaled_features.append(scaled)
        
        scaled_data = np.hstack(scaled_features)
        current = scaled_data[-6:].reshape(1, 6, 2)
        
        preds = []
        for _ in range(steps):
            next_pred = self.model.predict(current, verbose=0)[0, 0]
            preds.append(next_pred)
            current = np.append(current[:, 1:, :],
                              np.array([[[next_pred, current[0, -1, 1]]]]), axis=1)
        
        preds_scaled = np.array(preds).reshape(-1, 1)
        preds_original = self.scalers['value'].inverse_transform(preds_scaled)
        
        return preds_original.flatten()
    
    def evaluate(self, test_data):
        """Evaluate multivariate approach"""
        if self.model is None:
            return {'MAE': 0, 'RMSE': 0, 'MAPE': 0, 'R2': -1}
        
        test_agg = test_data.groupby('date')[['value', 'quantity']].sum().reset_index()
        test_values = test_agg['value'].values
        
        pred = self.predict(steps=len(test_values))
        
        if pred is None:
            return {'MAE': 0, 'RMSE': 0, 'MAPE': 0, 'R2': -1}
        
        mae = mean_absolute_error(test_values, pred)
        rmse = np.sqrt(mean_squared_error(test_values, pred))
        mape = mean_absolute_percentage_error(test_values, pred) * 100
        r2 = r2_score(test_values, pred)
        
        return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}


# APPROACH 3: COMBINED HIERARCHICAL-MULTIVARIATE FORECASTER
class CombinedHierarchicalMultivariateForecaster:
    """
    Approach 3: Hierarchical (per HS code) + Multivariate (value + quantity)
    Best of both worlds: per-HS-code training with multivariate features
    """
    
    def __init__(self, data):
        self.data = data
        self.models = {}
        self.scalers = {}
        self.hs_codes = data['hs_code'].unique()
        self.progress = ProgressTracker()
    
    def prepare_enhanced_sequences(self, hs_code_data, seq_length=6):
        """Prepare multivariate sequences for each HS code"""
        if len(hs_code_data) < seq_length + 1:
            return None, None, None, None
        
        values = hs_code_data[['value', 'quantity']].values
        
        scalers = {}
        scaled_features = []
        
        for i, col in enumerate(['value', 'quantity']):
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled = scaler.fit_transform(values[:, i].reshape(-1, 1))
            scalers[col] = scaler
            scaled_features.append(scaled)
        
        scaled_data = np.hstack(scaled_features)
        
        X, y = [], []
        for i in range(len(scaled_data) - seq_length):
            X.append(scaled_data[i:i+seq_length])
            y.append(scaled_data[i+seq_length, 0])
        
        return np.array(X), np.array(y), scalers, values
    
    def train_all(self, epochs=50, batch_size=2):
        """Train enhanced models for all HS codes"""
        self.progress.start_section("APPROACH 3: COMBINED HIERARCHICAL-MULTIVARIATE")
        
        trained_count = 0
        skipped_count = 0
        total_hs = len(self.hs_codes)
        
        self.progress.log(f"Training {total_hs} combined models with {epochs} epochs each", level="TRAINING")
        
        for idx, hs_code in enumerate(self.hs_codes):
            self.progress.log_progress(idx + 1, total_hs, f"HS Code: {hs_code}")
            
            hs_data = self.data[self.data['hs_code'] == hs_code].sort_values('date')
            X, y, scalers, original = self.prepare_enhanced_sequences(hs_data)
            
            if X is None or len(X) < 2:
                skipped_count += 1
                continue
            
            model = Sequential([
                LSTM(8, activation='relu', input_shape=(X.shape[1], X.shape[2])),
                Dropout(0.2),
                Dense(4, activation='relu'),
                Dense(1)
            ])
            
            model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
            model.fit(X, y, epochs=epochs, batch_size=min(batch_size, len(X)//2), verbose=0)
            
            self.models[hs_code] = model
            self.scalers[hs_code] = (scalers, original)
            trained_count += 1
        
        print()  # New line after progress bar
        self.progress.log(f"Successfully trained {trained_count} models ({skipped_count} skipped)", level="SUCCESS")
        self.progress.end_section(f"{trained_count} combined models trained")
        
        return trained_count > 0
    
    def predict_aggregate(self, steps=6):
        """Predict per HS code and aggregate"""
        predictions = {}
        
        for hs_code, model in self.models.items():
            hs_data = self.data[self.data['hs_code'] == hs_code].sort_values('date')
            scalers, original = self.scalers[hs_code]
            
            scaled_features = []
            for i, col in enumerate(['value', 'quantity']):
                scaler = scalers[col]
                scaled = scaler.transform(original[:, i].reshape(-1, 1))
                scaled_features.append(scaled)
            
            scaled_data = np.hstack(scaled_features)
            current = scaled_data[-6:].reshape(1, 6, 2)
            
            preds = []
            for _ in range(steps):
                next_pred = model.predict(current, verbose=0)[0, 0]
                preds.append(next_pred)
                current = np.append(current[:, 1:, :],
                                  np.array([[[next_pred, current[0, -1, 1]]]]), axis=1)
            
            preds_scaled = np.array(preds).reshape(-1, 1)
            preds_original = scalers['value'].inverse_transform(preds_scaled)
            predictions[hs_code] = preds_original.flatten()
        
        aggregate_pred = np.sum([p for p in predictions.values()], axis=0)
        return aggregate_pred, predictions
    
    def evaluate(self, test_data):
        """Evaluate combined approach"""
        if not self.models:
            return {'MAE': 0, 'RMSE': 0, 'MAPE': 0, 'R2': -1}
        
        test_agg = test_data.groupby('date')['value'].sum().reset_index()
        test_values = test_agg['value'].values
        
        agg_pred, _ = self.predict_aggregate(steps=len(test_values))
        
        mae = mean_absolute_error(test_values, agg_pred)
        rmse = np.sqrt(mean_squared_error(test_values, agg_pred))
        mape = mean_absolute_percentage_error(test_values, agg_pred) * 100
        r2 = r2_score(test_values, agg_pred)
        
        return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}

# APPROACH 4: XGBOOST ALTERNATIVE FORECASTER

class AlternativeMLForecaster:
    """Approach 4: XGBoost alternative"""
    
    def __init__(self, data, target_metric='value'):
        self.data = data
        self.target_metric = target_metric
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.progress = ProgressTracker()
    
    def train(self):
        """Train XGBoost model if available"""
        self.progress.start_section("APPROACH 4: XGBOOST")
        
        try:
            from xgboost import XGBRegressor
        except ImportError:
            self.progress.log("XGBoost not installed. Skipping Approach 4.", level="WARNING")
            return False
        
        self.progress.log("Preparing aggregated data", level="LOADING")
        agg_data = self.data.groupby('date')[self.target_metric].sum().reset_index()
        values = agg_data.iloc[:, 1].values.reshape(-1, 1)
        
        self.progress.log("Scaling data", level="LOADING")
        scaled = self.scaler.fit_transform(values)
        
        self.progress.log("Creating lag features", level="LOADING")
        X, y = [], []
        seq_length = 6
        
        for i in range(seq_length, len(scaled)):
            X.append(scaled[i-seq_length:i].flatten())
            y.append(scaled[i, 0])
        
        X, y = np.array(X), np.array(y)
        
        if len(X) < 2:
            self.progress.log("Not enough data for XGBoost model", level="WARNING")
            return False
        
        self.progress.log(f"Training XGBoost with {len(X)} samples", level="TRAINING")
        
        self.model = XGBRegressor(n_estimators=50, max_depth=4,
                                  learning_rate=0.1, random_state=42)
        self.model.fit(X, y, verbose=False)
        
        self.progress.log("XGBoost model trained successfully", level="SUCCESS")
        self.progress.end_section("XGBoost training complete")
        
        return True
    
    def predict(self, steps=6):
        """Predict using XGBoost"""
        if self.model is None:
            return None
        
        agg_data = self.data.groupby('date')[self.target_metric].sum().reset_index()
        values = agg_data.iloc[:, 1].values.reshape(-1, 1)
        scaled = self.scaler.transform(values)
        
        preds = []
        current = scaled[-6:].flatten()
        
        for _ in range(steps):
            next_pred = self.model.predict([current])[0]
            preds.append(next_pred)
            current = np.append(current[1:], next_pred)
        
        preds_scaled = np.array(preds).reshape(-1, 1)
        preds_original = self.scaler.inverse_transform(preds_scaled)
        
        return preds_original.flatten()
    
    def evaluate(self, test_data):
        """Evaluate XGBoost"""
        if self.model is None:
            return {'MAE': 0, 'RMSE': 0, 'MAPE': 0, 'R2': -1}
        
        test_agg = test_data.groupby('date')[self.target_metric].sum().reset_index()
        test_values = test_agg.iloc[:, 1].values
        
        pred = self.predict(steps=len(test_values))
        
        if pred is None:
            return {'MAE': 0, 'RMSE': 0, 'MAPE': 0, 'R2': -1}
        
        mae = mean_absolute_error(test_values, pred)
        rmse = np.sqrt(mean_squared_error(test_values, pred))
        mape = mean_absolute_percentage_error(test_values, pred) * 100
        r2 = r2_score(test_values, pred)
        
        return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}

def compare_all_approaches(value_file, quantity_file=None, target_metric='value', epochs=50, progress=None):
    """
    Train and compare all 4 approaches
    
    Args:
        value_file: Path to value CSV
        quantity_file: Path to quantity CSV (optional, required for Approaches 2 & 3)
        target_metric: 'value' or 'quantity'
        epochs: Training epochs
        progress: ProgressTracker instance (optional)
    
    Returns:
        results dict and forecasters dict
    """
    if progress is None:
        progress = ProgressTracker()
    
    # Load data
    progress.start_section("DATA LOADING")
    data = DataLoader.load_data(value_file, quantity_file, progress)
    progress.end_section()
    
    # Train/test split
    progress.log("\nPreparing train/test split (80/20)", level="INFO")
    all_dates = sorted(data['date'].unique())
    split_idx = int(len(all_dates) * 0.8)
    train_dates = all_dates[:split_idx]
    test_dates = all_dates[split_idx:]
    
    train_data = data[data['date'].isin(train_dates)]
    test_data = data[data['date'].isin(test_dates)]
    
    progress.log_metric("Training months", len(train_dates))
    progress.log_metric("Testing months", len(test_dates))
    
    results = {}
    forecasters = {}
    
    # Approach 1: Hierarchical
    h_forecaster = HierarchicalBottomUpForecaster(train_data, target_metric=target_metric)
    if h_forecaster.train_hierarchical(epochs=epochs):
        eval_result = h_forecaster.evaluate(test_data)
        results['Hierarchical Bottom-Up'] = eval_result
        forecasters['hierarchical'] = h_forecaster
        
        progress.log("\nEVALUATION RESULTS: Hierarchical", level="INFO")
        for metric, value in eval_result.items():
            progress.log_metric(metric, value)
    
    # Approach 2: Multivariate
    progress.log("\n")
    if quantity_file and 'quantity' in train_data.columns:
        m_forecaster = MultivariateForecaster(train_data)
        if m_forecaster.train(epochs=epochs):
            eval_result = m_forecaster.evaluate(test_data)
            results['Multivariate LSTM'] = eval_result
            forecasters['multivariate'] = m_forecaster
            
            progress.log("\nEVALUATION RESULTS: Multivariate", level="INFO")
            for metric, value in eval_result.items():
                progress.log_metric(metric, value)
    else:
        progress.log("Skipping Approach 2 (Multivariate): Quantity data not available", level="WARNING")
        results['Multivariate LSTM'] = {'MAE': 0, 'RMSE': 0, 'MAPE': 0, 'R2': -1}
    
    # Approach 3: Combined
    progress.log("\n")
    if quantity_file and 'quantity' in train_data.columns:
        c_forecaster = CombinedHierarchicalMultivariateForecaster(train_data)
        if c_forecaster.train_all(epochs=epochs):
            eval_result = c_forecaster.evaluate(test_data)
            results['Combined Enhanced'] = eval_result
            forecasters['combined'] = c_forecaster
            
            progress.log("\nEVALUATION RESULTS: Combined", level="INFO")
            for metric, value in eval_result.items():
                progress.log_metric(metric, value)
    else:
        progress.log("Skipping Approach 3 (Combined): Quantity data not available", level="WARNING")
        results['Combined Enhanced'] = {'MAE': 0, 'RMSE': 0, 'MAPE': 0, 'R2': -1}
    
    # Approach 4: XGBoost
    progress.log("\n")
    a_forecaster = AlternativeMLForecaster(train_data, target_metric=target_metric)
    if a_forecaster.train():
        eval_result = a_forecaster.evaluate(test_data)
        results['XGBoost'] = eval_result
        forecasters['xgboost'] = a_forecaster
        
        progress.log("\nEVALUATION RESULTS: XGBoost", level="INFO")
        for metric, value in eval_result.items():
            progress.log_metric(metric, value)
    
    return results, forecasters

if __name__ == "__main__":
    progress = ProgressTracker(verbose=True)
    mineral = 'copper'
    data_type = 'value'
    flow_type = 'imports'
    value_file_path = f'Phase_I_Data_Extraction/{flow_type}/{data_type}/{flow_type}_{mineral}_{data_type}.csv'
    data_type = 'quantity'
    quantity_file_path = f'Phase_I_Data_Extraction/{flow_type}/{data_type}/{flow_type}_{mineral}_{data_type}.csv'
    
    results, forecasters = compare_all_approaches(
        value_file=value_file_path,
        quantity_file=quantity_file_path,
        target_metric='value',
        epochs=50,
        progress=progress
    )
    
    # Print summary
    progress.log("\n", level="INFO")
    progress.start_section("FINAL RESULTS SUMMARY")
    
    for approach, metrics in results.items():
        progress.log(f"\n{approach}:", level="INFO")
        for metric, value in metrics.items():
            progress.log_metric(metric, value)
    
    progress.end_section("All training complete!")
