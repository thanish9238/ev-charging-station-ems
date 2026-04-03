"""
Data Preprocessing Module for EV Charging Station Energy Management System

This module handles:
1. Loading and scaling PV generation data
2. Aggregating EV demand data to time intervals
3. Creating training sequences for LSTM models
4. Time alignment between datasets
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

from system_config import PV_CONFIG, EV_STATION_CONFIG, DATA_PATHS


def load_pv_data(filepath=None):
    """
    Load and preprocess PV generation data from Plant_1.
    Scales down from ~20MW plant to 200kW system.
    """
    if filepath is None:
        filepath = DATA_PATHS["pv_data"]
    
    print("Loading PV generation data...")
    df = pd.read_csv(filepath)
    
    # Parse datetime
    df['datetime'] = pd.to_datetime(df['DATE_TIME'], format='%d-%m-%Y %H:%M')
    
    # Aggregate all inverters to get total plant power per timestamp
    pv_agg = df.groupby('datetime').agg({
        'AC_POWER': 'sum',
        'DC_POWER': 'sum',
        'DAILY_YIELD': 'sum'
    }).reset_index()
    
    # Apply scaling factor (20MW -> 200kW)
    scale_factor = PV_CONFIG["data_scaling_factor"]
    pv_agg['pv_power_kw'] = pv_agg['AC_POWER'] * scale_factor
    pv_agg['pv_daily_yield_kwh'] = pv_agg['DAILY_YIELD'] * scale_factor
    
    # Extract time features
    pv_agg['hour'] = pv_agg['datetime'].dt.hour
    pv_agg['minute'] = pv_agg['datetime'].dt.minute
    pv_agg['day_of_week'] = pv_agg['datetime'].dt.dayofweek
    pv_agg['day_of_year'] = pv_agg['datetime'].dt.dayofyear
    pv_agg['month'] = pv_agg['datetime'].dt.month
    
    # Create hour_decimal for smoother time representation
    pv_agg['hour_decimal'] = pv_agg['hour'] + pv_agg['minute'] / 60
    
    print(f"  Loaded {len(pv_agg)} timestamps")
    print(f"  Date range: {pv_agg['datetime'].min()} to {pv_agg['datetime'].max()}")
    print(f"  Scaled PV power range: {pv_agg['pv_power_kw'].min():.2f} - {pv_agg['pv_power_kw'].max():.2f} kW")
    
    return pv_agg


def load_ev_data(filepath=None):
    """
    Load and preprocess EV charging demand data.
    Aggregates individual sessions to 15-minute intervals.
    """
    if filepath is None:
        filepath = DATA_PATHS["ev_data"]
    
    print("\nLoading EV charging data...")
    df = pd.read_csv(filepath)
    
    # Parse timestamps - use dayfirst=True for DD/MM/YYYY format
    # If that fails, try without dayfirst for MM/DD/YYYY format
    try:
        df['timestamp'] = pd.to_datetime(df['timestamp'], dayfirst=True)
        df['charging_start'] = pd.to_datetime(df['charging_start_time'], dayfirst=True)
        df['charging_end'] = pd.to_datetime(df['charging_end_time'], dayfirst=True)
    except:
        # Try with mixed format parsing
        df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed', dayfirst=True)
        df['charging_start'] = pd.to_datetime(df['charging_start_time'], format='mixed', dayfirst=True)
        df['charging_end'] = pd.to_datetime(df['charging_end_time'], format='mixed', dayfirst=True)
    
    print(f"  Loaded {len(df)} charging sessions")
    print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    return df


def aggregate_ev_demand(ev_df, interval_minutes=15):
    """
    Aggregate EV charging sessions to fixed time intervals.
    Creates demand profile showing power being drawn at each interval.
    """
    print(f"\nAggregating EV demand to {interval_minutes}-minute intervals...")
    
    # Get date range
    start_date = ev_df['charging_start'].min().floor('D')
    end_date = ev_df['charging_end'].max().ceil('D')
    
    # Create time index
    time_index = pd.date_range(start=start_date, end=end_date, freq=f'{interval_minutes}min')
    
    # Initialize demand array
    demand = np.zeros(len(time_index))
    
    # For each charging session, add power to relevant intervals
    for _, session in ev_df.iterrows():
        start = session['charging_start']
        end = session['charging_end']
        power = session['charging_power_kW']
        
        # Find intervals where this session is active
        mask = (time_index >= start) & (time_index < end)
        demand[mask] += power
    
    # Create DataFrame
    ev_demand = pd.DataFrame({
        'datetime': time_index,
        'ev_demand_kw': demand
    })
    
    # Apply EV scaling factor
    ev_scaling = EV_STATION_CONFIG.get("data_scaling_factor", 1.0)
    if ev_scaling != 1.0:
        ev_demand['ev_demand_kw'] = ev_demand['ev_demand_kw'] * ev_scaling
        print(f"  Applied EV scaling factor: {ev_scaling}")
    
    # Extract time features
    ev_demand['hour'] = ev_demand['datetime'].dt.hour
    ev_demand['minute'] = ev_demand['datetime'].dt.minute
    ev_demand['day_of_week'] = ev_demand['datetime'].dt.dayofweek
    ev_demand['day_of_year'] = ev_demand['datetime'].dt.dayofyear
    ev_demand['month'] = ev_demand['datetime'].dt.month
    ev_demand['hour_decimal'] = ev_demand['hour'] + ev_demand['minute'] / 60
    
    # Add time slot based on pricing
    def get_time_slot(hour):
        if 0 <= hour < 5:
            return 0  # Off-peak
        elif 7 <= hour < 9 or 16 <= hour < 21:
            return 2  # Peak
        else:
            return 1  # Medium
    
    ev_demand['time_slot'] = ev_demand['hour'].apply(get_time_slot)
    
    # Add is_weekend flag
    ev_demand['is_weekend'] = (ev_demand['day_of_week'] >= 5).astype(int)
    
    print(f"  Created {len(ev_demand)} intervals")
    print(f"  Demand range: {ev_demand['ev_demand_kw'].min():.2f} - {ev_demand['ev_demand_kw'].max():.2f} kW")
    print(f"  Mean demand: {ev_demand['ev_demand_kw'].mean():.2f} kW")
    
    return ev_demand


def create_sequences(data, feature_cols, target_col, seq_length=24):
    """
    Create sequences for LSTM training.
    
    Args:
        data: DataFrame with features and target
        feature_cols: List of feature column names
        target_col: Target column name
        seq_length: Number of past timesteps to use
    
    Returns:
        X: Input sequences (samples, seq_length, features)
        y: Target values (samples,)
    """
    X, y = [], []
    
    features = data[feature_cols].values
    target = data[target_col].values
    
    for i in range(seq_length, len(data)):
        X.append(features[i-seq_length:i])
        y.append(target[i])
    
    return np.array(X), np.array(y)


def prepare_pv_training_data(pv_df, seq_length=24, train_split=0.8):
    """
    Prepare PV data for LSTM training.
    """
    print("\nPreparing PV training data...")
    
    # Feature columns
    feature_cols = ['hour_decimal', 'day_of_week', 'month', 'pv_power_kw']
    target_col = 'pv_power_kw'
    
    # Scale features
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    # Fit scalers
    pv_df_scaled = pv_df.copy()
    pv_df_scaled[feature_cols] = scaler_X.fit_transform(pv_df[feature_cols])
    pv_df_scaled[[target_col]] = scaler_y.fit_transform(pv_df[[target_col]])
    
    # Create sequences
    X, y = create_sequences(pv_df_scaled, feature_cols, target_col, seq_length)
    
    # Train/test split
    split_idx = int(len(X) * train_split)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"  Sequence length: {seq_length}")
    print(f"  Features: {feature_cols}")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    
    return {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'scaler_X': scaler_X, 'scaler_y': scaler_y,
        'feature_cols': feature_cols
    }


def prepare_ev_training_data(ev_demand_df, seq_length=24, train_split=0.8):
    """
    Prepare EV demand data for LSTM training.
    """
    print("\nPreparing EV demand training data...")
    
    # Feature columns
    feature_cols = ['hour_decimal', 'day_of_week', 'is_weekend', 'time_slot', 'ev_demand_kw']
    target_col = 'ev_demand_kw'
    
    # Scale features
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    # Fit scalers
    ev_df_scaled = ev_demand_df.copy()
    ev_df_scaled[feature_cols] = scaler_X.fit_transform(ev_demand_df[feature_cols])
    ev_df_scaled[[target_col]] = scaler_y.fit_transform(ev_demand_df[[target_col]])
    
    # Create sequences
    X, y = create_sequences(ev_df_scaled, feature_cols, target_col, seq_length)
    
    # Train/test split
    split_idx = int(len(X) * train_split)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"  Sequence length: {seq_length}")
    print(f"  Features: {feature_cols}")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    
    return {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'scaler_X': scaler_X, 'scaler_y': scaler_y,
        'feature_cols': feature_cols
    }


if __name__ == "__main__":
    # Test preprocessing
    print("=" * 60)
    print("DATA PREPROCESSING TEST")
    print("=" * 60)
    
    # Load data
    pv_df = load_pv_data()
    ev_df = load_ev_data()
    
    # Aggregate EV demand
    ev_demand = aggregate_ev_demand(ev_df)
    
    # Prepare training data
    pv_data = prepare_pv_training_data(pv_df)
    ev_data = prepare_ev_training_data(ev_demand)
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
