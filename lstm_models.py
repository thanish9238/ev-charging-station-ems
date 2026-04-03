"""
LSTM Models for EV Charging Station Energy Management System

This module implements two LSTM models using PyTorch:
1. PV Generation Forecasting Model
2. EV Demand Forecasting Model

Based on IEEE paper methodology using deep learning for prediction
combined with Model Predictive Control (MPC).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import os
import warnings
import pickle
warnings.filterwarnings('ignore')

# PyTorch imports
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from system_config import DL_CONFIG, PV_CONFIG, EV_STATION_CONFIG
from data_preprocessing import (
    load_pv_data, load_ev_data, aggregate_ev_demand,
    prepare_pv_training_data, prepare_ev_training_data
)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Create models directory
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


class LSTMNetwork(nn.Module):
    """
    PyTorch LSTM network for time series forecasting.
    """
    
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.2, bidirectional=False):
        super(LSTMNetwork, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Fully connected layers
        fc_input_size = hidden_size * self.num_directions
        self.fc = nn.Sequential(
            nn.Linear(fc_input_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )
        
    def forward(self, x):
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Take the last time step output
        last_output = lstm_out[:, -1, :]
        
        # Pass through FC layers
        output = self.fc(last_output)
        
        return output


class PVGenerationLSTM:
    """
    LSTM model for PV generation forecasting using PyTorch.
    Predicts solar power output based on time features and historical data.
    """
    
    def __init__(self, seq_length=24, n_features=4):
        """
        Initialize PV LSTM model.
        
        Args:
            seq_length: Number of past timesteps (default 24 = 6 hours at 15-min intervals)
            n_features: Number of input features
        """
        self.seq_length = seq_length
        self.n_features = n_features
        self.model = None
        self.history = {'train_loss': [], 'val_loss': [], 'train_mae': [], 'val_mae': []}
        self.scaler_X = None
        self.scaler_y = None
        
        # Model hyperparameters from config
        self.config = DL_CONFIG["lstm_pv"]
        
    def build_model(self):
        """Build the LSTM architecture for PV forecasting."""
        model = LSTMNetwork(
            input_size=self.n_features,
            hidden_size=self.config["hidden_units"],
            num_layers=self.config["num_layers"],
            output_size=1,
            dropout=self.config["dropout"],
            bidirectional=False
        ).to(device)
        
        self.model = model
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print("\n[PV Generation LSTM Model Built]")
        print(f"   Input Features: {self.n_features}")
        print(f"   Sequence Length: {self.seq_length}")
        print(f"   Hidden Units: {self.config['hidden_units']}")
        print(f"   LSTM Layers: {self.config['num_layers']}")
        print(f"   Total Parameters: {total_params:,}")
        print(f"   Trainable Parameters: {trainable_params:,}")
        print(f"   Device: {device}")
        
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=None, batch_size=None):
        """
        Train the PV LSTM model.
        """
        if self.model is None:
            self.build_model()
        
        epochs = epochs or DL_CONFIG["training"]["epochs"]
        batch_size = batch_size or DL_CONFIG["training"]["batch_size"]
        learning_rate = DL_CONFIG["training"]["learning_rate"]
        
        # Convert to PyTorch tensors
        X_train_t = torch.FloatTensor(X_train).to(device)
        y_train_t = torch.FloatTensor(y_train).reshape(-1, 1).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        y_val_t = torch.FloatTensor(y_val).reshape(-1, 1).to(device)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        mae_criterion = nn.L1Loss()
        optimizer = Adam(self.model.parameters(), lr=learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        print(f"\n[Training PV LSTM Model]")
        print(f"   Epochs: {epochs}, Batch Size: {batch_size}")
        print(f"   Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 15
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_mae = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_mae += mae_criterion(outputs, batch_y).item()
            
            train_loss /= len(train_loader)
            train_mae /= len(train_loader)
            
            # Validation phase
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_t)
                val_loss = criterion(val_outputs, y_val_t).item()
                val_mae = mae_criterion(val_outputs, y_val_t).item()
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_mae'].append(train_mae)
            self.history['val_mae'].append(val_mae)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), os.path.join(MODELS_DIR, 'pv_lstm_best.pth'))
            else:
                patience_counter += 1
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"   Epoch {epoch+1}/{epochs} - Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, Val MAE: {val_mae:.4f}")
            
            if patience_counter >= patience:
                print(f"   Early stopping at epoch {epoch+1}")
                break
        
        # Load best model
        self.model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'pv_lstm_best.pth'), weights_only=True))
        
        return self.history
    
    def predict(self, X):
        """Make predictions using the trained model."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(device)
            predictions = self.model(X_t).cpu().numpy()
        return predictions
    
    def evaluate(self, X_test, y_test, scaler_y=None):
        """Evaluate model performance."""
        y_pred = self.predict(X_test)
        
        # Inverse transform if scaler provided
        if scaler_y is not None:
            y_test_actual = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
            y_pred_actual = scaler_y.inverse_transform(y_pred).flatten()
        else:
            y_test_actual = y_test
            y_pred_actual = y_pred.flatten()
        
        metrics = {
            'mse': mean_squared_error(y_test_actual, y_pred_actual),
            'rmse': np.sqrt(mean_squared_error(y_test_actual, y_pred_actual)),
            'mae': mean_absolute_error(y_test_actual, y_pred_actual),
            'r2': r2_score(y_test_actual, y_pred_actual)
        }
        
        print("\n[PV Model Evaluation Metrics]")
        print(f"   MSE:  {metrics['mse']:.4f}")
        print(f"   RMSE: {metrics['rmse']:.4f} kW")
        print(f"   MAE:  {metrics['mae']:.4f} kW")
        print(f"   R2:   {metrics['r2']:.4f}")
        
        return metrics, y_test_actual, y_pred_actual
    
    def save(self, filepath=None):
        """Save the model to disk."""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'pv_lstm_model.pth')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'seq_length': self.seq_length,
            'n_features': self.n_features
        }, filepath)
        print(f"[OK] PV model saved to {filepath}")
    
    def load(self, filepath=None):
        """Load a trained model from disk."""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'pv_lstm_model.pth')
        checkpoint = torch.load(filepath, weights_only=False)
        self.config = checkpoint['config']
        self.seq_length = checkpoint['seq_length']
        self.n_features = checkpoint['n_features']
        self.build_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[OK] PV model loaded from {filepath}")


class EVDemandLSTM:
    """
    LSTM model for EV charging demand forecasting using PyTorch.
    Predicts aggregate EV charging load based on time and historical patterns.
    """
    
    def __init__(self, seq_length=24, n_features=5):
        """
        Initialize EV Demand LSTM model.
        
        Args:
            seq_length: Number of past timesteps (default 24 = 6 hours at 15-min intervals)
            n_features: Number of input features
        """
        self.seq_length = seq_length
        self.n_features = n_features
        self.model = None
        self.history = {'train_loss': [], 'val_loss': [], 'train_mae': [], 'val_mae': []}
        self.scaler_X = None
        self.scaler_y = None
        
        # Model hyperparameters from config
        self.config = DL_CONFIG["lstm_demand"]
        
    def build_model(self):
        """Build the Bidirectional LSTM architecture for EV demand forecasting."""
        model = LSTMNetwork(
            input_size=self.n_features,
            hidden_size=self.config["hidden_units"],
            num_layers=self.config["num_layers"],
            output_size=1,
            dropout=self.config["dropout"],
            bidirectional=True  # Bidirectional for EV demand
        ).to(device)
        
        self.model = model
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print("\n[EV Demand LSTM Model Built]")
        print(f"   Input Features: {self.n_features}")
        print(f"   Sequence Length: {self.seq_length}")
        print(f"   Hidden Units: {self.config['hidden_units']}")
        print(f"   LSTM Layers: {self.config['num_layers']} (Bidirectional)")
        print(f"   Total Parameters: {total_params:,}")
        print(f"   Trainable Parameters: {trainable_params:,}")
        print(f"   Device: {device}")
        
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=None, batch_size=None):
        """Train the EV Demand LSTM model."""
        if self.model is None:
            self.build_model()
        
        epochs = epochs or DL_CONFIG["training"]["epochs"]
        batch_size = batch_size or DL_CONFIG["training"]["batch_size"]
        learning_rate = DL_CONFIG["training"]["learning_rate"]
        
        # Convert to PyTorch tensors
        X_train_t = torch.FloatTensor(X_train).to(device)
        y_train_t = torch.FloatTensor(y_train).reshape(-1, 1).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        y_val_t = torch.FloatTensor(y_val).reshape(-1, 1).to(device)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        mae_criterion = nn.L1Loss()
        optimizer = Adam(self.model.parameters(), lr=learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        print(f"\n[Training EV Demand LSTM Model]")
        print(f"   Epochs: {epochs}, Batch Size: {batch_size}")
        print(f"   Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 15
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_mae = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_mae += mae_criterion(outputs, batch_y).item()
            
            train_loss /= len(train_loader)
            train_mae /= len(train_loader)
            
            # Validation phase
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_t)
                val_loss = criterion(val_outputs, y_val_t).item()
                val_mae = mae_criterion(val_outputs, y_val_t).item()
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_mae'].append(train_mae)
            self.history['val_mae'].append(val_mae)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), os.path.join(MODELS_DIR, 'ev_lstm_best.pth'))
            else:
                patience_counter += 1
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"   Epoch {epoch+1}/{epochs} - Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, Val MAE: {val_mae:.4f}")
            
            if patience_counter >= patience:
                print(f"   Early stopping at epoch {epoch+1}")
                break
        
        # Load best model
        self.model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'ev_lstm_best.pth'), weights_only=True))
        
        return self.history
    
    def predict(self, X):
        """Make predictions using the trained model."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(device)
            predictions = self.model(X_t).cpu().numpy()
        return predictions
    
    def evaluate(self, X_test, y_test, scaler_y=None):
        """Evaluate model performance."""
        y_pred = self.predict(X_test)
        
        # Inverse transform if scaler provided
        if scaler_y is not None:
            y_test_actual = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
            y_pred_actual = scaler_y.inverse_transform(y_pred).flatten()
        else:
            y_test_actual = y_test
            y_pred_actual = y_pred.flatten()
        
        metrics = {
            'mse': mean_squared_error(y_test_actual, y_pred_actual),
            'rmse': np.sqrt(mean_squared_error(y_test_actual, y_pred_actual)),
            'mae': mean_absolute_error(y_test_actual, y_pred_actual),
            'r2': r2_score(y_test_actual, y_pred_actual)
        }
        
        print("\n[EV Demand Model Evaluation Metrics]")
        print(f"   MSE:  {metrics['mse']:.4f}")
        print(f"   RMSE: {metrics['rmse']:.4f} kW")
        print(f"   MAE:  {metrics['mae']:.4f} kW")
        print(f"   R2:   {metrics['r2']:.4f}")
        
        return metrics, y_test_actual, y_pred_actual
    
    def save(self, filepath=None):
        """Save the model to disk."""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'ev_lstm_model.pth')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'seq_length': self.seq_length,
            'n_features': self.n_features
        }, filepath)
        print(f"[OK] EV model saved to {filepath}")
    
    def load(self, filepath=None):
        """Load a trained model from disk."""
        if filepath is None:
            filepath = os.path.join(MODELS_DIR, 'ev_lstm_model.pth')
        checkpoint = torch.load(filepath, weights_only=False)
        self.config = checkpoint['config']
        self.seq_length = checkpoint['seq_length']
        self.n_features = checkpoint['n_features']
        self.build_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[OK] EV model loaded from {filepath}")


def plot_training_history(history, title, save_path=None):
    """Plot training and validation loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    axes[0].plot(epochs, history['train_loss'], label='Training Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_title(f'{title} - Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE plot
    axes[1].plot(epochs, history['train_mae'], label='Training MAE', linewidth=2)
    axes[1].plot(epochs, history['val_mae'], label='Validation MAE', linewidth=2)
    axes[1].set_title(f'{title} - MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Training plot saved to {save_path}")
    
    plt.show()


def plot_predictions(y_actual, y_pred, title, save_path=None, n_samples=500):
    """Plot actual vs predicted values."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # Limit samples for clarity
    n = min(n_samples, len(y_actual))
    
    # Time series comparison
    axes[0].plot(y_actual[:n], label='Actual', alpha=0.8, linewidth=1.5)
    axes[0].plot(y_pred[:n], label='Predicted', alpha=0.8, linewidth=1.5)
    axes[0].set_title(f'{title} - Time Series Comparison')
    axes[0].set_xlabel('Time Step (15-min intervals)')
    axes[0].set_ylabel('Power (kW)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Scatter plot
    axes[1].scatter(y_actual, y_pred, alpha=0.5, s=10)
    max_val = max(y_actual.max(), y_pred.max())
    axes[1].plot([0, max_val], [0, max_val], 'r--', label='Perfect Prediction', linewidth=2)
    axes[1].set_title(f'{title} - Actual vs Predicted')
    axes[1].set_xlabel('Actual Power (kW)')
    axes[1].set_ylabel('Predicted Power (kW)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Prediction plot saved to {save_path}")
    
    plt.show()


def train_pv_model(epochs=100, batch_size=32, seq_length=24):
    """
    Complete training pipeline for PV generation model.
    """
    print("=" * 70)
    print("PV GENERATION LSTM MODEL TRAINING")
    print("=" * 70)
    
    # Load and prepare data
    pv_df = load_pv_data()
    pv_data = prepare_pv_training_data(pv_df, seq_length=seq_length)
    
    # Initialize model
    n_features = pv_data['X_train'].shape[2]
    pv_model = PVGenerationLSTM(seq_length=seq_length, n_features=n_features)
    
    # Train
    history = pv_model.train(
        pv_data['X_train'], pv_data['y_train'],
        pv_data['X_test'], pv_data['y_test'],
        epochs=epochs,
        batch_size=batch_size
    )
    
    # Store scalers
    pv_model.scaler_X = pv_data['scaler_X']
    pv_model.scaler_y = pv_data['scaler_y']
    
    # Evaluate
    metrics, y_actual, y_pred = pv_model.evaluate(
        pv_data['X_test'], pv_data['y_test'], pv_data['scaler_y']
    )
    
    # Save model
    pv_model.save()
    
    # Save scalers
    with open(os.path.join(MODELS_DIR, 'pv_scalers.pkl'), 'wb') as f:
        pickle.dump({'scaler_X': pv_data['scaler_X'], 'scaler_y': pv_data['scaler_y']}, f)
    
    # Plot results
    plot_training_history(history, 'PV Generation Model', 
                         save_path=os.path.join(MODELS_DIR, 'pv_training_history.png'))
    plot_predictions(y_actual, y_pred, 'PV Generation Forecast',
                    save_path=os.path.join(MODELS_DIR, 'pv_predictions.png'))
    
    return pv_model, metrics


def train_ev_model(epochs=100, batch_size=32, seq_length=24):
    """
    Complete training pipeline for EV demand model.
    """
    print("=" * 70)
    print("EV DEMAND LSTM MODEL TRAINING")
    print("=" * 70)
    
    # Load and prepare data
    ev_df = load_ev_data()
    ev_demand = aggregate_ev_demand(ev_df)
    ev_data = prepare_ev_training_data(ev_demand, seq_length=seq_length)
    
    # Initialize model
    n_features = ev_data['X_train'].shape[2]
    ev_model = EVDemandLSTM(seq_length=seq_length, n_features=n_features)
    
    # Train
    history = ev_model.train(
        ev_data['X_train'], ev_data['y_train'],
        ev_data['X_test'], ev_data['y_test'],
        epochs=epochs,
        batch_size=batch_size
    )
    
    # Store scalers
    ev_model.scaler_X = ev_data['scaler_X']
    ev_model.scaler_y = ev_data['scaler_y']
    
    # Evaluate
    metrics, y_actual, y_pred = ev_model.evaluate(
        ev_data['X_test'], ev_data['y_test'], ev_data['scaler_y']
    )
    
    # Save model
    ev_model.save()
    
    # Save scalers
    with open(os.path.join(MODELS_DIR, 'ev_scalers.pkl'), 'wb') as f:
        pickle.dump({'scaler_X': ev_data['scaler_X'], 'scaler_y': ev_data['scaler_y']}, f)
    
    # Plot results
    plot_training_history(history, 'EV Demand Model',
                         save_path=os.path.join(MODELS_DIR, 'ev_training_history.png'))
    plot_predictions(y_actual, y_pred, 'EV Demand Forecast',
                    save_path=os.path.join(MODELS_DIR, 'ev_predictions.png'))
    
    return ev_model, metrics


def main():
    """Main function to train both LSTM models."""
    print("\n" + "=" * 70)
    print("EV CHARGING STATION - LSTM MODEL TRAINING")
    print("Deep Learning for PV Generation and EV Demand Forecasting")
    print("Using PyTorch")
    print("=" * 70)
    print(f"Device: {device}")
    
    # Training parameters
    EPOCHS = 100
    BATCH_SIZE = 32
    SEQ_LENGTH = 24  # 6 hours of history at 15-min intervals
    
    # Train PV model
    pv_model, pv_metrics = train_pv_model(
        epochs=EPOCHS, 
        batch_size=BATCH_SIZE, 
        seq_length=SEQ_LENGTH
    )
    
    print("\n" + "-" * 70 + "\n")
    
    # Train EV model
    ev_model, ev_metrics = train_ev_model(
        epochs=EPOCHS, 
        batch_size=BATCH_SIZE, 
        seq_length=SEQ_LENGTH
    )
    
    # Summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE - SUMMARY")
    print("=" * 70)
    
    print("\nPV Generation Model:")
    print(f"   RMSE: {pv_metrics['rmse']:.2f} kW")
    print(f"   MAE:  {pv_metrics['mae']:.2f} kW")
    print(f"   R2:   {pv_metrics['r2']:.4f}")
    
    print("\nEV Demand Model:")
    print(f"   RMSE: {ev_metrics['rmse']:.2f} kW")
    print(f"   MAE:  {ev_metrics['mae']:.2f} kW")
    print(f"   R2:   {ev_metrics['r2']:.4f}")
    
    print(f"\nModels saved to: {os.path.abspath(MODELS_DIR)}/")
    print("   - pv_lstm_model.pth")
    print("   - ev_lstm_model.pth")
    print("   - pv_scalers.pkl")
    print("   - ev_scalers.pkl")
    
    return pv_model, ev_model


if __name__ == "__main__":
    main()
