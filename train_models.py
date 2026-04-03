"""
Train LSTM Models for EV Charging Station

This script trains both PV generation and EV demand forecasting models.
Run with: python train_models.py
"""

import sys
import os
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lstm_models import train_pv_model, train_ev_model, device

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train LSTM models for EV charging station')
    parser.add_argument('--model', choices=['pv', 'ev', 'both'], default='both',
                        help='Which model to train (default: both)')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs (default: 50)')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size for training (default: 64)')
    parser.add_argument('--seq-length', type=int, default=24,
                        help='Sequence length for LSTM (default: 24)')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("EV CHARGING STATION - LSTM MODEL TRAINING")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Configuration:")
    print(f"  Model(s): {args.model}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Sequence Length: {args.seq_length}")
    print("=" * 70)
    
    pv_metrics = None
    ev_metrics = None
    
    if args.model in ['pv', 'both']:
        print("\n--- Training PV Generation Model ---")
        pv_model, pv_metrics = train_pv_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            seq_length=args.seq_length
        )
    
    if args.model in ['ev', 'both']:
        print("\n--- Training EV Demand Model ---")
        ev_model, ev_metrics = train_ev_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            seq_length=args.seq_length
        )
    
    # Print summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE - SUMMARY")
    print("=" * 70)
    
    if pv_metrics:
        print("\nPV Generation Model:")
        print(f"   RMSE: {pv_metrics['rmse']:.2f} kW")
        print(f"   MAE:  {pv_metrics['mae']:.2f} kW")
        print(f"   R2:   {pv_metrics['r2']:.4f}")
    
    if ev_metrics:
        print("\nEV Demand Model:")
        print(f"   RMSE: {ev_metrics['rmse']:.2f} kW")
        print(f"   MAE:  {ev_metrics['mae']:.2f} kW")
        print(f"   R2:   {ev_metrics['r2']:.4f}")
    
    print("\nModels saved to: models/")
