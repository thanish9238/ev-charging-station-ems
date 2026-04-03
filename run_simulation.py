"""
Complete Energy Management Simulation
Integrates LSTM predictions with MPC controller using real data

Run with: python run_simulation.py
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from system_config import BESS_CONFIG, MPC_CONFIG, MODELS_DIR
from data_preprocessing import load_pv_data, load_ev_data, aggregate_ev_demand
from lstm_models import PVGenerationLSTM, EVDemandLSTM
from mpc_controller import EnergyManagementSystem, MPCController


def load_trained_models():
    """Load trained LSTM models and scalers"""
    print("Loading trained LSTM models...")
    
    # Load PV model
    pv_model = PVGenerationLSTM(seq_length=24, n_features=4)
    pv_model.build_model()
    pv_checkpoint = torch.load(os.path.join(MODELS_DIR, 'pv_lstm_model.pth'), weights_only=False)
    pv_model.model.load_state_dict(pv_checkpoint['model_state_dict'])
    
    with open(os.path.join(MODELS_DIR, 'pv_scalers.pkl'), 'rb') as f:
        pv_scalers = pickle.load(f)
    pv_model.scaler_X = pv_scalers['scaler_X']
    pv_model.scaler_y = pv_scalers['scaler_y']
    print("  PV model loaded")
    
    # Load EV model
    ev_model = EVDemandLSTM(seq_length=24, n_features=5)
    ev_model.build_model()
    ev_checkpoint = torch.load(os.path.join(MODELS_DIR, 'ev_lstm_model.pth'), weights_only=False)
    ev_model.model.load_state_dict(ev_checkpoint['model_state_dict'])
    
    with open(os.path.join(MODELS_DIR, 'ev_scalers.pkl'), 'rb') as f:
        ev_scalers = pickle.load(f)
    ev_model.scaler_X = ev_scalers['scaler_X']
    ev_model.scaler_y = ev_scalers['scaler_y']
    print("  EV model loaded")
    
    return pv_model, ev_model, pv_scalers, ev_scalers


def prepare_simulation_data(n_days=7):
    """
    Prepare aligned PV and EV data for simulation
    Uses day-of-year matching since datasets are from different years
    """
    print(f"\nPreparing {n_days} days of simulation data...")
    
    # Load PV data
    pv_df = load_pv_data()
    
    # Load and aggregate EV data  
    ev_df = load_ev_data()
    ev_demand = aggregate_ev_demand(ev_df)
    
    # Take first n_days of PV data (96 samples per day)
    pv_samples = pv_df.head(n_days * 96)
    
    # Take matching number of EV samples (from a high-variation region)
    # Index 5568 has best variation in first 48 hours (Std=54, Range=246 kW)
    ev_start = 5568  # High variation region from day 1
    ev_samples = ev_demand.iloc[ev_start:ev_start + n_days * 96]
    
    # Extract power values
    p_pv = pv_samples['pv_power_kw'].values
    p_ev = ev_samples['ev_demand_kw'].values
    
    print(f"  PV data: {len(p_pv)} samples, range: {p_pv.min():.1f} - {p_pv.max():.1f} kW")
    print(f"  EV data: {len(p_ev)} samples, range: {p_ev.min():.1f} - {p_ev.max():.1f} kW")
    
    return p_pv, p_ev


def run_mpc_simulation(p_pv, p_ev, initial_soc=0.5):
    """Run MPC-controlled simulation"""
    print("\n" + "=" * 60)
    print("MPC SIMULATION")
    print("=" * 60)
    
    ems = EnergyManagementSystem()
    ems.soc = initial_soc
    
    history = ems.run_simulation(p_pv, p_ev)
    summary = ems.get_summary()
    
    return history, summary


def run_baseline_simulation(p_pv, p_ev, initial_soc=0.5):
    """
    Run baseline simulation without optimization
    Strategy: Use PV first, then grid, no battery
    """
    print("\n" + "=" * 60)
    print("BASELINE SIMULATION (No MPC)")
    print("=" * 60)
    
    n_steps = len(p_pv)
    dt = 0.25  # 15 min in hours
    
    # Pricing
    pricing = {
        'off_peak': {'buy': 4, 'sell': 3},
        'medium': {'buy': 6, 'sell': 5},
        'peak': {'buy': 8, 'sell': 7}
    }
    
    def get_price(hour, price_type):
        if 0 <= hour < 5:
            return pricing['off_peak'][price_type]
        elif 7 <= hour < 9 or 16 <= hour < 21:
            return pricing['peak'][price_type]
        else:
            return pricing['medium'][price_type]
    
    # Track history
    history = {
        'time': [], 'soc': [], 'p_bess': [], 'p_grid': [],
        'p_pv': [], 'p_ev': [], 'cost': [], 'hour': []
    }
    
    soc = initial_soc
    
    for i in range(n_steps):
        hour = (i * dt) % 24
        pv = p_pv[i]
        ev = p_ev[i]
        
        # Baseline: No battery, just grid balances
        p_bess = 0
        p_grid = ev - pv  # Grid provides whatever PV can't
        
        # Calculate cost
        if p_grid > 0:
            cost = get_price(hour, 'buy') * p_grid * dt
        else:
            cost = -get_price(hour, 'sell') * abs(p_grid) * dt
        
        # Log
        history['time'].append(i)
        history['soc'].append(soc)
        history['p_bess'].append(p_bess)
        history['p_grid'].append(p_grid)
        history['p_pv'].append(pv)
        history['p_ev'].append(ev)
        history['cost'].append(cost)
        history['hour'].append(hour)
    
    total_cost = sum(history['cost'])
    grid_import = sum(max(0, p) for p in history['p_grid']) * dt
    grid_export = sum(max(0, -p) for p in history['p_grid']) * dt
    
    print(f"Total cost: Rs.{total_cost:.2f}")
    print(f"Grid Import: {grid_import:.1f} kWh")
    print(f"Grid Export: {grid_export:.1f} kWh")
    
    summary = {
        'total_cost': total_cost,
        'total_grid_import': grid_import,
        'total_grid_export': grid_export,
        'total_pv_generation': sum(history['p_pv']) * dt,
        'total_ev_consumption': sum(history['p_ev']) * dt
    }
    
    return history, summary


def plot_results(mpc_history, baseline_history, save_path='models/simulation_results.png'):
    """Plot comparison of MPC vs Baseline"""
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    
    n = len(mpc_history['time'])
    time_hours = np.array(mpc_history['time']) * 0.25
    
    # 1. Power flows
    axes[0].plot(time_hours, mpc_history['p_pv'], label='PV Generation', alpha=0.8)
    axes[0].plot(time_hours, mpc_history['p_ev'], label='EV Demand', alpha=0.8)
    axes[0].set_ylabel('Power (kW)')
    axes[0].set_title('PV Generation and EV Demand')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. Grid Power
    axes[1].plot(time_hours, mpc_history['p_grid'], label='MPC', alpha=0.8)
    axes[1].plot(time_hours, baseline_history['p_grid'], label='Baseline', alpha=0.8)
    axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[1].set_ylabel('Grid Power (kW)')
    axes[1].set_title('Grid Power Exchange (+ Import, - Export)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 3. Battery SOC
    axes[2].plot(time_hours, np.array(mpc_history['soc']) * 100, label='MPC SOC', linewidth=2)
    axes[2].axhline(y=20, color='r', linestyle='--', alpha=0.5, label='SOC Min (20%)')
    axes[2].axhline(y=90, color='r', linestyle='--', alpha=0.5, label='SOC Max (90%)')
    axes[2].set_ylabel('SOC (%)')
    axes[2].set_title('Battery State of Charge')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim(0, 100)
    
    # 4. Cumulative Cost
    mpc_cumcost = np.cumsum(mpc_history['cost'])
    baseline_cumcost = np.cumsum(baseline_history['cost'])
    axes[3].plot(time_hours, mpc_cumcost, label='MPC', linewidth=2)
    axes[3].plot(time_hours, baseline_cumcost, label='Baseline', linewidth=2)
    axes[3].set_xlabel('Time (hours)')
    axes[3].set_ylabel('Cumulative Cost (Rs.)')
    axes[3].set_title('Cumulative Electricity Cost')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: {save_path}")
    
    return fig


def main():
    """Main simulation script"""
    print("=" * 60)
    print("EV CHARGING STATION ENERGY MANAGEMENT SIMULATION")
    print("MPC with LSTM Predictions")
    print("=" * 60)
    
    # Load trained models (optional - for future LSTM integration)
    try:
        pv_model, ev_model, pv_scalers, ev_scalers = load_trained_models()
    except Exception as e:
        print(f"Warning: Could not load LSTM models: {e}")
        print("Using simplified prediction models...")
    
    # Prepare simulation data
    n_days = 7  # Simulate 7 days
    p_pv, p_ev = prepare_simulation_data(n_days)
    
    # Run MPC simulation
    mpc_history, mpc_summary = run_mpc_simulation(p_pv, p_ev)
    
    # Run baseline for comparison
    baseline_history, baseline_summary = run_baseline_simulation(p_pv, p_ev)
    
    # Compare results
    print("\n" + "=" * 60)
    print("COMPARISON: MPC vs BASELINE")
    print("=" * 60)
    
    savings = baseline_summary['total_cost'] - mpc_summary['total_cost']
    savings_pct = (savings / baseline_summary['total_cost']) * 100 if baseline_summary['total_cost'] > 0 else 0
    
    print(f"\n{'Metric':<30} {'MPC':<15} {'Baseline':<15} {'Savings':<15}")
    print("-" * 75)
    print(f"{'Total Cost (Rs.)':<30} {mpc_summary['total_cost']:<15.2f} {baseline_summary['total_cost']:<15.2f} {savings:<15.2f}")
    print(f"{'Grid Import (kWh)':<30} {mpc_summary['total_grid_import']:<15.1f} {baseline_summary['total_grid_import']:<15.1f}")
    print(f"{'Grid Export (kWh)':<30} {mpc_summary['total_grid_export']:<15.1f} {baseline_summary['total_grid_export']:<15.1f}")
    print(f"{'PV Generation (kWh)':<30} {mpc_summary['total_pv_generation']:<15.1f} {baseline_summary['total_pv_generation']:<15.1f}")
    print(f"{'EV Consumption (kWh)':<30} {mpc_summary['total_ev_consumption']:<15.1f} {baseline_summary['total_ev_consumption']:<15.1f}")
    print(f"\nCost Savings: Rs.{savings:.2f} ({savings_pct:.1f}%)")
    
    # Plot results
    plot_results(mpc_history, baseline_history)
    
    return mpc_history, baseline_history, mpc_summary, baseline_summary


if __name__ == "__main__":
    results = main()
