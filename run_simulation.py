"""
Complete Energy Management Simulation
Integrates LSTM predictions with MPC controller using real data

Run with: python run_simulation.py
"""

import sys
import os
import json
import argparse
from collections import Counter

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


def _time_slot_from_hour(hour: float) -> int:
    if 0 <= hour < 5:
        return 0
    if (7 <= hour < 9) or (16 <= hour < 21):
        return 2
    return 1


def _build_one_step_lstm_predictions(timestamps: pd.Series, pv_actual: np.ndarray, ev_actual: np.ndarray, pv_model=None, ev_model=None):
    """Walk-forward 1-step predictions for the whole simulation horizon.

    Produces fluctuating prediction series aligned to each timestep.
    """
    n = len(pv_actual)
    pv_pred = None
    ev_pred = None

    # Precompute time features from timestamps
    ts = pd.to_datetime(timestamps)
    hour_decimal = ts.dt.hour.to_numpy() + ts.dt.minute.to_numpy() / 60.0
    day_of_week = ts.dt.dayofweek.to_numpy()
    month = ts.dt.month.to_numpy()
    is_weekend = (day_of_week >= 5).astype(int)
    time_slot = np.array([_time_slot_from_hour(h) for h in ts.dt.hour.to_numpy()], dtype=int)

    if pv_model is not None and getattr(pv_model, 'scaler_X', None) is not None and getattr(pv_model, 'scaler_y', None) is not None:
        seq_len = pv_model.seq_length
        pv_pred = np.array(pv_actual, dtype=float)
        m = n - seq_len
        if m > 0:
            X = np.zeros((m, seq_len, 4), dtype=float)
            for k in range(m):
                i = k + seq_len
                idx = slice(i - seq_len, i)
                X[k, :, 0] = hour_decimal[idx]
                X[k, :, 1] = day_of_week[idx]
                X[k, :, 2] = month[idx]
                X[k, :, 3] = pv_actual[idx]

            X2 = X.reshape(-1, 4)
            X2s = pv_model.scaler_X.transform(X2).reshape(m, seq_len, 4)
            y_scaled = pv_model.predict(X2s)
            y = pv_model.scaler_y.inverse_transform(y_scaled).reshape(-1)
            pv_pred[seq_len:] = y

    if ev_model is not None and getattr(ev_model, 'scaler_X', None) is not None and getattr(ev_model, 'scaler_y', None) is not None:
        seq_len = ev_model.seq_length
        ev_pred = np.array(ev_actual, dtype=float)
        m = n - seq_len
        if m > 0:
            X = np.zeros((m, seq_len, 5), dtype=float)
            for k in range(m):
                i = k + seq_len
                idx = slice(i - seq_len, i)
                X[k, :, 0] = hour_decimal[idx]
                X[k, :, 1] = day_of_week[idx]
                X[k, :, 2] = is_weekend[idx]
                X[k, :, 3] = time_slot[idx]
                X[k, :, 4] = ev_actual[idx]

            X2 = X.reshape(-1, 5)
            X2s = ev_model.scaler_X.transform(X2).reshape(m, seq_len, 5)
            y_scaled = ev_model.predict(X2s)
            y = ev_model.scaler_y.inverse_transform(y_scaled).reshape(-1)
            ev_pred[seq_len:] = y

    return pv_pred, ev_pred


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


def _steps_per_day():
    return int((24 * 60) / MPC_CONFIG["time_step_minutes"])


def prepare_simulation_data(n_days=28, pv_start_day=0, ev_start_index=5568):
    """Prepare aligned PV and EV data for simulation.

    Returns:
        timestamps: pandas.DatetimeIndex for plotting/export (from PV series)
        p_pv: np.ndarray PV power [kW]
        p_ev: np.ndarray EV demand [kW]
    """
    steps_per_day = _steps_per_day()
    n_steps = n_days * steps_per_day

    print(f"\nPreparing {n_days} days ({n_steps} steps) of simulation data...")

    pv_df = load_pv_data()
    ev_df = load_ev_data()
    ev_demand = aggregate_ev_demand(ev_df, interval_minutes=MPC_CONFIG["time_step_minutes"])

    pv_start = pv_start_day * steps_per_day
    pv_end = pv_start + n_steps
    if pv_end > len(pv_df):
        max_start_step = max(0, len(pv_df) - n_steps)
        max_start_day = max_start_step // steps_per_day
        available_days = len(pv_df) / steps_per_day
        raise ValueError(
            f"Not enough PV data for {n_days} days from start day {pv_start_day}. "
            f"PV has ~{available_days:.1f} days total; maximum valid pv_start_day for {n_days} days is {max_start_day}. "
            f"Fix: reduce --pv-start-day or keep PV at 0 and only skip EV with --skip-days."
        )

    ev_start = ev_start_index
    ev_end = ev_start + n_steps
    if ev_end > len(ev_demand):
        raise ValueError(f"Not enough EV data for {n_days} days from EV start index {ev_start_index}.")

    pv_samples = pv_df.iloc[pv_start:pv_end].copy()
    ev_samples = ev_demand.iloc[ev_start:ev_end].copy()

    timestamps = pd.to_datetime(pv_samples['datetime']).reset_index(drop=True)
    p_pv = pv_samples['pv_power_kw'].to_numpy(dtype=float)
    p_ev = ev_samples['ev_demand_kw'].to_numpy(dtype=float)

    print(f"  PV data: {len(p_pv)} samples, range: {p_pv.min():.1f} - {p_pv.max():.1f} kW")
    print(f"  EV data: {len(p_ev)} samples, range: {p_ev.min():.1f} - {p_ev.max():.1f} kW")

    return timestamps, p_pv, p_ev


def run_mpc_simulation(p_pv, p_ev, initial_soc=0.5, pv_pred_series=None, ev_pred_series=None):
    """Run MPC-controlled simulation"""
    print("\n" + "=" * 60)
    print("MPC SIMULATION")
    print("=" * 60)

    ems = EnergyManagementSystem(pv_pred_series=pv_pred_series, ev_pred_series=ev_pred_series)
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
    dt = MPC_CONFIG["time_step_hours"]  # time step in hours
    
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


def _history_to_df(history, timestamps=None):
    steps_per_day = _steps_per_day()

    df = pd.DataFrame(history)
    if timestamps is not None:
        df.insert(0, 'timestamp', pd.to_datetime(timestamps.iloc[:len(df)]).values)

    df['day'] = (df['time'] // steps_per_day) + 1
    df['step_in_day'] = df['time'] % steps_per_day
    df['cum_cost'] = df['cost'].cumsum()

    # One-step-ahead prediction error (prediction at t for t+1 vs actual at t+1)
    if 'ev_pred_next' in df.columns:
        df['ev_actual_next'] = df['p_ev'].shift(-1)
        df['ev_pred_next_error'] = df['ev_actual_next'] - df['ev_pred_next']

    if 'pv_pred_next' in df.columns:
        df['pv_actual_next'] = df['p_pv'].shift(-1)
        df['pv_pred_next_error'] = df['pv_actual_next'] - df['pv_pred_next']

    return df


def _case_summary(mpc_df, baseline_df):
    dt = MPC_CONFIG['time_step_hours']

    mpc_total_cost = float(mpc_df['cost'].sum())
    base_total_cost = float(baseline_df['cost'].sum())
    savings = base_total_cost - mpc_total_cost
    savings_pct = (savings / base_total_cost * 100.0) if base_total_cost > 0 else 0.0

    strat_counts = Counter(mpc_df.get('strategy_tag', pd.Series(dtype=str)).dropna().astype(str))

    soc_min = BESS_CONFIG['soc_min']
    soc_max = BESS_CONFIG['soc_max']
    soc_viol = int(((mpc_df['soc'] < soc_min) | (mpc_df['soc'] > soc_max)).sum())

    return {
        'n_steps': int(len(mpc_df)),
        'n_days': float(len(mpc_df) / _steps_per_day()),
        'mpc': {
            'total_cost': mpc_total_cost,
            'grid_import_kwh': float((mpc_df['p_grid'].clip(lower=0).sum()) * dt),
            'grid_export_kwh': float(((-mpc_df['p_grid']).clip(lower=0).sum()) * dt),
            'pv_generation_kwh': float(mpc_df['p_pv'].sum() * dt),
            'ev_consumption_kwh': float(mpc_df['p_ev'].sum() * dt),
            'soc_min': float(mpc_df['soc'].min()),
            'soc_max': float(mpc_df['soc'].max()),
            'soc_violations_steps': soc_viol,
            'mpc_success_rate': float(mpc_df.get('mpc_success', pd.Series([True] * len(mpc_df))).mean()),
        },
        'baseline': {
            'total_cost': base_total_cost,
            'grid_import_kwh': float((baseline_df['p_grid'].clip(lower=0).sum()) * dt),
            'grid_export_kwh': float(((-baseline_df['p_grid']).clip(lower=0).sum()) * dt),
            'pv_generation_kwh': float(baseline_df['p_pv'].sum() * dt),
            'ev_consumption_kwh': float(baseline_df['p_ev'].sum() * dt),
        },
        'savings': {
            'absolute': float(savings),
            'percent': float(savings_pct),
        },
        'strategy_tags': dict(strat_counts.most_common()),
    }


def _plot_case_signals(mpc_df, baseline_df, save_path, title):
    """Figure 1: 4 panels (predicted signals, control, grid, SOC)."""
    t_hours = np.arange(len(mpc_df)) * MPC_CONFIG['time_step_hours']

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)

    # 1) Predicted PV vs Predicted EV (signals used by controller)
    if 'pv_pred_next' in mpc_df.columns and 'ev_pred_next' in mpc_df.columns:
        axes[0].plot(t_hours, mpc_df['pv_pred_next'], label='PV predicted (t+1)', alpha=0.85)
        axes[0].plot(t_hours, mpc_df['ev_pred_next'], label='EV predicted (t+1)', alpha=0.85)
        axes[0].set_title(f'{title} — Predicted PV vs Predicted EV (used for control)')
    else:
        axes[0].plot(t_hours, mpc_df['p_pv'], label='PV actual (kW)', alpha=0.85)
        axes[0].plot(t_hours, mpc_df['p_ev'], label='EV actual (kW)', alpha=0.85)
        axes[0].set_title(f'{title} — Signals')

    axes[0].set_ylabel('kW')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    # 2) Control actions
    axes[1].plot(t_hours, mpc_df['p_bess'], label='Battery power (+charge, -discharge)', alpha=0.9)
    axes[1].axhline(0, color='k', linestyle='--', alpha=0.3)
    axes[1].set_ylabel('kW')
    axes[1].set_title('Control action (MPC)')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)

    # 3) Grid exchange (MPC vs baseline)
    axes[2].plot(t_hours, mpc_df['p_grid'], label='Grid power MPC', alpha=0.85)
    axes[2].plot(t_hours, baseline_df['p_grid'], label='Grid power Baseline', alpha=0.85)
    axes[2].axhline(0, color='k', linestyle='--', alpha=0.3)
    axes[2].set_ylabel('kW')
    axes[2].set_title('Grid exchange (+import, -export)')
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)

    # 4) SOC (no cost here)
    axes[3].plot(t_hours, mpc_df['soc'] * 100.0, label='SOC MPC (%)', linewidth=2)
    axes[3].axhline(BESS_CONFIG['soc_min'] * 100.0, color='r', linestyle='--', alpha=0.4, label='SOC min/max')
    axes[3].axhline(BESS_CONFIG['soc_max'] * 100.0, color='r', linestyle='--', alpha=0.4)
    axes[3].set_ylabel('SOC (%)')
    axes[3].set_xlabel('Time (hours)')
    axes[3].set_title('SOC constraints')
    axes[3].legend(loc='upper right')
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _plot_case_cost(mpc_df, baseline_df, save_path, title):
    """Figure 2: cost-only plots."""
    t_hours = np.arange(len(mpc_df)) * MPC_CONFIG['time_step_hours']

    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)

    axes[0].plot(t_hours, mpc_df['cost'], label='Step cost MPC', alpha=0.85)
    axes[0].plot(t_hours, baseline_df['cost'], label='Step cost Baseline', alpha=0.85)
    axes[0].axhline(0, color='k', linestyle='--', alpha=0.2)
    axes[0].set_ylabel('Rs.')
    axes[0].set_title(f'{title} — Step cost')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_hours, mpc_df['cum_cost'], label='Cumulative cost MPC', linewidth=2)
    axes[1].plot(t_hours, baseline_df['cum_cost'], label='Cumulative cost Baseline', linewidth=2)
    axes[1].set_xlabel('Time (hours)')
    axes[1].set_ylabel('Rs.')
    axes[1].set_title('Cumulative cost')
    axes[1].legend(loc='upper left')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _export_case(case_idx, mpc_df, baseline_df, out_dir):
    case_dir = os.path.join(out_dir, f"case_{case_idx:02d}")
    os.makedirs(case_dir, exist_ok=True)

    # Merge baseline columns (prefixed) into one results.csv
    base_cols = ['p_grid', 'cost', 'cum_cost']
    merged = mpc_df.copy()
    for c in base_cols:
        merged[f'baseline_{c}'] = baseline_df[c].values

    results_path = os.path.join(case_dir, 'results.csv')
    merged.to_csv(results_path, index=False)

    summary = _case_summary(mpc_df, baseline_df)
    summary_path = os.path.join(case_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    plot_path = os.path.join(case_dir, 'plots.png')
    _plot_case_signals(mpc_df, baseline_df, plot_path, title=f"Case {case_idx:02d}")

    cost_path = os.path.join(case_dir, 'cost.png')
    _plot_case_cost(mpc_df, baseline_df, cost_path, title=f"Case {case_idx:02d}")

    return case_dir


def _normalize_case_dfs(mpc_case, baseline_case):
    steps_per_day = _steps_per_day()

    # Reset time base to make each case self-contained (Day 1..7)
    mpc_case = mpc_case.reset_index(drop=True).copy()
    baseline_case = baseline_case.reset_index(drop=True).copy()

    mpc_case['time'] = np.arange(len(mpc_case), dtype=int)
    baseline_case['time'] = np.arange(len(baseline_case), dtype=int)

    for df in (mpc_case, baseline_case):
        df['day'] = (df['time'] // steps_per_day) + 1
        df['step_in_day'] = df['time'] % steps_per_day
        df['cum_cost'] = df['cost'].cumsum()

    # Recompute prediction error after reindex
    if 'ev_pred_next' in mpc_case.columns:
        mpc_case['ev_actual_next'] = mpc_case['p_ev'].shift(-1)
        mpc_case['ev_pred_next_error'] = mpc_case['ev_actual_next'] - mpc_case['ev_pred_next']

    if 'pv_pred_next' in mpc_case.columns:
        mpc_case['pv_actual_next'] = mpc_case['p_pv'].shift(-1)
        mpc_case['pv_pred_next_error'] = mpc_case['pv_actual_next'] - mpc_case['pv_pred_next']

    return mpc_case, baseline_case


def main():
    parser = argparse.ArgumentParser(description='Run EMS simulation and export 4x7-day case outputs')
    parser.add_argument('--total-days', type=int, default=28)
    parser.add_argument('--case-days', type=int, default=7)

    # Skip initial constant-demand region in EV series (default: skip first 14 days)
    parser.add_argument('--skip-days', type=int, default=14, help='Skip this many days in EV demand window (PV unaffected by default)')

    # Optional overrides
    parser.add_argument('--pv-start-day', type=int, default=None, help='Start day offset for PV window (default: 0)')
    parser.add_argument('--ev-base-index', type=int, default=5568)
    parser.add_argument('--ev-start-index', type=int, default=None, help='Absolute EV start index (overrides ev-base-index+skip-days)')

    parser.add_argument('--continuous', action='store_true', help='Run one continuous simulation and then split into cases (default: 4 independent cases)')
    parser.add_argument('--outdir', type=str, default=os.path.join(MODELS_DIR, 'cases'))
    args = parser.parse_args()

    print("=" * 60)
    print("EV CHARGING STATION ENERGY MANAGEMENT SIMULATION")
    print("MPC with prediction transparency")
    print("=" * 60)

    # Load trained models (optional). If available, we precompute LSTM prediction series for plotting/control.
    pv_model = None
    ev_model = None
    try:
        pv_model, ev_model, _, _ = load_trained_models()
    except Exception as e:
        print(f"Warning: Could not load LSTM models: {e}")
        print("Using simplified prediction models...")

    steps_per_day = _steps_per_day()
    # Important: skipping 14 days is meant to avoid the *EV* constant region; PV dataset may not have 42 days available.
    pv_start_day = args.pv_start_day if args.pv_start_day is not None else 0
    ev_start_index = args.ev_start_index if args.ev_start_index is not None else (args.ev_base_index + args.skip_days * steps_per_day)

    timestamps, p_pv, p_ev = prepare_simulation_data(
        n_days=args.total_days,
        pv_start_day=pv_start_day,
        ev_start_index=ev_start_index,
    )

    pv_pred_series, ev_pred_series = _build_one_step_lstm_predictions(
        timestamps=timestamps,
        pv_actual=p_pv,
        ev_actual=p_ev,
        pv_model=pv_model,
        ev_model=ev_model,
    )
    if pv_pred_series is not None and ev_pred_series is not None:
        print("Using trained LSTM prediction series for control/plots.")

    case_steps = args.case_days * steps_per_day
    n_cases = int(np.ceil(len(p_pv) / case_steps))

    out_dir = args.outdir
    os.makedirs(out_dir, exist_ok=True)

    case_dirs = []

    if not args.continuous:
        # Run 7-day simulation 4 times (independent cases)
        for i in range(n_cases):
            seg_start = i * case_steps
            seg_end = min((i + 1) * case_steps, len(p_pv))
            if seg_end <= seg_start:
                break

            print("\n" + "=" * 60)
            print(f"CASE {i+1:02d}: steps {seg_start}..{seg_end-1} ({(seg_end-seg_start)/steps_per_day:.1f} days)")
            print("=" * 60)

            p_pv_seg = p_pv[seg_start:seg_end]
            p_ev_seg = p_ev[seg_start:seg_end]

            pv_pred_seg = pv_pred_series[seg_start:seg_end] if pv_pred_series is not None else None
            ev_pred_seg = ev_pred_series[seg_start:seg_end] if ev_pred_series is not None else None

            mpc_history, _ = run_mpc_simulation(
                p_pv_seg,
                p_ev_seg,
                initial_soc=BESS_CONFIG['initial_soc'],
                pv_pred_series=pv_pred_seg,
                ev_pred_series=ev_pred_seg,
            )
            baseline_history, _ = run_baseline_simulation(p_pv_seg, p_ev_seg, initial_soc=BESS_CONFIG['initial_soc'])

            ts_seg = timestamps.iloc[seg_start:seg_end].reset_index(drop=True)
            mpc_df = _history_to_df(mpc_history, timestamps=ts_seg)
            baseline_df = _history_to_df(baseline_history, timestamps=ts_seg)

            mpc_df, baseline_df = _normalize_case_dfs(mpc_df, baseline_df)

            case_dir = _export_case(i + 1, mpc_df, baseline_df, out_dir)
            case_dirs.append(case_dir)
    else:
        # Run 28-day simulation once, then split into 4 case exports
        mpc_history, _ = run_mpc_simulation(
            p_pv,
            p_ev,
            initial_soc=BESS_CONFIG['initial_soc'],
            pv_pred_series=pv_pred_series,
            ev_pred_series=ev_pred_series,
        )
        baseline_history, _ = run_baseline_simulation(p_pv, p_ev, initial_soc=BESS_CONFIG['initial_soc'])

        mpc_df_all = _history_to_df(mpc_history, timestamps=timestamps)
        baseline_df_all = _history_to_df(baseline_history, timestamps=timestamps)

        for i in range(n_cases):
            seg_start = i * case_steps
            seg_end = min((i + 1) * case_steps, len(mpc_df_all))
            if seg_end <= seg_start:
                break

            mpc_case = mpc_df_all.iloc[seg_start:seg_end].copy()
            baseline_case = baseline_df_all.iloc[seg_start:seg_end].copy()

            mpc_case, baseline_case = _normalize_case_dfs(mpc_case, baseline_case)

            case_dir = _export_case(i + 1, mpc_case, baseline_case, out_dir)
            case_dirs.append(case_dir)

    print("\n" + "=" * 60)
    print("CASE EXPORTS WRITTEN")
    print("=" * 60)
    for d in case_dirs:
        print(f"  {d}")

    return case_dirs


if __name__ == "__main__":
    results = main()
