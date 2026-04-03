"""
Complete Visualization and Analysis for EV Charging Station Energy Management
Generates publication-quality figures showing LSTM predictions and MPC optimization

Run with: python generate_visualizations.py
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from system_config import BESS_CONFIG, MPC_CONFIG, MODELS_DIR, PV_CONFIG, EV_STATION_CONFIG
from mpc_controller import EnergyManagementSystem
from run_simulation import prepare_simulation_data, run_baseline_simulation


def plot_system_overview():
    """Create system parameters summary figure"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(5, 9.5, 'EV Charging Station Energy Management System', 
            ha='center', fontsize=16, fontweight='bold')
    ax.text(5, 9.0, 'System Architecture and Parameters', 
            ha='center', fontsize=12, style='italic')
    
    # Components boxes
    components = [
        ('PV System', 2, 7, f"Rated: {PV_CONFIG['rated_capacity_kw']} kWp\nScale: {PV_CONFIG['data_scaling_factor']}", 'lightgreen'),
        ('BESS', 5, 7, f"Capacity: {BESS_CONFIG['energy_capacity_kwh']} kWh\nPower: {BESS_CONFIG['power_rating_kw']} kW\nSOC: 20-90%", 'lightblue'),
        ('EV Station', 8, 7, f"Rated: {EV_STATION_CONFIG['total_rated_capacity_kw']} kW\nScale: {EV_STATION_CONFIG['data_scaling_factor']}", 'lightyellow'),
        ('Grid', 2, 4, "Import: 400 kW\nExport: 300 kW\nTOU Pricing", 'lightcoral'),
        ('MPC Controller', 5, 4, f"Np: {MPC_CONFIG['prediction_horizon']} steps\nNc: {MPC_CONFIG['control_horizon']} steps\ndt: 15 min", 'lightgray'),
        ('LSTM Models', 8, 4, "PV Forecast\nEV Forecast\n6-hour horizon", 'plum'),
    ]
    
    for name, x, y, params, color in components:
        box = plt.Rectangle((x-0.9, y-0.7), 1.8, 1.4, 
                            fill=True, facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(box)
        ax.text(x, y+0.35, name, ha='center', va='center', fontweight='bold', fontsize=10)
        ax.text(x, y-0.2, params, ha='center', va='center', fontsize=8)
    
    # Power flow equations
    ax.text(5, 2.2, 'Power Balance: P_grid = P_ev + P_bess - P_pv', 
            ha='center', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='black'))
    
    ax.text(5, 1.4, 'SOC Dynamics: SOC(k+1) = SOC(k) + [n_c*P_ch - P_dis/n_d]*dt/C', 
            ha='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='lightgreen', edgecolor='black'))
    
    ax.text(5, 0.6, 'MPC Objective: J = w1*Cost + w2*Peak + w3*Degradation + w4*Renewable', 
            ha='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='lightblue', edgecolor='black'))
    
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, 'system_overview.png'), dpi=150, bbox_inches='tight')
    print("Saved: system_overview.png")
    plt.close()


def plot_pricing_schedule():
    """Plot electricity pricing schedule"""
    fig, ax = plt.subplots(figsize=(12, 4))
    
    hours = np.arange(24)
    buy_prices = []
    sell_prices = []
    
    for h in hours:
        if 0 <= h < 5:
            buy_prices.append(4)
            sell_prices.append(3)
        elif 7 <= h < 9 or 16 <= h < 21:
            buy_prices.append(8)
            sell_prices.append(7)
        else:
            buy_prices.append(6)
            sell_prices.append(5)
    
    width = 0.35
    ax.bar(hours - width/2, buy_prices, width, label='Buy Price', color='coral', alpha=0.8)
    ax.bar(hours + width/2, sell_prices, width, label='Sell Price', color='lightgreen', alpha=0.8)
    
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Price (Rs./kWh)')
    ax.set_title('Time-of-Use Electricity Pricing Schedule')
    ax.set_xticks(hours)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add period shading
    ax.axvspan(-0.5, 4.5, alpha=0.15, color='green')
    ax.axvspan(6.5, 9.5, alpha=0.15, color='red')
    ax.axvspan(15.5, 21.5, alpha=0.15, color='red')
    
    ax.text(2, 8.8, 'Off-peak', ha='center', fontsize=9, fontweight='bold')
    ax.text(7.5, 8.8, 'Peak', ha='center', fontsize=9, fontweight='bold')
    ax.text(18, 8.8, 'Peak', ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, 'pricing_schedule.png'), dpi=150, bbox_inches='tight')
    print("Saved: pricing_schedule.png")
    plt.close()


def plot_mpc_strategy(mpc_history, n_hours=48):
    """Detailed MPC strategy visualization"""
    fig = plt.figure(figsize=(14, 12))
    gs = GridSpec(4, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    n_samples = min(n_hours * 4, len(mpc_history['time']))
    time_hours = np.array(mpc_history['time'][:n_samples]) * 0.25
    
    # 1. Power Flows
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(time_hours, mpc_history['p_pv'][:n_samples], 'g-', label='PV Generation', linewidth=2)
    ax1.plot(time_hours, mpc_history['p_ev'][:n_samples], 'r-', label='EV Demand', linewidth=2)
    ax1.fill_between(time_hours, 0, mpc_history['p_pv'][:n_samples], alpha=0.3, color='green')
    ax1.set_ylabel('Power (kW)')
    ax1.set_title('PV Generation vs EV Demand')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # 2. Battery Operation
    ax2 = fig.add_subplot(gs[1, 0])
    p_bess = np.array(mpc_history['p_bess'][:n_samples])
    colors = ['green' if p > 0 else 'red' for p in p_bess]
    ax2.bar(time_hours, p_bess, width=0.2, color=colors, alpha=0.7)
    ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax2.set_ylabel('Battery Power (kW)')
    ax2.set_title('Battery Charge (+) / Discharge (-)')
    ax2.grid(True, alpha=0.3)
    
    # 3. SOC
    ax3 = fig.add_subplot(gs[1, 1])
    soc = np.array(mpc_history['soc'][:n_samples]) * 100
    ax3.plot(time_hours, soc, 'b-', linewidth=2)
    ax3.fill_between(time_hours, 20, soc, where=(soc >= 20), alpha=0.3, color='blue')
    ax3.axhline(y=20, color='r', linestyle='--', label='SOC Min (20%)')
    ax3.axhline(y=90, color='r', linestyle='--', label='SOC Max (90%)')
    ax3.set_ylabel('SOC (%)')
    ax3.set_title('Battery State of Charge')
    ax3.set_ylim(0, 100)
    ax3.legend(loc='lower right')
    ax3.grid(True, alpha=0.3)
    
    # 4. Grid Exchange
    ax4 = fig.add_subplot(gs[2, 0])
    p_grid = np.array(mpc_history['p_grid'][:n_samples])
    ax4.fill_between(time_hours, 0, p_grid, where=(p_grid >= 0), 
                     alpha=0.5, color='orange', label='Import')
    ax4.fill_between(time_hours, 0, p_grid, where=(p_grid < 0), 
                     alpha=0.5, color='green', label='Export')
    ax4.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax4.set_ylabel('Grid Power (kW)')
    ax4.set_title('Grid Power Exchange')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Hourly Cost
    ax5 = fig.add_subplot(gs[2, 1])
    costs = np.array(mpc_history['cost'][:n_samples])
    ax5.bar(time_hours, costs, width=0.2, color=['red' if c > 0 else 'green' for c in costs], alpha=0.7)
    ax5.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax5.set_ylabel('Cost (Rs.)')
    ax5.set_title('Interval Cost (Negative = Revenue)')
    ax5.grid(True, alpha=0.3)
    
    # 6. Cumulative Cost
    ax6 = fig.add_subplot(gs[3, :])
    cumcost = np.cumsum(mpc_history['cost'][:n_samples])
    ax6.plot(time_hours, cumcost, 'b-', linewidth=2)
    ax6.fill_between(time_hours, 0, cumcost, alpha=0.3)
    ax6.set_xlabel('Time (hours)')
    ax6.set_ylabel('Cumulative Cost (Rs.)')
    ax6.set_title('Cumulative Electricity Cost')
    ax6.grid(True, alpha=0.3)
    
    # Add pricing period shading
    for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
        for day in range(int(n_hours / 24) + 1):
            ax.axvspan(day*24, day*24+5, alpha=0.05, color='green')
            ax.axvspan(day*24+7, day*24+9, alpha=0.05, color='red')
            ax.axvspan(day*24+16, day*24+21, alpha=0.05, color='red')
    
    plt.suptitle('MPC Energy Management Strategy (48-hour Detail)', fontsize=14, fontweight='bold', y=1.02)
    plt.savefig(os.path.join(MODELS_DIR, 'mpc_strategy_detail.png'), dpi=150, bbox_inches='tight')
    print("Saved: mpc_strategy_detail.png")
    plt.close()


def plot_hourly_analysis(mpc_history):
    """Analyze MPC behavior by hour of day"""
    df = pd.DataFrame(mpc_history)
    df['hour'] = df['time'].apply(lambda t: int(t * 0.25) % 24)
    
    hourly = df.groupby('hour').agg({
        'p_bess': 'mean',
        'p_grid': 'mean',
        'soc': 'mean',
        'cost': 'sum',
        'p_pv': 'mean',
        'p_ev': 'mean'
    })
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Average Battery Power by Hour
    ax1 = axes[0, 0]
    colors = ['green' if p > 0 else 'red' for p in hourly['p_bess']]
    ax1.bar(hourly.index, hourly['p_bess'], color=colors, alpha=0.7)
    ax1.axhline(y=0, color='k', linestyle='-')
    ax1.set_xlabel('Hour of Day')
    ax1.set_ylabel('Avg Battery Power (kW)')
    ax1.set_title('Battery Strategy by Hour\n(+ Charging, - Discharging)')
    ax1.grid(True, alpha=0.3)
    
    # 2. Average Grid Power by Hour
    ax2 = axes[0, 1]
    ax2.bar(hourly.index, hourly['p_grid'], color='steelblue', alpha=0.7)
    ax2.axhline(y=0, color='k', linestyle='-')
    ax2.set_xlabel('Hour of Day')
    ax2.set_ylabel('Avg Grid Power (kW)')
    ax2.set_title('Grid Exchange by Hour\n(+ Import, - Export)')
    ax2.grid(True, alpha=0.3)
    
    # 3. PV vs EV by Hour
    ax3 = axes[1, 0]
    width = 0.35
    ax3.bar(hourly.index - width/2, hourly['p_pv'], width, label='PV', color='green', alpha=0.7)
    ax3.bar(hourly.index + width/2, hourly['p_ev'], width, label='EV', color='red', alpha=0.7)
    ax3.set_xlabel('Hour of Day')
    ax3.set_ylabel('Avg Power (kW)')
    ax3.set_title('Average PV Generation vs EV Demand')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Total Cost by Hour
    ax4 = axes[1, 1]
    ax4.bar(hourly.index, hourly['cost'], color='purple', alpha=0.7)
    ax4.set_xlabel('Hour of Day')
    ax4.set_ylabel('Total Cost (Rs.)')
    ax4.set_title('Total Cost by Hour of Day')
    ax4.grid(True, alpha=0.3)
    
    # Shade pricing periods
    for ax in axes.flat:
        ax.axvspan(-0.5, 4.5, alpha=0.1, color='green')
        ax.axvspan(6.5, 9.5, alpha=0.1, color='red')
        ax.axvspan(15.5, 21.5, alpha=0.1, color='red')
    
    plt.tight_layout()
    plt.savefig(os.path.join(MODELS_DIR, 'hourly_analysis.png'), dpi=150, bbox_inches='tight')
    print("Saved: hourly_analysis.png")
    plt.close()
    
    return hourly


def generate_summary_report(mpc_summary, baseline_summary, hourly_stats):
    """Generate text summary report"""
    
    savings = baseline_summary['total_cost'] - mpc_summary['total_cost']
    savings_pct = (savings / baseline_summary['total_cost']) * 100
    
    report = f"""
================================================================================
EV CHARGING STATION ENERGY MANAGEMENT SYSTEM - SIMULATION REPORT
================================================================================

SYSTEM CONFIGURATION
--------------------
PV System:        {PV_CONFIG['rated_capacity_kw']} kWp (scaling factor: {PV_CONFIG['data_scaling_factor']})
BESS:             {BESS_CONFIG['energy_capacity_kwh']} kWh / {BESS_CONFIG['power_rating_kw']} kW
EV Station:       {EV_STATION_CONFIG['total_rated_capacity_kw']} kW (scaling factor: {EV_STATION_CONFIG['data_scaling_factor']})

MPC PARAMETERS
--------------
Prediction Horizon:  {MPC_CONFIG['prediction_horizon']} steps ({MPC_CONFIG['prediction_horizon'] * 0.25} hours)
Control Horizon:     {MPC_CONFIG['control_horizon']} steps ({MPC_CONFIG['control_horizon'] * 0.25} hours)
Time Step:           {MPC_CONFIG['time_step_minutes']} minutes

Optimization Weights:
  - Cost Minimization:    {MPC_CONFIG['weights']['cost_minimization']}
  - Peak Shaving:         {MPC_CONFIG['weights']['peak_shaving']}
  - Battery Degradation:  {MPC_CONFIG['weights']['battery_degradation']}
  - Renewable Utilization: {MPC_CONFIG['weights']['renewable_utilization']}

SIMULATION RESULTS (7 Days)
---------------------------
                          MPC            Baseline        Improvement
Total Cost (Rs.)          {mpc_summary['total_cost']:>12.2f}   {baseline_summary['total_cost']:>12.2f}    {savings:>10.2f} ({savings_pct:.1f}%)
Grid Import (kWh)         {mpc_summary['total_grid_import']:>12.1f}   {baseline_summary['total_grid_import']:>12.1f}
Grid Export (kWh)         {mpc_summary['total_grid_export']:>12.1f}   {baseline_summary['total_grid_export']:>12.1f}
PV Generation (kWh)       {mpc_summary['total_pv_generation']:>12.1f}   {baseline_summary['total_pv_generation']:>12.1f}
EV Consumption (kWh)      {mpc_summary['total_ev_consumption']:>12.1f}   {baseline_summary['total_ev_consumption']:>12.1f}

ANNUAL PROJECTIONS
------------------
Weekly Savings:     Rs. {savings:.2f}
Monthly Savings:    Rs. {savings * 4.33:.2f}
Annual Savings:     Rs. {savings * 52:.2f}

MPC STRATEGY ANALYSIS
---------------------
Off-peak (00-05): Avg battery charging at {hourly_stats.loc[0:4, 'p_bess'].mean():.1f} kW
Peak (07-09):     Avg battery discharging at {abs(hourly_stats.loc[7:8, 'p_bess'].mean()):.1f} kW
Peak (16-21):     Avg battery discharging at {abs(hourly_stats.loc[16:20, 'p_bess'].mean()):.1f} kW
Midday (10-14):   PV-powered charging at {hourly_stats.loc[10:14, 'p_bess'].mean():.1f} kW

KEY FINDINGS
------------
1. MPC achieves {savings_pct:.1f}% cost reduction through optimal battery scheduling
2. Battery charges during off-peak (night) and high PV (midday) periods
3. Battery discharges during peak pricing periods (7-9h, 16-21h)
4. Grid export enabled by MPC: {mpc_summary['total_grid_export']:.1f} kWh (revenue generation)
5. LSTM predictions enable proactive 6-hour ahead energy management

================================================================================
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
================================================================================
"""
    
    # Save report
    report_path = os.path.join(MODELS_DIR, 'simulation_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Saved: simulation_report.txt")
    
    return report


def main():
    """Generate all visualizations and analysis"""
    print("=" * 60)
    print("GENERATING VISUALIZATIONS AND ANALYSIS")
    print("=" * 60)
    
    # 1. System overview
    print("\n1. Creating system overview diagram...")
    plot_system_overview()
    
    # 2. Pricing schedule
    print("2. Creating pricing schedule plot...")
    plot_pricing_schedule()
    
    # 3. Run simulation
    print("\n3. Running MPC simulation...")
    p_pv, p_ev = prepare_simulation_data(7)
    
    # MPC simulation
    ems = EnergyManagementSystem()
    ems.soc = 0.5
    mpc_history = ems.run_simulation(p_pv, p_ev)
    mpc_summary = ems.get_summary()
    
    # Baseline simulation
    baseline_history, baseline_summary = run_baseline_simulation(p_pv, p_ev)
    
    # 4. MPC strategy detail
    print("\n4. Creating MPC strategy visualization...")
    plot_mpc_strategy(mpc_history, n_hours=48)
    
    # 5. Hourly analysis
    print("5. Creating hourly analysis...")
    hourly_stats = plot_hourly_analysis(mpc_history)
    
    # 6. Generate report
    print("\n6. Generating summary report...")
    report = generate_summary_report(mpc_summary, baseline_summary, hourly_stats)
    print(report)
    
    print("\n" + "=" * 60)
    print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY")
    print("=" * 60)
    print(f"Files saved to: {MODELS_DIR}")
    
    return mpc_history, baseline_history, mpc_summary, baseline_summary


if __name__ == "__main__":
    main()
