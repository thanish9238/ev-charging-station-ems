# EV Charging Station Energy Management System

An intelligent Energy Management System (EMS) for Electric Vehicle Charging Stations using **Deep Learning (LSTM)** for forecasting and **Model Predictive Control (MPC)** for optimal energy dispatch.

![System Overview](models/system_overview.png)

## 📋 Overview

This project implements an energy management system based on the IEEE paper methodology:
- **LSTM Neural Networks** for PV generation and EV demand forecasting
- **Model Predictive Control (MPC)** for optimal battery scheduling
- **Time-of-Use (TOU) pricing** optimization for cost minimization

## 🏗️ System Architecture

| Component | Rating | Description |
|-----------|--------|-------------|
| **PV System** | 200 kWp | Solar generation with LSTM forecasting |
| **BESS** | 500 kWh / 250 kW | Battery storage with 20-90% SOC limits |
| **EV Station** | 200 kW | Electric vehicle charging demand |
| **Grid** | 400 kW import / 300 kW export | Bidirectional grid connection |

## 📊 Results

### Cost Savings (7-day simulation)
| Metric | MPC | Baseline | Savings |
|--------|-----|----------|---------|
| Total Cost | ₹180,537 | ₹188,564 | **₹8,027 (4.3%)** |
| Grid Export | 1,220 kWh | 174 kWh | +600% |
| **Annual Projection** | - | - | **~₹4.2 lakhs** |

### MPC Strategy
- **Off-peak (00-05)**: Battery charging at ~50 kW (cheap rates)
- **Peak AM (07-09)**: Battery discharging at ~130 kW, grid export
- **Midday (10-14)**: PV-powered charging at ~40 kW
- **Peak PM (16-21)**: Battery discharging at ~50 kW

## 🧠 Mathematical Formulation

### State Space Model

**SOC Dynamics:**
```
SOC(k+1) = SOC(k) + [η_c × P_charge - P_discharge/η_d] × Δt / C_bess
```

**Power Balance:**
```
P_grid = P_ev + P_bess - P_pv
```

### MPC Objective Function
```
J = w₁×J_cost + w₂×J_peak + w₃×J_degradation + w₄×J_renewable
```

Where:
- `w₁ = 0.6` (Cost minimization)
- `w₂ = 0.2` (Peak shaving)
- `w₃ = 0.1` (Battery degradation)
- `w₄ = 0.1` (Renewable utilization)

## 📁 Project Structure

```
ev-charging-station-ems/
├── system_config.py          # System parameters and ratings
├── data_preprocessing.py     # Data loading and scaling
├── lstm_models.py            # PyTorch LSTM implementations
├── train_models.py           # Model training script
├── mpc_controller.py         # MPC controller implementation
├── state_space_model.py      # Mathematical formulation
├── run_simulation.py         # Main simulation runner
├── generate_visualizations.py # Plot generation
├── datasets/
│   ├── Plant_1_Generation_Data.csv
│   ├── ev_charging_realistic_data.csv
│   └── electricity_pricing_scheme.csv
└── models/                   # Trained models and outputs
    ├── pv_lstm_model.pth
    ├── ev_lstm_model.pth
    └── *.png (visualizations)
```

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- PyTorch
- NumPy, Pandas, Matplotlib, Scikit-learn, SciPy

### Installation

```bash
# Clone the repository
git clone https://github.com/thanish9238/ev-charging-station-ems.git
cd ev-charging-station-ems

# Install dependencies
pip install torch numpy pandas matplotlib scikit-learn scipy
```

### Usage

```bash
# Train LSTM models
python train_models.py --model both

# Run MPC simulation (defaults: skip first 14 days in EV window to avoid constant-demand region;
# PV window starts at day 0 by default; exported as 4 cases of 7 days)
python run_simulation.py

# Explicit: set total days and case size (default behavior is independent weekly cases)
python run_simulation.py --total-days 28 --case-days 7

# Optional: run a single continuous 28-day simulation, then split exports
python run_simulation.py --total-days 28 --case-days 7 --continuous

# Outputs are written under:
#   models\cases\case_01..case_04\ (results.csv, summary.json, plots.png)

# Generate visualizations
python generate_visualizations.py
```

## 📈 LSTM Model Performance

| Model | R² Score | RMSE | MAE |
|-------|----------|------|-----|
| PV Generation | 0.938 | 19.92 kW | 10.64 kW |
| EV Demand | 0.818 | 25.59 kW | 14.75 kW |

## 🔧 Configuration

All system parameters are in `system_config.py`:

```python
BESS_CONFIG = {
    "energy_capacity_kwh": 500,
    "power_rating_kw": 250,
    "soc_min": 0.20,
    "soc_max": 0.90,
    "charge_efficiency": 0.95,
}

MPC_CONFIG = {
    "prediction_horizon": 24,  # 6 hours
    "control_horizon": 8,      # 2 hours
    "time_step_minutes": 15,
}
```

## 📖 References

- IEEE Paper: "Energy Management System for Electric Vehicle Charging Station using Deep Learning and Model Predictive Control"

## 👥 Contributors

- [@thanish9238](https://github.com/thanish9238)
- [@sudheerdonthula](https://github.com/sudheerdonthula)

## 📄 License

This project is for educational and research purposes.

---
*Developed as part of EV Charging Station Energy Management research project*
