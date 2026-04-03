"""
EV Charging Station Energy Management System - System Configuration
Based on IEEE Paper Methodology and Dataset Analysis

This file defines the rated capacities and system parameters for:
- PV Generation System
- Battery Energy Storage System (BESS)
- EV Charging Station
- Grid Connection
"""

# ==============================================================================
# PV GENERATION SYSTEM
# ==============================================================================
PV_CONFIG = {
    "rated_capacity_kw": 200,          # 200 kWp rated capacity
    "peak_output_kw": 180,             # ~90% of rated at peak sun
    "daily_generation_kwh": 900,       # Average daily generation
    "num_inverters": 2,                # Number of inverters
    "efficiency": 0.18,                # Panel efficiency (18%)
    "degradation_factor": 0.98,        # Annual degradation
    
    # Scaling factor to convert Plant_1 dataset (~20 MW) to our system (200 kW)
    "data_scaling_factor": 0.01,       # Multiply AC_POWER by this
}

# ==============================================================================
# BATTERY ENERGY STORAGE SYSTEM (BESS)
# ==============================================================================
BESS_CONFIG = {
    "energy_capacity_kwh": 500,        # Total battery capacity (increased)
    "power_rating_kw": 250,            # Max charge/discharge rate (0.5C)
    "soc_min": 0.20,                   # Minimum SOC (20%)
    "soc_max": 0.90,                   # Maximum SOC (90%)
    "usable_capacity_kwh": 350,        # 70% of total (between min/max SOC)
    "initial_soc": 0.50,               # Starting SOC (50%)
    "round_trip_efficiency": 0.90,     # 90% efficiency
    "charge_efficiency": 0.95,         # Charging efficiency
    "discharge_efficiency": 0.95,      # Discharging efficiency
    "c_rate": 0.5,                     # C-rate for cycling
    "self_discharge_rate": 0.001,      # Per day (0.1%)
    "max_cycles_per_day": 2,           # Limit cycling for battery life
}

# ==============================================================================
# EV CHARGING STATION
# ==============================================================================
EV_STATION_CONFIG = {
    "total_rated_capacity_kw": 200,    # Scaled down station capacity
    "num_chargers": 5,                 # Total number of chargers
    
    # Charger breakdown
    "fast_chargers": {
        "count": 2,
        "power_kw": 50,                # DC fast chargers
        "efficiency": 0.92,
    },
    "standard_chargers": {
        "count": 2,
        "power_kw": 22,                # AC Level 2
        "efficiency": 0.95,
    },
    "slow_chargers": {
        "count": 1,
        "power_kw": 7,                 # AC Level 1
        "efficiency": 0.97,
    },
    
    "peak_utilization": 0.85,          # Max 85% simultaneous utilization
    "daily_throughput_kwh": 1600,      # Average daily energy delivery
    
    # EV data scaling factor (scale down to match system)
    # Original data: 250-620 kW -> Target: ~125-310 kW (0.5x)
    "data_scaling_factor": 0.5,
}

# ==============================================================================
# GRID CONNECTION
# ==============================================================================
GRID_CONFIG = {
    "import_limit_kw": 300,            # Max import from grid
    "export_limit_kw": 300,            # Max export to grid
    "connection_type": "bidirectional",
    
    # Pricing scheme (₹/kWh)
    "pricing": {
        "off_peak": {"buy": 4, "sell": 3, "hours": [(0, 5)]},
        "medium": {"buy": 6, "sell": 5, "hours": [(5, 7), (9, 16), (21, 24)]},
        "peak": {"buy": 8, "sell": 7, "hours": [(7, 9), (16, 21)]},
    },
}

# ==============================================================================
# MPC CONTROLLER PARAMETERS
# ==============================================================================
MPC_CONFIG = {
    "prediction_horizon": 24,          # 24 time steps ahead (6 hours)
    "control_horizon": 8,              # 8 time steps for control (2 hours)
    "time_step_minutes": 15,           # 15-minute intervals
    "time_step_hours": 0.25,           # For calculations
    
    # Weights for multi-objective optimization (tuned for cost savings)
    "weights": {
        "cost_minimization": 0.6,      # Prioritize electricity cost
        "peak_shaving": 0.2,           # Reduce peak demand
        "battery_degradation": 0.1,    # Minimize battery cycling
        "renewable_utilization": 0.1,  # Maximize PV usage
    },
    
    # Constraints
    "constraints": {
        "grid_import_max_kw": 400,     # Increased for larger station
        "grid_export_max_kw": 300,
        "bess_power_max_kw": 250,      # Match new BESS rating
        "soc_min": 0.20,
        "soc_max": 0.90,
    },
}

# ==============================================================================
# DEEP LEARNING MODEL PARAMETERS
# ==============================================================================
DL_CONFIG = {
    # LSTM for demand prediction
    "lstm_demand": {
        "input_features": ["hour", "day_of_week", "temperature", "prev_demand"],
        "sequence_length": 24,         # 24 time steps history
        "hidden_units": 64,
        "num_layers": 2,
        "dropout": 0.2,
    },
    
    # LSTM for PV prediction
    "lstm_pv": {
        "input_features": ["hour", "temperature", "cloud_cover", "prev_pv"],
        "sequence_length": 24,
        "hidden_units": 32,
        "num_layers": 2,
        "dropout": 0.2,
    },
    
    "training": {
        "epochs": 100,
        "batch_size": 32,
        "learning_rate": 0.001,
        "validation_split": 0.2,
    },
}

# ==============================================================================
# DATA PATHS
# ==============================================================================
import os
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets')

DATA_PATHS = {
    "pv_data": "datasets/Plant_1_Generation_Data.csv",
    "ev_data": "datasets/ev_charging_realistic_data.csv",
    "pricing_data": "datasets/electricity_pricing_scheme.csv",
}

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def scale_pv_power(original_power_kw):
    """Scale Plant_1 data to our 200 kW system."""
    return original_power_kw * PV_CONFIG["data_scaling_factor"]

def get_electricity_price(hour, price_type="buy"):
    """Get electricity price for a given hour."""
    pricing = GRID_CONFIG["pricing"]
    
    for period_name, period_data in pricing.items():
        for start, end in period_data["hours"]:
            if start <= hour < end:
                return period_data[price_type]
    
    # Default to medium pricing
    return pricing["medium"][price_type]

def get_bess_soc_limits():
    """Return BESS SOC limits in kWh."""
    capacity = BESS_CONFIG["energy_capacity_kwh"]
    return (
        BESS_CONFIG["soc_min"] * capacity,  # Min SOC in kWh
        BESS_CONFIG["soc_max"] * capacity,  # Max SOC in kWh
    )


if __name__ == "__main__":
    print("=" * 60)
    print("EV CHARGING STATION - SYSTEM CONFIGURATION")
    print("=" * 60)
    
    print("\n📌 PV System:")
    print(f"   Rated Capacity: {PV_CONFIG['rated_capacity_kw']} kWp")
    print(f"   Data Scaling Factor: {PV_CONFIG['data_scaling_factor']}")
    
    print("\n🔋 BESS:")
    print(f"   Energy Capacity: {BESS_CONFIG['energy_capacity_kwh']} kWh")
    print(f"   Power Rating: {BESS_CONFIG['power_rating_kw']} kW")
    print(f"   Usable Capacity: {BESS_CONFIG['usable_capacity_kwh']} kWh")
    print(f"   SOC Range: {BESS_CONFIG['soc_min']*100:.0f}% - {BESS_CONFIG['soc_max']*100:.0f}%")
    
    print("\n⚡ EV Charging Station:")
    print(f"   Total Capacity: {EV_STATION_CONFIG['total_rated_capacity_kw']} kW")
    print(f"   Chargers: {EV_STATION_CONFIG['num_chargers']}")
    
    print("\n🔌 Grid Connection:")
    print(f"   Import/Export Limit: {GRID_CONFIG['import_limit_kw']} kW")
    
    print("\n💰 Pricing (₹/kWh):")
    print(f"   Off-Peak: Buy ₹{GRID_CONFIG['pricing']['off_peak']['buy']}, Sell ₹{GRID_CONFIG['pricing']['off_peak']['sell']}")
    print(f"   Medium:   Buy ₹{GRID_CONFIG['pricing']['medium']['buy']}, Sell ₹{GRID_CONFIG['pricing']['medium']['sell']}")
    print(f"   Peak:     Buy ₹{GRID_CONFIG['pricing']['peak']['buy']}, Sell ₹{GRID_CONFIG['pricing']['peak']['sell']}")
