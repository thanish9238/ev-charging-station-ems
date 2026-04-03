"""
================================================================================
STATE SPACE MODEL AND MPC FORMULATION
EV Charging Station Energy Management System
================================================================================

Based on IEEE Paper: "Energy Management System for Electric Vehicle Charging 
Station using Deep Learning and Model Predictive Control"

This document describes the mathematical formulation of the state space model
and Model Predictive Control (MPC) used in this project.

================================================================================
1. SYSTEM OVERVIEW
================================================================================

The system consists of:
- PV Generation System (P_pv): 200 kWp rated capacity
- Battery Energy Storage System (P_bess): 500 kWh / 250 kW
- EV Charging Station (P_ev): 200 kW scaled demand
- Grid Connection (P_grid): Bidirectional power exchange

================================================================================
2. STATE SPACE MODEL FORMULATION
================================================================================

2.1 STATE VARIABLES
-------------------
The state vector x(k) at time step k:

    x(k) = [SOC(k)]

where SOC is the Battery State of Charge (0 to 1, or 0% to 100%)

2.2 CONTROL INPUTS
------------------
The control input vector u(k):

    u(k) = [P_bess(k)]

where:
    P_bess > 0 : Battery CHARGING (consuming power)
    P_bess < 0 : Battery DISCHARGING (supplying power)

2.3 DISTURBANCES (PREDICTIONS FROM LSTM)
-----------------------------------------
The disturbance vector d(k):

    d(k) = [P_pv(k), P_ev(k)]

where:
    P_pv  : PV generation power (predicted by LSTM)
    P_ev  : EV demand power (predicted by LSTM)

2.4 OUTPUTS
-----------
The output vector y(k):

    y(k) = [SOC(k), P_grid(k), Cost(k)]


================================================================================
3. DYNAMIC EQUATIONS
================================================================================

3.1 SOC DYNAMICS EQUATION
-------------------------
The battery state of charge evolves according to:

    SOC(k+1) = SOC(k) + [η_c × P_charge - P_discharge/η_d] × Δt / C_bess - δ_sd

where:
    - SOC(k)      : State of charge at time k (fraction, 0-1)
    - η_c         : Charging efficiency (0.95)
    - η_d         : Discharging efficiency (0.95)
    - P_charge    : max(0, P_bess) - charging power when P_bess > 0
    - P_discharge : max(0, -P_bess) - discharging power when P_bess < 0
    - Δt          : Time step (0.25 hours = 15 minutes)
    - C_bess      : Battery capacity (500 kWh)
    - δ_sd        : Self-discharge loss per interval (0.001 × Δt/24)

Expanded form:
    
    If P_bess ≥ 0 (charging):
        SOC(k+1) = SOC(k) + (η_c × P_bess × Δt) / C_bess - δ_sd
    
    If P_bess < 0 (discharging):
        SOC(k+1) = SOC(k) - (|P_bess| × Δt) / (η_d × C_bess) - δ_sd


3.2 POWER BALANCE EQUATION
--------------------------
At every time step, power must balance:

    P_pv + P_grid + P_bess_discharge = P_ev + P_bess_charge + P_losses

Simplified (losses included in efficiency):

    P_grid = P_ev + P_bess - P_pv

where:
    P_grid > 0 : Importing from grid (buying)
    P_grid < 0 : Exporting to grid (selling)

This equation ensures that all EV demand is met by the combination of:
- PV generation (P_pv)
- Grid power (P_grid)
- Battery discharge (when P_bess < 0)


================================================================================
4. MPC OPTIMIZATION FORMULATION
================================================================================

4.1 OBJECTIVE FUNCTION
----------------------
Minimize a weighted sum of multiple objectives:

    J = w_cost × J_cost + w_peak × J_peak + w_deg × J_deg + w_ren × J_ren

where:
    w_cost = 0.6  (electricity cost weight)
    w_peak = 0.2  (peak shaving weight)
    w_deg  = 0.1  (battery degradation weight)
    w_ren  = 0.1  (renewable utilization weight)


4.2 COST COMPONENTS
-------------------

a) ELECTRICITY COST (J_cost):
   
   J_cost = Σ(k=0 to Np-1) [ π_buy(k) × max(0, P_grid(k)) 
                           - π_sell(k) × max(0, -P_grid(k)) ] × Δt

   Pricing structure (Rs./kWh):
   - Off-peak (00:00-05:00): Buy = 4, Sell = 3
   - Medium (05:00-07:00, 09:00-16:00, 21:00-24:00): Buy = 6, Sell = 5
   - Peak (07:00-09:00, 16:00-21:00): Buy = 8, Sell = 7


b) PEAK DEMAND PENALTY (J_peak):

   J_peak = Σ(k=0 to Np-1) 100 × max(0, P_grid(k) - P_grid_max)²

   Penalizes grid import exceeding the limit (soft constraint)


c) BATTERY DEGRADATION (J_deg):

   J_deg = Σ(k=0 to Np-1) (|P_bess(k)| / P_bess_max)²

   Penalizes high charge/discharge rates that accelerate aging


d) RENEWABLE UNDERUTILIZATION (J_ren):

   J_ren = Σ(k=0 to Np-1) [max(0, P_pv(k) - P_ev(k) - max(0, P_bess(k)))]²

   Penalizes curtailment of available PV generation


4.3 CONSTRAINTS
---------------

a) Battery Power Limits:
   -P_bess_max ≤ P_bess(k) ≤ P_bess_max    ∀k ∈ [0, Nc-1]
   
   where P_bess_max = 250 kW

b) SOC Limits:
   SOC_min ≤ SOC(k) ≤ SOC_max    ∀k ∈ [0, Np]
   
   where SOC_min = 0.20 (20%), SOC_max = 0.90 (90%)

c) Grid Power Limits (soft constraint via penalty):
   -P_grid_export_max ≤ P_grid(k) ≤ P_grid_import_max
   
   where P_grid_import_max = 400 kW, P_grid_export_max = 300 kW


4.4 MPC PARAMETERS
------------------
- Prediction Horizon (Np): 24 steps (6 hours)
- Control Horizon (Nc): 8 steps (2 hours)
- Time Step (Δt): 15 minutes (0.25 hours)
- Sampling Period: 15 minutes


================================================================================
5. OPTIMIZATION ALGORITHM
================================================================================

5.1 SOLVER
----------
The optimization problem is solved using Sequential Least Squares Programming
(SLSQP) from scipy.optimize.minimize.

Algorithm: minimize J(u) subject to constraints
           where u = [P_bess(0), P_bess(1), ..., P_bess(Nc-1)]


5.2 RECEDING HORIZON CONTROL
----------------------------
At each time step k:
1. Get current state SOC(k)
2. Get LSTM predictions for P_pv(k:k+Np) and P_ev(k:k+Np)
3. Solve MPC optimization → optimal u* = [P_bess*(0), ..., P_bess*(Nc-1)]
4. Apply only first control action: P_bess(k) = P_bess*(0)
5. Measure new state SOC(k+1)
6. Repeat from step 1


================================================================================
6. DISCRETE-TIME STATE SPACE REPRESENTATION
================================================================================

The system can be written in standard state space form:

    x(k+1) = A × x(k) + B × u(k) + E × d(k)
    y(k)   = C × x(k) + D × u(k) + F × d(k)

where for our simplified model:

    A = [1 - δ_sd × Δt/24]                 (state transition)
    
    B = [η_c × Δt / C_bess]    if charging
      = [-Δt / (η_d × C_bess)] if discharging
    
    E = [0, 0]                             (disturbances don't directly affect SOC)
    
    C = [1]                                (SOC is output)
    
    D, F define the grid power and cost outputs


For the linearized charging case:
    
    x(k+1) = [1] × x(k) + [η_c × Δt / C_bess] × u(k)
           = [1] × SOC(k) + [0.95 × 0.25 / 500] × P_bess(k)
           = SOC(k) + 0.000475 × P_bess(k)

For 100 kW charging:
    ΔSOC = 0.000475 × 100 = 0.0475 = 4.75% per 15-min interval


================================================================================
7. NUMERICAL VALUES
================================================================================

System Parameters:
    C_bess      = 500 kWh     (Battery capacity)
    P_bess_max  = 250 kW      (Max battery power)
    η_c         = 0.95        (Charging efficiency)
    η_d         = 0.95        (Discharging efficiency)
    SOC_min     = 0.20        (20% minimum SOC)
    SOC_max     = 0.90        (90% maximum SOC)
    Δt          = 0.25 h      (15 minutes)
    
MPC Parameters:
    Np          = 24          (6-hour prediction horizon)
    Nc          = 8           (2-hour control horizon)
    w_cost      = 0.6         (Cost weight)
    w_peak      = 0.2         (Peak shaving weight)
    w_deg       = 0.1         (Degradation weight)
    w_ren       = 0.1         (Renewable weight)


================================================================================
8. RESULTS SUMMARY
================================================================================

7-Day Simulation Results:
    
    Without MPC (Baseline):
        Total Cost: Rs. 110,138
        Grid Import: 19,895 kWh
        Grid Export: 1,458 kWh
    
    With MPC:
        Total Cost: Rs. 101,911
        Grid Import: 20,707 kWh
        Grid Export: 1,932 kWh
    
    Savings: Rs. 8,226 (7.5%)
    Annual Projected Savings: ~Rs. 4.3 lakhs


================================================================================
"""

# Mathematical functions implementing the equations above

import numpy as np
from system_config import BESS_CONFIG, GRID_CONFIG, MPC_CONFIG


def soc_dynamics(soc_k: float, p_bess: float) -> float:
    """
    Equation 3.1: SOC Dynamics
    
    SOC(k+1) = SOC(k) + [η_c × P_charge - P_discharge/η_d] × Δt / C_bess - δ_sd
    
    Args:
        soc_k: Current state of charge (0-1)
        p_bess: Battery power (kW), positive=charging, negative=discharging
    
    Returns:
        New state of charge (0-1)
    """
    # Parameters
    C_bess = BESS_CONFIG["energy_capacity_kwh"]  # 500 kWh
    eta_c = BESS_CONFIG["charge_efficiency"]      # 0.95
    eta_d = BESS_CONFIG["discharge_efficiency"]   # 0.95
    delta_sd = BESS_CONFIG["self_discharge_rate"] # 0.001 per day
    dt = MPC_CONFIG["time_step_hours"]            # 0.25 hours
    
    # Separate charging and discharging
    p_charge = max(0, p_bess)
    p_discharge = max(0, -p_bess)
    
    # SOC change from charging
    delta_soc_charge = (eta_c * p_charge * dt) / C_bess
    
    # SOC change from discharging  
    delta_soc_discharge = (p_discharge / eta_d * dt) / C_bess
    
    # Self-discharge per interval
    delta_soc_self = delta_sd * dt / 24
    
    # New SOC
    soc_new = soc_k + delta_soc_charge - delta_soc_discharge - delta_soc_self
    
    return np.clip(soc_new, 0, 1)


def power_balance(p_pv: float, p_ev: float, p_bess: float) -> float:
    """
    Equation 3.2: Power Balance
    
    P_grid = P_ev + P_bess - P_pv
    
    Args:
        p_pv: PV generation (kW)
        p_ev: EV demand (kW)
        p_bess: Battery power (kW), positive=charging, negative=discharging
    
    Returns:
        Grid power (kW), positive=import, negative=export
    """
    return p_ev + p_bess - p_pv


def electricity_cost(p_grid: float, hour: float, dt: float = 0.25) -> float:
    """
    Equation 4.2a: Electricity Cost
    
    Cost = π_buy × max(0, P_grid) × Δt - π_sell × max(0, -P_grid) × Δt
    
    Args:
        p_grid: Grid power (kW)
        hour: Hour of day (0-24)
        dt: Time step (hours)
    
    Returns:
        Cost (Rs.), negative means revenue from export
    """
    # Get price based on time
    if 0 <= hour < 5:
        price_buy, price_sell = 4, 3  # Off-peak
    elif 7 <= hour < 9 or 16 <= hour < 21:
        price_buy, price_sell = 8, 7  # Peak
    else:
        price_buy, price_sell = 6, 5  # Medium
    
    if p_grid > 0:  # Importing
        return price_buy * p_grid * dt
    else:  # Exporting
        return -price_sell * abs(p_grid) * dt


def mpc_objective(u: np.ndarray, soc_init: float, 
                  p_pv_pred: np.ndarray, p_ev_pred: np.ndarray,
                  hour_start: float) -> float:
    """
    Equation 4.1: MPC Objective Function
    
    J = w_cost × J_cost + w_peak × J_peak + w_deg × J_deg + w_ren × J_ren
    
    Args:
        u: Control inputs [P_bess(0), P_bess(1), ..., P_bess(Nc-1)]
        soc_init: Initial SOC
        p_pv_pred: Predicted PV over horizon
        p_ev_pred: Predicted EV over horizon
        hour_start: Starting hour
    
    Returns:
        Total weighted cost
    """
    # Weights
    w_cost = MPC_CONFIG["weights"]["cost_minimization"]       # 0.6
    w_peak = MPC_CONFIG["weights"]["peak_shaving"]            # 0.2
    w_deg = MPC_CONFIG["weights"]["battery_degradation"]      # 0.1
    w_ren = MPC_CONFIG["weights"]["renewable_utilization"]    # 0.1
    
    Np = MPC_CONFIG["prediction_horizon"]  # 24
    Nc = MPC_CONFIG["control_horizon"]     # 8
    dt = MPC_CONFIG["time_step_hours"]     # 0.25
    
    P_bess_max = BESS_CONFIG["power_rating_kw"]  # 250 kW
    P_grid_max = GRID_CONFIG["import_limit_kw"]  # 400 kW
    soc_min = BESS_CONFIG["soc_min"]  # 0.20
    soc_max = BESS_CONFIG["soc_max"]  # 0.90
    
    # Extend control beyond Nc (hold last value)
    P_bess = np.zeros(Np)
    P_bess[:Nc] = u
    P_bess[Nc:] = u[-1]
    
    # Initialize costs
    J_cost = 0.0
    J_peak = 0.0
    J_deg = 0.0
    J_ren = 0.0
    
    soc = soc_init
    
    for k in range(Np):
        p_bess = P_bess[k]
        p_pv = p_pv_pred[k]
        p_ev = p_ev_pred[k]
        hour = (hour_start + k * dt) % 24
        
        # Grid power from power balance
        p_grid = power_balance(p_pv, p_ev, p_bess)
        
        # J_cost: Electricity cost
        J_cost += electricity_cost(p_grid, hour, dt)
        
        # J_peak: Peak demand penalty
        if p_grid > P_grid_max:
            J_peak += 100 * (p_grid - P_grid_max) ** 2
        
        # J_deg: Battery degradation
        J_deg += (abs(p_bess) / P_bess_max) ** 2
        
        # J_ren: Renewable underutilization
        unused_pv = max(0, p_pv - p_ev - max(0, p_bess))
        J_ren += unused_pv ** 2
        
        # Update SOC
        soc = soc_dynamics(soc, p_bess)
        
        # SOC violation penalty
        if soc < soc_min:
            J_cost += 1000 * (soc_min - soc) ** 2
        elif soc > soc_max:
            J_cost += 1000 * (soc - soc_max) ** 2
    
    # Weighted total
    J_total = w_cost * J_cost + w_peak * J_peak + w_deg * J_deg + w_ren * J_ren
    
    return J_total


if __name__ == "__main__":
    # Example calculations
    print("=" * 60)
    print("STATE SPACE MODEL VERIFICATION")
    print("=" * 60)
    
    # Test SOC dynamics
    print("\n1. SOC Dynamics Test:")
    soc = 0.5  # 50% initial
    p_bess = 100  # 100 kW charging
    soc_new = soc_dynamics(soc, p_bess)
    print(f"   Initial SOC: {soc*100:.1f}%")
    print(f"   Battery Power: {p_bess} kW (charging)")
    print(f"   New SOC: {soc_new*100:.2f}%")
    print(f"   ΔSOC: {(soc_new-soc)*100:.2f}%")
    
    # Test power balance
    print("\n2. Power Balance Test:")
    p_pv = 150  # 150 kW PV
    p_ev = 200  # 200 kW EV demand
    p_bess = -50  # 50 kW discharging
    p_grid = power_balance(p_pv, p_ev, p_bess)
    print(f"   P_pv = {p_pv} kW")
    print(f"   P_ev = {p_ev} kW")
    print(f"   P_bess = {p_bess} kW (discharging)")
    print(f"   P_grid = {p_grid} kW (import)")
    print(f"   Check: {p_pv} + {p_grid} + {-p_bess} = {p_pv + p_grid - p_bess} = {p_ev} = P_ev ✓")
    
    # Test electricity cost
    print("\n3. Electricity Cost Test:")
    for hour in [2, 8, 12, 18]:
        cost = electricity_cost(100, hour, 0.25)  # 100 kW for 15 min
        period = "Off-peak" if hour < 5 else "Peak" if (7<=hour<9 or 16<=hour<21) else "Medium"
        print(f"   Hour {hour:02d} ({period}): Rs.{cost:.2f} for 100 kW × 0.25h")
