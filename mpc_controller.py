"""
Model Predictive Control (MPC) for EV Charging Station Energy Management

Based on IEEE Paper methodology:
- State space model for BESS, Grid, PV, and EV demand
- Multi-objective optimization (cost, peak shaving, battery degradation, renewable utilization)
- Receding horizon control with LSTM predictions

Author: EV Charging Station Project
"""

import numpy as np
from scipy.optimize import minimize, LinearConstraint, NonlinearConstraint
import warnings
warnings.filterwarnings('ignore')

from system_config import (
    BESS_CONFIG, GRID_CONFIG, PV_CONFIG, EV_STATION_CONFIG, MPC_CONFIG
)


class StateSpaceModel:
    """
    State Space Model for EV Charging Station
    
    State Vector x(k):
        x = [SOC]  (Battery State of Charge)
        
    Control Input u(k):
        u = [P_bess, P_grid]  (Battery power, Grid power)
        
    Disturbance d(k):
        d = [P_pv, P_ev]  (PV generation, EV demand - from LSTM predictions)
        
    Output y(k):
        y = [SOC, P_grid, Cost]
    """
    
    def __init__(self):
        # Battery parameters
        self.C_bess = BESS_CONFIG["energy_capacity_kwh"]  # 200 kWh
        self.P_bess_max = BESS_CONFIG["power_rating_kw"]  # 100 kW
        self.soc_min = BESS_CONFIG["soc_min"]  # 0.20
        self.soc_max = BESS_CONFIG["soc_max"]  # 0.90
        self.eta_c = BESS_CONFIG["charge_efficiency"]  # 0.95
        self.eta_d = BESS_CONFIG["discharge_efficiency"]  # 0.95
        self.self_discharge = BESS_CONFIG["self_discharge_rate"]  # 0.001 per day
        
        # Grid parameters
        self.P_grid_max = GRID_CONFIG["import_limit_kw"]  # 300 kW
        
        # Time step (hours)
        self.dt = MPC_CONFIG["time_step_hours"]  # 0.25 hours (15 min)
        
    def soc_dynamics(self, soc_k, p_bess):
        """
        SOC update equation:
        SOC(k+1) = SOC(k) + [eta_c * P_charge - P_discharge/eta_d] * dt / C_bess
        
        Convention: P_bess > 0 means CHARGING, P_bess < 0 means DISCHARGING
        """
        # Charging power (positive P_bess)
        p_charge = max(0, p_bess)
        # Discharging power (negative P_bess)
        p_discharge = max(0, -p_bess)
        
        # SOC change
        delta_soc_charge = (self.eta_c * p_charge * self.dt) / self.C_bess
        delta_soc_discharge = (p_discharge / self.eta_d * self.dt) / self.C_bess
        
        # Self-discharge (per 15-min interval)
        delta_soc_self = self.self_discharge * self.dt / 24
        
        # New SOC
        soc_new = soc_k + delta_soc_charge - delta_soc_discharge - delta_soc_self
        
        return soc_new
    
    def power_balance(self, p_pv, p_ev, p_bess, p_grid):
        """
        Power balance equation:
        P_pv + P_grid + P_bess_discharge = P_ev + P_bess_charge
        
        Rearranged: P_grid = P_ev + P_bess - P_pv
        where P_bess > 0 is charging (consuming), P_bess < 0 is discharging (supplying)
        """
        return p_ev + p_bess - p_pv
    
    def get_required_grid_power(self, p_pv, p_ev, p_bess):
        """Calculate required grid power to satisfy power balance"""
        return self.power_balance(p_pv, p_ev, p_bess, 0)


class MPCController:
    """
    Model Predictive Controller for EV Charging Station
    
    Objective: Minimize weighted sum of:
        1. Electricity cost
        2. Peak demand
        3. Battery degradation
        4. Renewable underutilization
    """
    
    def __init__(self):
        self.model = StateSpaceModel()
        
        # MPC parameters
        self.Np = MPC_CONFIG["prediction_horizon"]  # 24 steps (6 hours)
        self.Nc = MPC_CONFIG["control_horizon"]  # 6 steps (1.5 hours)
        self.dt = MPC_CONFIG["time_step_hours"]  # 0.25 hours
        
        # Weights for multi-objective optimization
        self.w_cost = MPC_CONFIG["weights"]["cost_minimization"]  # 0.4
        self.w_peak = MPC_CONFIG["weights"]["peak_shaving"]  # 0.3
        self.w_degrad = MPC_CONFIG["weights"]["battery_degradation"]  # 0.2
        self.w_renewable = MPC_CONFIG["weights"]["renewable_utilization"]  # 0.1
        
        # Constraints
        self.P_bess_max = BESS_CONFIG["power_rating_kw"]
        self.P_grid_max = GRID_CONFIG["import_limit_kw"]
        self.soc_min = BESS_CONFIG["soc_min"]
        self.soc_max = BESS_CONFIG["soc_max"]
        
        # Pricing
        self.pricing = GRID_CONFIG["pricing"]

        # Warm-start buffer for faster repeated optimization
        self._u_prev = np.zeros(self.Nc)
        
    def get_electricity_price(self, hour, price_type="buy"):
        """Get electricity price for a given hour"""
        for period_name, period_data in self.pricing.items():
            for start, end in period_data["hours"]:
                if start <= hour < end:
                    return period_data[price_type]
        return self.pricing["medium"][price_type]  # Default
    
    def cost_function(self, u_flat, soc_init, p_pv_pred, p_ev_pred, hour_start):
        """
        Multi-objective cost function for MPC optimization
        
        Args:
            u_flat: Flattened control inputs [P_bess_0, P_bess_1, ..., P_bess_Nc-1]
            soc_init: Initial SOC
            p_pv_pred: Predicted PV generation for Np steps
            p_ev_pred: Predicted EV demand for Np steps
            hour_start: Starting hour for price calculation
        
        Returns:
            Total weighted cost
        """
        # Reshape control inputs
        P_bess = np.array(u_flat[:self.Nc])
        
        # Extend control inputs beyond control horizon (hold last value)
        P_bess_full = np.zeros(self.Np)
        P_bess_full[:self.Nc] = P_bess
        P_bess_full[self.Nc:] = P_bess[-1]
        
        # Initialize costs
        cost_elec = 0.0
        cost_peak = 0.0
        cost_degrad = 0.0
        cost_renewable = 0.0
        
        # Simulate over prediction horizon
        soc = soc_init
        
        for k in range(self.Np):
            p_bess = P_bess_full[k]
            p_pv = p_pv_pred[k]
            p_ev = p_ev_pred[k]
            
            # Calculate required grid power (power balance)
            p_grid = self.model.get_required_grid_power(p_pv, p_ev, p_bess)
            
            # Current hour
            hour = (hour_start + k * self.dt) % 24
            
            # 1. Electricity Cost
            if p_grid > 0:  # Importing from grid
                price = self.get_electricity_price(hour, "buy")
                cost_elec += price * p_grid * self.dt
            else:  # Exporting to grid
                price = self.get_electricity_price(hour, "sell")
                cost_elec -= price * abs(p_grid) * self.dt  # Negative cost (revenue)
            
            # 2. Peak Demand Penalty (soft constraint)
            if p_grid > self.P_grid_max:
                cost_peak += 100 * (p_grid - self.P_grid_max) ** 2
            
            # 3. Battery Degradation Cost
            cost_degrad += (abs(p_bess) / self.P_bess_max) ** 2
            
            # 4. Renewable Underutilization
            if p_pv > p_ev + max(0, p_bess):  # PV not fully utilized
                unused_pv = p_pv - p_ev - max(0, p_bess)
                cost_renewable += unused_pv ** 2
            
            # Update SOC
            soc = self.model.soc_dynamics(soc, p_bess)
            
            # SOC constraint violation penalty
            if soc < self.soc_min:
                cost_elec += 1000 * (self.soc_min - soc) ** 2
            elif soc > self.soc_max:
                cost_elec += 1000 * (soc - self.soc_max) ** 2
        
        # Weighted total cost
        total_cost = (
            self.w_cost * cost_elec +
            self.w_peak * cost_peak +
            self.w_degrad * cost_degrad +
            self.w_renewable * cost_renewable
        )
        
        return total_cost
    
    def soc_constraint_func(self, u_flat, soc_init, p_pv_pred, p_ev_pred):
        """
        Calculate SOC trajectory for constraint checking
        Returns: Array of SOC values over prediction horizon
        """
        P_bess = np.array(u_flat[:self.Nc])
        P_bess_full = np.zeros(self.Np)
        P_bess_full[:self.Nc] = P_bess
        P_bess_full[self.Nc:] = P_bess[-1]
        
        soc_trajectory = np.zeros(self.Np + 1)
        soc_trajectory[0] = soc_init
        
        for k in range(self.Np):
            soc_trajectory[k + 1] = self.model.soc_dynamics(
                soc_trajectory[k], P_bess_full[k]
            )
        
        return soc_trajectory[1:]  # Exclude initial SOC
    
    def optimize(self, soc_init, p_pv_pred, p_ev_pred, hour_start):
        """
        Solve MPC optimization problem
        
        Args:
            soc_init: Current battery SOC
            p_pv_pred: Predicted PV generation (Np values)
            p_ev_pred: Predicted EV demand (Np values)
            hour_start: Current hour
            
        Returns:
            dict with optimal control inputs and predicted trajectory
        """
        # Initial guess: warm-start from previous solution (shifted)
        if getattr(self, '_u_prev', None) is None or len(self._u_prev) != self.Nc:
            u0 = np.zeros(self.Nc)
        else:
            u0 = np.r_[self._u_prev[1:], self._u_prev[-1]]
        
        # Bounds for battery power
        bounds = [(-self.P_bess_max, self.P_bess_max)] * self.Nc
        
        # Objective function wrapper
        def objective(u):
            return self.cost_function(u, soc_init, p_pv_pred, p_ev_pred, hour_start)
        
        # SOC constraints (inequality: soc_min <= SOC <= soc_max)
        def soc_lower_constraint(u):
            soc_traj = self.soc_constraint_func(u, soc_init, p_pv_pred, p_ev_pred)
            return soc_traj - self.soc_min  # Should be >= 0
        
        def soc_upper_constraint(u):
            soc_traj = self.soc_constraint_func(u, soc_init, p_pv_pred, p_ev_pred)
            return self.soc_max - soc_traj  # Should be >= 0
        
        # Define constraints
        constraints = [
            {'type': 'ineq', 'fun': soc_lower_constraint},
            {'type': 'ineq', 'fun': soc_upper_constraint}
        ]
        
        # Solve optimization
        result = minimize(
            objective,
            u0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 200, 'ftol': 1e-6}
        )
        
        # Extract optimal solution
        P_bess_opt = result.x
        self._u_prev = P_bess_opt.copy()
        
        # Calculate optimal trajectories
        P_bess_full = np.zeros(self.Np)
        P_bess_full[:self.Nc] = P_bess_opt
        P_bess_full[self.Nc:] = P_bess_opt[-1]
        
        # Calculate grid power and SOC trajectories
        P_grid_opt = np.zeros(self.Np)
        SOC_opt = np.zeros(self.Np + 1)
        SOC_opt[0] = soc_init
        
        for k in range(self.Np):
            P_grid_opt[k] = self.model.get_required_grid_power(
                p_pv_pred[k], p_ev_pred[k], P_bess_full[k]
            )
            SOC_opt[k + 1] = self.model.soc_dynamics(SOC_opt[k], P_bess_full[k])
        
        # Calculate cost breakdown
        cost_elec = 0
        for k in range(self.Np):
            hour = (hour_start + k * self.dt) % 24
            if P_grid_opt[k] > 0:
                cost_elec += self.get_electricity_price(hour, "buy") * P_grid_opt[k] * self.dt
            else:
                cost_elec -= self.get_electricity_price(hour, "sell") * abs(P_grid_opt[k]) * self.dt
        
        return {
            'P_bess_opt': P_bess_full,
            'P_grid_opt': P_grid_opt,
            'SOC_opt': SOC_opt[1:],
            'cost': result.fun,
            'electricity_cost': cost_elec,
            'success': result.success,
            'message': result.message
        }
    
    def step(self, soc_current, p_pv_pred, p_ev_pred, hour_current):
        """
        Execute one MPC step (receding horizon)
        
        Returns the first optimal control action to apply
        """
        result = self.optimize(soc_current, p_pv_pred, p_ev_pred, hour_current)
        
        # Return first control action and predicted values
        return {
            'P_bess': result['P_bess_opt'][0],
            'P_grid': result['P_grid_opt'][0],
            'SOC_next': result['SOC_opt'][0],
            'full_result': result
        }


class EnergyManagementSystem:
    """Energy Management System integrating prediction + MPC dispatch."""

    def __init__(self, pv_model=None, ev_model=None, pv_pred_series=None, ev_pred_series=None):
        self.mpc = MPCController()
        self.model = StateSpaceModel()

        # Optional trained models (not used directly unless you add online inference)
        self.pv_model = pv_model
        self.ev_model = ev_model

        # Optional precomputed prediction series aligned to simulation timesteps.
        # If provided, predict_* will slice from these series (introduces realistic fluctuations).
        self.pv_pred_series = pv_pred_series
        self.ev_pred_series = ev_pred_series
        
        # System state
        self.soc = BESS_CONFIG["initial_soc"]  # 0.5
        self.time_step = 0
        
        # History for logging
        # Keep this "flat" (lists of scalars) so it can be exported easily to CSV.
        self.history = {
            'time': [],
            'hour': [],
            'soc_prev': [],
            'soc': [],
            'p_bess': [],
            'p_grid': [],
            'p_grid_plan': [],
            'soc_plan_next': [],
            'p_pv': [],
            'p_ev': [],
            'pv_pred_next': [],
            'ev_pred_next': [],
            'pv_pred_mean': [],
            'ev_pred_mean': [],
            'pv_used_kw': [],
            'pv_spill_kw': [],
            'price_buy': [],
            'price_sell': [],
            'price_applied': [],
            'strategy_tag': [],
            'mpc_success': [],
            'mpc_message': [],
            'cost': [],
        }
    
    def predict_pv(self, current_data, horizon=24):
        """Return PV predictions for the next `horizon` steps.

        If `pv_pred_series` is provided, slice from it; otherwise fall back to a simple model.
        """
        if self.pv_pred_series is not None:
            start = self.time_step
            end = start + horizon
            series = np.asarray(self.pv_pred_series, dtype=float)
            if start >= len(series):
                return np.full(horizon, series[-1] if len(series) else 0.0, dtype=float)
            chunk = series[start:min(end, len(series))]
            if len(chunk) < horizon:
                pad_val = float(chunk[-1]) if len(chunk) else float(series[-1])
                chunk = np.r_[chunk, np.full(horizon - len(chunk), pad_val)]
            return chunk

        # Simple sinusoidal fallback
        hours = np.arange(horizon) * self.mpc.dt + (self.time_step * self.mpc.dt) % 24
        predictions = np.maximum(0, 150 * np.sin(np.pi * (hours - 6) / 12))
        predictions = np.where((hours >= 6) & (hours <= 18), predictions, 0)
        return predictions
    
    def predict_ev(self, current_data, horizon=24):
        """Return EV demand predictions for the next `horizon` steps.

        If `ev_pred_series` is provided, slice from it; otherwise fall back to a simple model.
        """
        if self.ev_pred_series is not None:
            start = self.time_step
            end = start + horizon
            series = np.asarray(self.ev_pred_series, dtype=float)
            if start >= len(series):
                return np.full(horizon, series[-1] if len(series) else 0.0, dtype=float)
            chunk = series[start:min(end, len(series))]
            if len(chunk) < horizon:
                pad_val = float(chunk[-1]) if len(chunk) else float(series[-1])
                chunk = np.r_[chunk, np.full(horizon - len(chunk), pad_val)]
            return chunk

        # Simple fallback
        hours = np.arange(horizon) * self.mpc.dt + (self.time_step * self.mpc.dt) % 24
        base = 200
        morning_peak = 150 * np.exp(-((hours - 8) ** 2) / 8)
        evening_peak = 200 * np.exp(-((hours - 18) ** 2) / 8)
        return base + morning_peak + evening_peak
    
    def simulate_step(self, p_pv_actual, p_ev_actual):
        """Simulate one 15-minute step using actual PV/EV values."""
        # Current hour
        hour = (self.time_step * self.mpc.dt) % 24
        soc_before = self.soc

        # Get predictions for MPC (horizon aligned to controller Np)
        p_pv_pred = self.predict_pv(None, horizon=self.mpc.Np)
        p_ev_pred = self.predict_ev(None, horizon=self.mpc.Np)

        pv_pred_next = float(p_pv_pred[1]) if len(p_pv_pred) > 1 else np.nan
        ev_pred_next = float(p_ev_pred[1]) if len(p_ev_pred) > 1 else np.nan

        # Replace first prediction with actual so the optimizer is anchored to reality at k=0
        p_pv_pred[0] = p_pv_actual
        p_ev_pred[0] = p_ev_actual

        # Run MPC
        mpc_step = self.mpc.step(self.soc, p_pv_pred, p_ev_pred, hour)
        full = mpc_step.get('full_result', {})

        # Apply control action
        p_bess = float(mpc_step['P_bess'])
        p_grid = float(self.model.get_required_grid_power(p_pv_actual, p_ev_actual, p_bess))

        # Update SOC
        self.soc = float(self.model.soc_dynamics(self.soc, p_bess))

        # Prices
        price_buy = float(self.mpc.get_electricity_price(hour, "buy"))
        price_sell = float(self.mpc.get_electricity_price(hour, "sell"))

        # Cost
        if p_grid > 0:
            price_applied = price_buy
            cost = price_buy * p_grid * self.mpc.dt
        else:
            price_applied = price_sell
            cost = -price_sell * abs(p_grid) * self.mpc.dt

        # Simple PV accounting (for interpretation)
        pv_used_kw = min(p_pv_actual, p_ev_actual + max(0.0, p_bess))
        pv_spill_kw = max(0.0, p_pv_actual - pv_used_kw)

        # Heuristic strategy label for explainability
        if p_bess > 1.0:
            if 0 <= hour < 5:
                strategy_tag = 'charge_offpeak'
            elif p_pv_actual > p_ev_actual:
                strategy_tag = 'charge_pv_surplus'
            else:
                strategy_tag = 'charge'
        elif p_bess < -1.0:
            if (7 <= hour < 9) or (16 <= hour < 21):
                strategy_tag = 'discharge_peak'
            else:
                strategy_tag = 'discharge'
        else:
            strategy_tag = 'idle_export' if p_grid < 0 else 'idle'

        # Log history
        self.history['time'].append(self.time_step)
        self.history['hour'].append(hour)
        self.history['soc_prev'].append(soc_before)
        self.history['soc'].append(self.soc)
        self.history['p_bess'].append(p_bess)
        self.history['p_grid'].append(p_grid)
        self.history['p_grid_plan'].append(float(mpc_step.get('P_grid', np.nan)))
        self.history['soc_plan_next'].append(float(mpc_step.get('SOC_next', np.nan)))
        self.history['p_pv'].append(float(p_pv_actual))
        self.history['p_ev'].append(float(p_ev_actual))
        self.history['pv_pred_next'].append(pv_pred_next)
        self.history['ev_pred_next'].append(ev_pred_next)
        self.history['pv_pred_mean'].append(float(np.mean(p_pv_pred)))
        self.history['ev_pred_mean'].append(float(np.mean(p_ev_pred)))
        self.history['pv_used_kw'].append(float(pv_used_kw))
        self.history['pv_spill_kw'].append(float(pv_spill_kw))
        self.history['price_buy'].append(price_buy)
        self.history['price_sell'].append(price_sell)
        self.history['price_applied'].append(price_applied)
        self.history['strategy_tag'].append(strategy_tag)
        self.history['mpc_success'].append(bool(full.get('success', False)))
        self.history['mpc_message'].append(str(full.get('message', '')))
        self.history['cost'].append(float(cost))

        # Increment time
        self.time_step += 1

        return {
            'soc': self.soc,
            'p_bess': p_bess,
            'p_grid': p_grid,
            'cost': cost,
            'hour': hour,
            'strategy_tag': strategy_tag,
            'mpc_success': bool(full.get('success', False)),
        }
    
    def run_simulation(self, p_pv_series, p_ev_series):
        """
        Run complete simulation over given data series
        
        Args:
            p_pv_series: Array of actual PV generation values
            p_ev_series: Array of actual EV demand values
        """
        n_steps = min(len(p_pv_series), len(p_ev_series))
        
        print(f"Running MPC simulation for {n_steps} steps...")
        print(f"Initial SOC: {self.soc * 100:.1f}%")
        
        for i in range(n_steps):
            result = self.simulate_step(p_pv_series[i], p_ev_series[i])
            
            if (i + 1) % 96 == 0:  # Every day
                day = (i + 1) // 96
                total_cost = sum(self.history['cost'][-96:])
                avg_soc = np.mean(self.history['soc'][-96:])
                print(f"  Day {day}: Cost=Rs.{total_cost:.2f}, Avg SOC={avg_soc*100:.1f}%")
        
        total_cost = sum(self.history['cost'])
        print(f"\nSimulation complete!")
        print(f"Total cost: Rs.{total_cost:.2f}")
        print(f"Final SOC: {self.soc * 100:.1f}%")
        
        return self.history
    
    def get_summary(self):
        """Get summary statistics of simulation"""
        if not self.history['time']:
            return None
        
        return {
            'total_cost': sum(self.history['cost']),
            'avg_soc': np.mean(self.history['soc']),
            'min_soc': min(self.history['soc']),
            'max_soc': max(self.history['soc']),
            'total_grid_import': sum(max(0, p) for p in self.history['p_grid']) * 0.25,
            'total_grid_export': sum(max(0, -p) for p in self.history['p_grid']) * 0.25,
            'total_pv_generation': sum(self.history['p_pv']) * 0.25,
            'total_ev_consumption': sum(self.history['p_ev']) * 0.25,
            'n_steps': len(self.history['time'])
        }


def test_mpc():
    """Test MPC controller with simple data"""
    print("=" * 60)
    print("MPC CONTROLLER TEST")
    print("=" * 60)
    
    # Initialize
    ems = EnergyManagementSystem()
    
    # Generate test data (1 day = 96 steps)
    n_steps = 96
    hours = np.arange(n_steps) * 0.25
    
    # PV: Solar curve
    p_pv = np.maximum(0, 150 * np.sin(np.pi * (hours - 6) / 12))
    p_pv = np.where((hours >= 6) & (hours <= 18), p_pv, 0)
    
    # EV demand: Morning and evening peaks
    base = 200
    morning_peak = 150 * np.exp(-((hours - 8) ** 2) / 8)
    evening_peak = 200 * np.exp(-((hours - 18) ** 2) / 8)
    p_ev = base + morning_peak + evening_peak + np.random.normal(0, 20, n_steps)
    p_ev = np.maximum(0, p_ev)
    
    print(f"\nTest data generated:")
    print(f"  PV range: {p_pv.min():.1f} - {p_pv.max():.1f} kW")
    print(f"  EV range: {p_ev.min():.1f} - {p_ev.max():.1f} kW")
    
    # Run simulation
    history = ems.run_simulation(p_pv, p_ev)
    
    # Summary
    summary = ems.get_summary()
    print(f"\nSummary:")
    print(f"  Total Cost: Rs.{summary['total_cost']:.2f}")
    print(f"  Grid Import: {summary['total_grid_import']:.1f} kWh")
    print(f"  Grid Export: {summary['total_grid_export']:.1f} kWh")
    print(f"  PV Generated: {summary['total_pv_generation']:.1f} kWh")
    print(f"  EV Consumed: {summary['total_ev_consumption']:.1f} kWh")
    print(f"  SOC Range: {summary['min_soc']*100:.1f}% - {summary['max_soc']*100:.1f}%")
    
    return ems, history


if __name__ == "__main__":
    ems, history = test_mpc()
