import pandas as pd
import numpy as np
from datetime import datetime

datasets_dir = r'c:\Users\bablu\OneDrive\Desktop\project_ev\datasets'

# ============================================================================
# 1. ANALYZE EV CHARGING DATA
# ============================================================================
print('='*80)
print('EV CHARGING REALISTIC DATA ANALYSIS')
print('='*80)

ev_df = pd.read_csv(f'{datasets_dir}\ev_charging_realistic_data.csv')

print('\nDataset Shape:', ev_df.shape)
print('\nColumn Names:')
print(list(ev_df.columns))

# Convert datetime columns
ev_df['charging_start_time'] = pd.to_datetime(ev_df['charging_start_time'])
ev_df['charging_end_time'] = pd.to_datetime(ev_df['charging_end_time'])

print('\n--- EV CHARGING STATISTICS ---')
print(f'Total Number of EV Sessions: {len(ev_df)}')
print(f'Date Range: {ev_df["charging_start_time"].min()} to {ev_df["charging_start_time"].max()}')

# Charging Power (kW)
print(f'\nCharging Power (kW):')
print(f'  Min: {ev_df["charging_power_kW"].min():.2f}')
print(f'  Max: {ev_df["charging_power_kW"].max():.2f}')
print(f'  Mean: {ev_df["charging_power_kW"].mean():.2f}')

# Energy consumed per session (kWh)
print(f'\nEnergy Consumed per Session (kWh):')
print(f'  Min: {ev_df["energy_consumed_kWh"].min():.2f}')
print(f'  Max: {ev_df["energy_consumed_kWh"].max():.2f}')
print(f'  Mean: {ev_df["energy_consumed_kWh"].mean():.2f}')
print(f'  Total: {ev_df["energy_consumed_kWh"].sum():.2f}')

# Station Load (kW)
print(f'\nStation Load (kW):')
print(f'  Min: {ev_df["station_load"].min():.2f}')
print(f'  Max: {ev_df["station_load"].max():.2f}')
print(f'  Mean: {ev_df["station_load"].mean():.2f}')

# Vehicle Type Distribution
print(f'\nVehicle Type Distribution:')
print(ev_df['vehicle_type'].value_counts())

# Daily total energy demand
ev_df['date'] = ev_df['charging_start_time'].dt.date
daily_energy = ev_df.groupby('date')['energy_consumed_kWh'].sum()
print(f'\nDaily Total Energy Demand (kWh):')
print(f'  Min: {daily_energy.min():.2f}')
print(f'  Max: {daily_energy.max():.2f}')
print(f'  Mean: {daily_energy.mean():.2f}')

# ============================================================================
# 2. ANALYZE PLANT 1 GENERATION DATA
# ============================================================================
print('\n' + '='*80)
print('PLANT 1 GENERATION DATA ANALYSIS')
print('='*80)

pv_df = pd.read_csv(f'{datasets_dir}\Plant_1_Generation_Data.csv')

print('\nDataset Shape:', pv_df.shape)
print('\nColumn Names:')
print(list(pv_df.columns))

# Convert datetime
pv_df['DATE_TIME'] = pd.to_datetime(pv_df['DATE_TIME'], format='%d-%m-%Y %H:%M')

print('\n--- PLANT 1 GENERATION STATISTICS ---')
print(f'Date Range: {pv_df["DATE_TIME"].min()} to {pv_df["DATE_TIME"].max()}')

# Number of inverters/source keys
unique_sources = pv_df['SOURCE_KEY'].unique()
print(f'Number of Inverters/Source Keys: {len(unique_sources)}')
print(f'Source Keys (first 5): {sorted(unique_sources)[:5]}...')

# AC_POWER statistics per inverter
print(f'\nAC_POWER per Inverter (kW):')
for source in sorted(unique_sources):
    source_data = pv_df[pv_df['SOURCE_KEY'] == source]['AC_POWER']
    non_zero = source_data[source_data > 0]
    print(f'  {source}:')
    print(f'    Min (all): {source_data.min():.2f}')
    if len(non_zero) > 0:
        print(f'    Max (non-zero): {non_zero.max():.2f}')
    print(f'    Mean: {source_data.mean():.2f}')

# Total plant AC power (sum across all inverters per timestamp)
pv_df['TOTAL_AC_POWER'] = pv_df.groupby('DATE_TIME')['AC_POWER'].transform('sum')
total_power_stats = pv_df.drop_duplicates('DATE_TIME')['TOTAL_AC_POWER']
print(f'\nTotal Plant AC Power (kW):')
print(f'  Min: {total_power_stats.min():.2f}')
print(f'  Max: {total_power_stats.max():.2f}')
print(f'  Mean: {total_power_stats.mean():.2f}')

# Daily total energy yield
# Check the actual data sampling interval
pv_df['date'] = pv_df['DATE_TIME'].dt.date
# Using DAILY_YIELD which already contains daily energy
daily_energy_pv = pv_df.groupby('date')['DAILY_YIELD'].max()
print(f'\nDaily Total Energy Yield (kWh):')
print(f'  Min: {daily_energy_pv.min():.2f}')
print(f'  Max: {daily_energy_pv.max():.2f}')
print(f'  Mean: {daily_energy_pv.mean():.2f}')

# ============================================================================
# 3. DETERMINE OVERLAP BETWEEN EV AND PV DATA
# ============================================================================
print('\n' + '='*80)
print('OVERLAP ANALYSIS')
print('='*80)

ev_dates = set(pd.to_datetime(ev_df['charging_start_time']).dt.date)
pv_dates = set(pd.to_datetime(pv_df['DATE_TIME']).dt.date)

overlap_dates = ev_dates.intersection(pv_dates)
print(f'\nEV Data Date Range: {min(ev_dates)} to {max(ev_dates)}')
print(f'PV Data Date Range: {min(pv_dates)} to {max(pv_dates)}')
print(f'Overlapping Days: {len(overlap_dates)}')
if overlap_dates:
    print(f'Overlap Date Range: {min(overlap_dates)} to {max(overlap_dates)}')
else:
    print(f'Overlap Date Range: N/A (No overlap)')

