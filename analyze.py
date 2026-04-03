#!/usr/bin/env python3
"""
Comprehensive analysis of EV charging and PV generation datasets
"""

import pandas as pd
import numpy as np
from collections import Counter

# Paths
datasets_dir = r'c:\Users\bablu\OneDrive\Desktop\project_ev\datasets'

print("\n" + "="*90)
print(" " * 25 + "DATASET ANALYSIS REPORT")
print("="*90)

# ============================================================================
# 1. EV CHARGING DATA ANALYSIS
# ============================================================================
print("\n" + "-"*90)
print("1. EV CHARGING REALISTIC DATA ANALYSIS")
print("-"*90)

ev_df = pd.read_csv(f'{datasets_dir}\\ev_charging_realistic_data.csv')

# Convert datetime columns
ev_df['charging_start_time'] = pd.to_datetime(ev_df['charging_start_time'], format='%m/%d/%Y %H:%M')
ev_df['charging_end_time'] = pd.to_datetime(ev_df['charging_end_time'], format='%m/%d/%Y %H:%M')
ev_df['date'] = ev_df['charging_start_time'].dt.date

print(f"\n📊 TOTAL NUMBER OF EV SESSIONS: {len(ev_df):,}")
print(f"📅 DATE RANGE: {ev_df['charging_start_time'].min().date()} to {ev_df['charging_start_time'].max().date()}")

print(f"\n⚡ CHARGING POWER (kW):")
print(f"   Min:  {ev_df['charging_power_kW'].min():>12.2f} kW")
print(f"   Max:  {ev_df['charging_power_kW'].max():>12.2f} kW")
print(f"   Mean: {ev_df['charging_power_kW'].mean():>12.2f} kW")

print(f"\n🔋 ENERGY CONSUMED PER SESSION (kWh):")
print(f"   Min:   {ev_df['energy_consumed_kWh'].min():>11.2f} kWh")
print(f"   Max:   {ev_df['energy_consumed_kWh'].max():>11.2f} kWh")
print(f"   Mean:  {ev_df['energy_consumed_kWh'].mean():>11.2f} kWh")
print(f"   Total: {ev_df['energy_consumed_kWh'].sum():>11.2f} kWh")

print(f"\n🏢 STATION LOAD (kW):")
print(f"   Min:  {ev_df['station_load'].min():>12.2f} kW")
print(f"   Max:  {ev_df['station_load'].max():>12.2f} kW")
print(f"   Mean: {ev_df['station_load'].mean():>12.2f} kW")

print(f"\n🚗 VEHICLE TYPE DISTRIBUTION:")
vehicle_dist = ev_df['vehicle_type'].value_counts().sort_values(ascending=False)
for vtype, count in vehicle_dist.items():
    pct = (count / len(ev_df)) * 100
    print(f"   {vtype:15s}: {count:6,} sessions ({pct:5.2f}%)")

# Daily energy demand
daily_energy_ev = ev_df.groupby('date')['energy_consumed_kWh'].sum()
print(f"\n📈 DAILY TOTAL ENERGY DEMAND (kWh):")
print(f"   Min:  {daily_energy_ev.min():>12.2f} kWh")
print(f"   Max:  {daily_energy_ev.max():>12.2f} kWh")
print(f"   Mean: {daily_energy_ev.mean():>12.2f} kWh")
print(f"   Std:  {daily_energy_ev.std():>12.2f} kWh")

# ============================================================================
# 2. PLANT 1 GENERATION DATA ANALYSIS
# ============================================================================
print("\n" + "-"*90)
print("2. PLANT 1 GENERATION DATA ANALYSIS")
print("-"*90)

pv_df = pd.read_csv(f'{datasets_dir}\\Plant_1_Generation_Data.csv')

# Convert datetime
pv_df['DATE_TIME'] = pd.to_datetime(pv_df['DATE_TIME'], format='%d-%m-%Y %H:%M')
pv_df['date'] = pv_df['DATE_TIME'].dt.date

print(f"\n📅 DATE RANGE: {pv_df['DATE_TIME'].min().date()} to {pv_df['DATE_TIME'].max().date()}")

# Number of inverters
unique_sources = sorted(pv_df['SOURCE_KEY'].unique())
print(f"\n🔌 NUMBER OF INVERTERS/SOURCE KEYS: {len(unique_sources)}")

print(f"\n⚡ AC_POWER STATISTICS PER INVERTER (kW):")
print(f"   {'Source Key':<20} {'Min (all)':<12} {'Max (non-0)':<12} {'Mean':<12}")
print(f"   {'-'*56}")

for source in unique_sources:
    source_data = pv_df[pv_df['SOURCE_KEY'] == source]['AC_POWER']
    non_zero = source_data[source_data > 0]
    min_val = source_data.min()
    max_val = non_zero.max() if len(non_zero) > 0 else 0
    mean_val = source_data.mean()
    print(f"   {source:<20} {min_val:>10.2f}  {max_val:>10.2f}  {mean_val:>10.2f}")

# Total plant AC power
pv_df['TOTAL_AC_POWER'] = pv_df.groupby('DATE_TIME')['AC_POWER'].transform('sum')
total_power_unique = pv_df[['DATE_TIME', 'TOTAL_AC_POWER']].drop_duplicates('DATE_TIME')['TOTAL_AC_POWER']

print(f"\n🌞 TOTAL PLANT AC POWER (kW) - All Inverters Combined:")
print(f"   Min:  {total_power_unique.min():>12.2f} kW")
print(f"   Max:  {total_power_unique.max():>12.2f} kW")
print(f"   Mean: {total_power_unique.mean():>12.2f} kW")
print(f"   Std:  {total_power_unique.std():>12.2f} kW")

# Daily energy yield
daily_energy_pv = pv_df.groupby('date')['DAILY_YIELD'].max()
print(f"\n📊 DAILY TOTAL ENERGY YIELD (kWh):")
print(f"   Min:  {daily_energy_pv.min():>12.2f} kWh")
print(f"   Max:  {daily_energy_pv.max():>12.2f} kWh")
print(f"   Mean: {daily_energy_pv.mean():>12.2f} kWh")
print(f"   Std:  {daily_energy_pv.std():>12.2f} kWh")

# ============================================================================
# 3. OVERLAP ANALYSIS
# ============================================================================
print("\n" + "-"*90)
print("3. EV DATA AND PV DATA OVERLAP ANALYSIS")
print("-"*90)

ev_dates = set(pd.to_datetime(ev_df['charging_start_time']).dt.date)
pv_dates = set(pd.to_datetime(pv_df['DATE_TIME']).dt.date)

overlap_dates = ev_dates.intersection(pv_dates)

print(f"\n📅 EV Data Date Range:  {min(ev_dates)} to {max(ev_dates)}")
print(f"📅 PV Data Date Range:  {min(pv_dates)} to {max(pv_dates)}")
print(f"\n🔗 OVERLAPPING DAYS: {len(overlap_dates)}")

if overlap_dates:
    print(f"   Overlap Period: {min(overlap_dates)} to {max(overlap_dates)}")
else:
    print(f"   ⚠️  NO TEMPORAL OVERLAP between datasets")
    print(f"   Reason: EV data is from 2025, PV data is from 2020")

# Summary statistics
print("\n" + "="*90)
print("SUMMARY STATISTICS TABLE")
print("="*90)

summary_data = {
    'Metric': [
        'Total Records',
        'Date Range Start',
        'Date Range End',
        'Date Range (days)',
        'Num. Devices/Inverters'
    ],
    'EV Charging Data': [
        f"{len(ev_df):,}",
        f"{ev_df['charging_start_time'].min().date()}",
        f"{ev_df['charging_start_time'].max().date()}",
        f"{(ev_df['charging_start_time'].max() - ev_df['charging_start_time'].min()).days + 1}",
        f"{ev_df['station_id'].nunique()} stations"
    ],
    'PV Generation Data': [
        f"{len(pv_df):,}",
        f"{pv_df['DATE_TIME'].min().date()}",
        f"{pv_df['DATE_TIME'].max().date()}",
        f"{(pv_df['DATE_TIME'].max() - pv_df['DATE_TIME'].min()).days + 1}",
        f"{len(unique_sources)} inverters"
    ]
}

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))

print("\n" + "="*90)
print("Analysis completed successfully!")
print("="*90 + "\n")
