"""
Comprehensive Analysis of EV Charging and PV Generation Datasets
Performed by reading and parsing CSV files with pandas
"""

import pandas as pd
import csv
from datetime import datetime
import statistics

# ============================================================================
# LOAD DATA
# ============================================================================
datasets_dir = r'c:\Users\bablu\OneDrive\Desktop\project_ev\datasets'

print("\n" + "="*95)
print(" " * 30 + "DATASET ANALYSIS REPORT")
print("="*95)

# Load EV data
print("\n[Loading EV data...]")
ev_df = pd.read_csv(f'{datasets_dir}\\ev_charging_realistic_data.csv')
ev_df['charging_start_time'] = pd.to_datetime(ev_df['charging_start_time'], format='%m/%d/%Y %H:%M')
ev_df['charging_end_time'] = pd.to_datetime(ev_df['charging_end_time'], format='%m/%d/%Y %H:%M')
ev_df['date'] = ev_df['charging_start_time'].dt.date

# Load PV data
print("[Loading PV data...]")
pv_df = pd.read_csv(f'{datasets_dir}\\Plant_1_Generation_Data.csv')
pv_df['DATE_TIME'] = pd.to_datetime(pv_df['DATE_TIME'], format='%d-%m-%Y %H:%M')
pv_df['date'] = pv_df['DATE_TIME'].dt.date

print("[Data loaded successfully]\n")

# ============================================================================
# 1. EV CHARGING DATA ANALYSIS
# ============================================================================
print("="*95)
print("1. EV CHARGING REALISTIC DATA ANALYSIS")
print("="*95)

print(f"\n✓ TOTAL NUMBER OF EV SESSIONS: {len(ev_df):,}")
print(f"✓ DATE RANGE: {ev_df['charging_start_time'].min().date()} to {ev_df['charging_start_time'].max().date()}")
print(f"  Total Days Covered: {(ev_df['charging_start_time'].max() - ev_df['charging_start_time'].min()).days + 1} days")

print(f"\n⚡ CHARGING POWER (kW):")
print(f"   • Min:  {ev_df['charging_power_kW'].min():>14.4f} kW")
print(f"   • Max:  {ev_df['charging_power_kW'].max():>14.4f} kW")
print(f"   • Mean: {ev_df['charging_power_kW'].mean():>14.4f} kW")
print(f"   • Std:  {ev_df['charging_power_kW'].std():>14.4f} kW")

print(f"\n🔋 ENERGY CONSUMED PER SESSION (kWh):")
print(f"   • Min:   {ev_df['energy_consumed_kWh'].min():>13.4f} kWh")
print(f"   • Max:   {ev_df['energy_consumed_kWh'].max():>13.4f} kWh")
print(f"   • Mean:  {ev_df['energy_consumed_kWh'].mean():>13.4f} kWh")
print(f"   • Total: {ev_df['energy_consumed_kWh'].sum():>13.2f} kWh")
print(f"   • Std:   {ev_df['energy_consumed_kWh'].std():>13.4f} kWh")

print(f"\n🏢 STATION LOAD (kW):")
print(f"   • Min:  {ev_df['station_load'].min():>14.4f} kW")
print(f"   • Max:  {ev_df['station_load'].max():>14.4f} kW")
print(f"   • Mean: {ev_df['station_load'].mean():>14.4f} kW")
print(f"   • Std:  {ev_df['station_load'].std():>14.4f} kW")

print(f"\n🚗 VEHICLE TYPE DISTRIBUTION:")
vehicle_dist = ev_df['vehicle_type'].value_counts().sort_values(ascending=False)
total_sessions = len(ev_df)
for vtype, count in vehicle_dist.items():
    pct = (count / total_sessions) * 100
    bar = "█" * int(pct / 5)
    print(f"   • {vtype:15s}: {count:>6,} sessions ({pct:>6.2f}%) {bar}")

# Daily energy demand
daily_energy_ev = ev_df.groupby('date')['energy_consumed_kWh'].sum()
print(f"\n📈 DAILY TOTAL ENERGY DEMAND (kWh):")
print(f"   • Min:  {daily_energy_ev.min():>14.2f} kWh/day")
print(f"   • Max:  {daily_energy_ev.max():>14.2f} kWh/day")
print(f"   • Mean: {daily_energy_ev.mean():>14.2f} kWh/day")
print(f"   • Std:  {daily_energy_ev.std():>14.2f} kWh/day")

# ============================================================================
# 2. PLANT 1 GENERATION DATA ANALYSIS
# ============================================================================
print("\n" + "="*95)
print("2. PLANT 1 GENERATION DATA ANALYSIS")
print("="*95)

print(f"\n✓ DATE RANGE: {pv_df['DATE_TIME'].min().date()} to {pv_df['DATE_TIME'].max().date()}")
print(f"  Total Days Covered: {(pv_df['DATE_TIME'].max() - pv_df['DATE_TIME'].min()).days + 1} days")

# Number of inverters
unique_sources = sorted(pv_df['SOURCE_KEY'].unique())
print(f"\n🔌 NUMBER OF INVERTERS/SOURCE KEYS: {len(unique_sources)}")

print(f"\n⚡ AC_POWER STATISTICS PER INVERTER (kW):")
print(f"   {'Source Key (Inverter)':<25} {'Min (all)':<15} {'Max (non-0)':<15} {'Mean':<15}")
print(f"   {'-'*70}")

stats_summary = []
for source in unique_sources:
    source_data = pv_df[pv_df['SOURCE_KEY'] == source]['AC_POWER']
    non_zero = source_data[source_data > 0]
    min_val = source_data.min()
    max_val = non_zero.max() if len(non_zero) > 0 else 0
    mean_val = source_data.mean()
    stats_summary.append((source, min_val, max_val, mean_val))
    print(f"   {source:<25} {min_val:>13.2f}  {max_val:>13.2f}  {mean_val:>13.2f}")

# Overall inverter statistics
min_vals = [s[1] for s in stats_summary]
max_vals = [s[2] for s in stats_summary]
mean_vals = [s[3] for s in stats_summary]

print(f"\n   SUMMARY ACROSS ALL INVERTERS:")
print(f"   • Min of all inverters' min values:    {min(min_vals):>14.2f} kW")
print(f"   • Max of all inverters' max values:    {max(max_vals):>14.2f} kW")
print(f"   • Mean of all inverters' mean values:  {sum(mean_vals)/len(mean_vals):>14.2f} kW")

# Total plant AC power
pv_df_ts = pv_df[['DATE_TIME', 'AC_POWER']].copy()
pv_df_ts['TOTAL_AC_POWER'] = pv_df.groupby('DATE_TIME')['AC_POWER'].transform('sum')
total_power_unique = pv_df_ts.drop_duplicates('DATE_TIME')['TOTAL_AC_POWER']

print(f"\n🌞 TOTAL PLANT AC POWER (All Inverters Combined) (kW):")
print(f"   • Min:  {total_power_unique.min():>14.2f} kW")
print(f"   • Max:  {total_power_unique.max():>14.2f} kW")
print(f"   • Mean: {total_power_unique.mean():>14.2f} kW")
print(f"   • Std:  {total_power_unique.std():>14.2f} kW")

# Daily energy yield
daily_energy_pv = pv_df.groupby('date')['DAILY_YIELD'].max()
print(f"\n📊 DAILY TOTAL ENERGY YIELD (kWh):")
print(f"   • Min:  {daily_energy_pv.min():>14.2f} kWh/day")
print(f"   • Max:  {daily_energy_pv.max():>14.2f} kWh/day")
print(f"   • Mean: {daily_energy_pv.mean():>14.2f} kWh/day")
print(f"   • Std:  {daily_energy_pv.std():>14.2f} kWh/day")

# ============================================================================
# 3. OVERLAP ANALYSIS
# ============================================================================
print("\n" + "="*95)
print("3. EV DATA AND PV DATA OVERLAP ANALYSIS")
print("="*95)

ev_dates = set(pd.to_datetime(ev_df['charging_start_time']).dt.date)
pv_dates = set(pd.to_datetime(pv_df['DATE_TIME']).dt.date)

overlap_dates = ev_dates.intersection(pv_dates)

print(f"\n📅 EV Data Date Range:  {min(ev_dates)} to {max(ev_dates)}")
print(f"   Total unique dates: {len(ev_dates)} days")
print(f"\n📅 PV Data Date Range:  {min(pv_dates)} to {max(pv_dates)}")
print(f"   Total unique dates: {len(pv_dates)} days")

print(f"\n🔗 OVERLAPPING DAYS: {len(overlap_dates)}")

if overlap_dates:
    print(f"   Overlap Period: {min(overlap_dates)} to {max(overlap_dates)}")
    print(f"   This is {len(overlap_dates)} day(s) of temporal overlap")
else:
    print(f"\n   ⚠️  NO TEMPORAL OVERLAP between datasets")
    print(f"   → EV data is from 2025 (modern period)")
    print(f"   → PV data is from 2020 (historical data)")
    print(f"   → These datasets cannot be directly correlated by date")

# ============================================================================
# SUMMARY TABLE
# ============================================================================
print("\n" + "="*95)
print("COMPREHENSIVE SUMMARY TABLE")
print("="*95)

summary_table = f"""
{'Metric':<40} | {'EV Charging Data':<30} | {'PV Generation Data':<30}
{'-'*100}
{'Total Records':<40} | {len(ev_df):>28,} | {len(pv_df):>28,}
{'Date Range Start':<40} | {str(ev_df['charging_start_time'].min().date()):>28} | {str(pv_df['DATE_TIME'].min().date()):>28}
{'Date Range End':<40} | {str(ev_df['charging_start_time'].max().date()):>28} | {str(pv_df['DATE_TIME'].max().date()):>28}
{'Date Range (days)':<40} | {(ev_df['charging_start_time'].max() - ev_df['charging_start_time'].min()).days + 1:>28} | {(pv_df['DATE_TIME'].max() - pv_df['DATE_TIME'].min()).days + 1:>28}
{'Number of Devices':<40} | {ev_df['station_id'].nunique():>28} stations | {len(unique_sources):>28} inverters
{'Temporal Overlap (days)':<40} | {len(overlap_dates):>28} | {len(overlap_dates):>28}
"""

print(summary_table)

print("\n" + "="*95)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("="*95 + "\n")
