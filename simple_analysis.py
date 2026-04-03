#!/usr/bin/env python3
"""
Simple CSV Analysis - uses only Python standard library
"""
import csv
from datetime import datetime
from collections import defaultdict, Counter

datasets_dir = r'c:\Users\bablu\OneDrive\Desktop\project_ev\datasets'

def calculate_stats(values):
    """Calculate min, max, mean, stdev from a list of values"""
    if not values:
        return None, None, None, None
    values = sorted([float(v) for v in values])
    min_val = values[0]
    max_val = values[-1]
    mean_val = sum(values) / len(values)
    
    # Calculate std dev
    var = sum((x - mean_val) ** 2 for x in values) / len(values)
    std_val = var ** 0.5
    
    return min_val, max_val, mean_val, std_val

def read_csv(filepath):
    """Read CSV file and return list of dicts"""
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)

print("\n" + "="*100)
print(" " * 35 + "DATASET ANALYSIS REPORT")
print("="*100)

# ============================================================================
# 1. EV CHARGING DATA
# ============================================================================
print("\n" + "-"*100)
print("1. EV CHARGING REALISTIC DATA ANALYSIS")
print("-"*100)

ev_data = read_csv(f'{datasets_dir}\\ev_charging_realistic_data.csv')
print(f"\n✓ Total number of EV sessions: {len(ev_data):,}")

# Parse dates
ev_dates = []
ev_charging_power = []
ev_energy_consumed = []
ev_station_load = []
ev_vehicle_types = []
ev_energy_by_date = defaultdict(float)

for row in ev_data:
    try:
        start_dt = datetime.strptime(row['charging_start_time'], '%m/%d/%Y %H:%M')
        ev_dates.append(start_dt)
        ev_charging_power.append(float(row['charging_power_kW']))
        ev_energy_consumed.append(float(row['energy_consumed_kWh']))
        ev_station_load.append(float(row['station_load']))
        ev_vehicle_types.append(row['vehicle_type'])
        
        date_key = start_dt.date()
        ev_energy_by_date[date_key] += float(row['energy_consumed_kWh'])
    except Exception as e:
        pass

if ev_dates:
    print(f"✓ Date range: {min(ev_dates).date()} to {max(ev_dates).date()}")
    days_covered = (max(ev_dates) - min(ev_dates)).days + 1
    print(f"  Total days covered: {days_covered} days")

# Charging Power
print(f"\n⚡ CHARGING POWER (kW):")
cmin, cmax, cmean, cstd = calculate_stats(ev_charging_power)
print(f"   • Min:  {cmin:>14.4f} kW")
print(f"   • Max:  {cmax:>14.4f} kW")
print(f"   • Mean: {cmean:>14.4f} kW")
print(f"   • Std:  {cstd:>14.4f} kW")

# Energy consumed
print(f"\n🔋 ENERGY CONSUMED PER SESSION (kWh):")
emin, emax, emean, estd = calculate_stats(ev_energy_consumed)
total_energy = sum(ev_energy_consumed)
print(f"   • Min:   {emin:>13.4f} kWh")
print(f"   • Max:   {emax:>13.4f} kWh")
print(f"   • Mean:  {emean:>13.4f} kWh")
print(f"   • Total: {total_energy:>13.2f} kWh")
print(f"   • Std:   {estd:>13.4f} kWh")

# Station Load
print(f"\n🏢 STATION LOAD (kW):")
smin, smax, smean, sstd = calculate_stats(ev_station_load)
print(f"   • Min:  {smin:>14.4f} kW")
print(f"   • Max:  {smax:>14.4f} kW")
print(f"   • Mean: {smean:>14.4f} kW")
print(f"   • Std:  {sstd:>14.4f} kW")

# Vehicle Type Distribution
print(f"\n🚗 VEHICLE TYPE DISTRIBUTION:")
vehicle_counts = Counter(ev_vehicle_types)
total = len(ev_vehicle_types)
for vtype, count in sorted(vehicle_counts.items(), key=lambda x: x[1], reverse=True):
    pct = (count / total) * 100
    print(f"   • {vtype:15s}: {count:>6,} sessions ({pct:>6.2f}%)")

# Daily energy demand
print(f"\n📈 DAILY TOTAL ENERGY DEMAND (kWh):")
daily_values = list(ev_energy_by_date.values())
dmin, dmax, dmean, dstd = calculate_stats(daily_values)
print(f"   • Min:  {dmin:>14.2f} kWh/day")
print(f"   • Max:  {dmax:>14.2f} kWh/day")
print(f"   • Mean: {dmean:>14.2f} kWh/day")
print(f"   • Std:  {dstd:>14.2f} kWh/day")

ev_date_range = (min(ev_dates).date(), max(ev_dates).date())

# ============================================================================
# 2. PLANT 1 GENERATION DATA
# ============================================================================
print("\n" + "-"*100)
print("2. PLANT 1 GENERATION DATA ANALYSIS")
print("-"*100)

pv_data = read_csv(f'{datasets_dir}\\Plant_1_Generation_Data.csv')
print(f"\n✓ Total records: {len(pv_data):,}")

# Parse PV data
pv_dates = []
pv_ac_power = defaultdict(list)
pv_daily_yield = {}
pv_source_keys = set()
pv_energy_by_date = defaultdict(float)

for row in pv_data:
    try:
        dt_str = row['DATE_TIME']
        dt = datetime.strptime(dt_str, '%d-%m-%Y %H:%M')
        pv_dates.append(dt)
        
        source_key = row['SOURCE_KEY']
        pv_source_keys.add(source_key)
        
        ac_power = float(row['AC_POWER'])
        pv_ac_power[source_key].append(ac_power)
        
        daily_yield = float(row['DAILY_YIELD'])
        date_key = dt.date()
        
        # Store daily yield (max value for the day)
        if date_key not in pv_daily_yield or daily_yield > pv_daily_yield[date_key]:
            pv_daily_yield[date_key] = daily_yield
            
    except Exception as e:
        pass

if pv_dates:
    print(f"✓ Date range: {min(pv_dates).date()} to {max(pv_dates).date()}")
    days_covered = (max(pv_dates) - min(pv_dates)).days + 1
    print(f"  Total days covered: {days_covered} days")

# Number of inverters
print(f"\n🔌 NUMBER OF INVERTERS/SOURCE KEYS: {len(pv_source_keys)}")

# AC Power per inverter
print(f"\n⚡ AC_POWER STATISTICS PER INVERTER (kW):")
print(f"   {'Source Key (Inverter)':<25} {'Min (all)':<15} {'Max (non-0)':<15} {'Mean':<15}")
print(f"   {'-'*70}")

pv_stats_summary = []
for source in sorted(pv_source_keys):
    power_values = pv_ac_power[source]
    non_zero = [p for p in power_values if p > 0]
    
    pmin = min(power_values)
    pmax = max(non_zero) if non_zero else 0
    pmean = sum(power_values) / len(power_values) if power_values else 0
    
    pv_stats_summary.append((source, pmin, pmax, pmean))
    print(f"   {source:<25} {pmin:>13.2f}  {pmax:>13.2f}  {pmean:>13.2f}")

# Total plant AC power
total_ac_power_per_ts = defaultdict(float)
for row in pv_data:
    try:
        dt = datetime.strptime(row['DATE_TIME'], '%d-%m-%Y %H:%M')
        ac_power = float(row['AC_POWER'])
        total_ac_power_per_ts[dt] += ac_power
    except:
        pass

total_powers = list(total_ac_power_per_ts.values())
tpmin, tpmax, tpmean, tpstd = calculate_stats(total_powers)

print(f"\n🌞 TOTAL PLANT AC POWER (All Inverters Combined) (kW):")
print(f"   • Min:  {tpmin:>14.2f} kW")
print(f"   • Max:  {tpmax:>14.2f} kW")
print(f"   • Mean: {tpmean:>14.2f} kW")
print(f"   • Std:  {tpstd:>14.2f} kW")

# Daily energy yield
print(f"\n📊 DAILY TOTAL ENERGY YIELD (kWh):")
pv_daily_values = list(pv_daily_yield.values())
pdmin, pdmax, pdmean, pdstd = calculate_stats(pv_daily_values)
print(f"   • Min:  {pdmin:>14.2f} kWh/day")
print(f"   • Max:  {pdmax:>14.2f} kWh/day")
print(f"   • Mean: {pdmean:>14.2f} kWh/day")
print(f"   • Std:  {pdstd:>14.2f} kWh/day")

pv_date_range = (min(pv_dates).date(), max(pv_dates).date())

# ============================================================================
# 3. OVERLAP ANALYSIS
# ============================================================================
print("\n" + "-"*100)
print("3. EV DATA AND PV DATA OVERLAP ANALYSIS")
print("-"*100)

ev_dates_set = set(d.date() for d in ev_dates)
pv_dates_set = set(d.date() for d in pv_dates)

overlap_dates = ev_dates_set.intersection(pv_dates_set)

print(f"\n📅 EV Data Date Range:  {ev_date_range[0]} to {ev_date_range[1]}")
print(f"   Total unique dates: {len(ev_dates_set)} days")

print(f"\n📅 PV Data Date Range:  {pv_date_range[0]} to {pv_date_range[1]}")
print(f"   Total unique dates: {len(pv_dates_set)} days")

print(f"\n🔗 OVERLAPPING DAYS: {len(overlap_dates)}")

if overlap_dates:
    print(f"   Overlap Period: {min(overlap_dates)} to {max(overlap_dates)}")
    print(f"   This is {len(overlap_dates)} day(s) of temporal overlap")
else:
    print(f"\n   ⚠️  NO TEMPORAL OVERLAP between datasets")
    print(f"   → EV data is from: {ev_date_range[0].year}")
    print(f"   → PV data is from: {pv_date_range[0].year}")
    print(f"   → These datasets cannot be directly correlated by date")

# ============================================================================
# SUMMARY TABLE
# ============================================================================
print("\n" + "="*100)
print("COMPREHENSIVE SUMMARY TABLE")
print("="*100)

print(f"\n{'Metric':<42} | {'EV Charging Data':<32} | {'PV Generation Data':<32}")
print("-" * 106)
print(f"{'Total Records':<42} | {len(ev_data):>30,} | {len(pv_data):>30,}")
print(f"{'Date Range Start':<42} | {str(ev_date_range[0]):>30} | {str(pv_date_range[0]):>30}")
print(f"{'Date Range End':<42} | {str(ev_date_range[1]):>30} | {str(pv_date_range[1]):>30}")
print(f"{'Date Range (days)':<42} | {(ev_date_range[1] - ev_date_range[0]).days + 1:>30} | {(pv_date_range[1] - pv_date_range[0]).days + 1:>30}")
print(f"{'Number of Devices':<42} | {len(set(r[\"station_id\"] for r in ev_data)):>30} stations | {len(pv_source_keys):>30} inverters")
print(f"{'Temporal Overlap (days)':<42} | {len(overlap_dates):>30} | {len(overlap_dates):>30}")

print("\n" + "="*100)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("="*100 + "\n")
