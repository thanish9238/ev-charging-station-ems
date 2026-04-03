import sys
import os

# Test Python environment
print("Python version:", sys.version)
print("Current directory:", os.getcwd())
print("Platform:", sys.platform)

# Try importing pandas
try:
    import pandas as pd
    print("✓ pandas is available")
except:
    print("✗ pandas is NOT available")

# Check if the CSV files exist
datasets_dir = r'c:\Users\bablu\OneDrive\Desktop\project_ev\datasets'
files = [
    'ev_charging_realistic_data.csv',
    'Plant_1_Generation_Data.csv',
    'electricity_pricing_scheme.csv'
]

print("\nChecking CSV files:")
for f in files:
    path = os.path.join(datasets_dir, f)
    exists = os.path.exists(path)
    status = "✓ EXISTS" if exists else "✗ MISSING"
    print(f"  {f}: {status}")
