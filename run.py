#!/usr/bin/env python
"""
Simple script to run the distance-based quantile regression
"""

import sys
import os

# Add the current directory to Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

# Change working directory to script directory
os.chdir(script_dir)

# Check if data file exists
data_path = "Data_BE_UTC.csv"
if not os.path.exists(data_path):
    print(f"Error: Data file not found at {data_path}")
    print(f"Current directory: {os.getcwd()}")
    print(f"Files in current directory: {os.listdir('.')}")
    sys.exit(1)

# Run main pipeline
try:
    from main import main
    model, results, results_df = main()
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure all required packages are installed:")
    print("pip install pandas numpy scikit-learn lightgbm matplotlib seaborn statsmodels deap")
except Exception as e:
    print(f"Error running pipeline: {e}")
    import traceback
    traceback.print_exc()