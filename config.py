# Configuration for distance-based quantile regression

# Data settings
DATA_PATH = "Data_BE_UTC.csv"  # File is in the same directory
TARGET = "Price"
FEATURES = ["Load", "Solar", "Wind", "Price_CH", "Price_DE_LU_15min", 
            "Price_AT_15min", "Temp", "Hum"]

# Feature engineering
PRICE_LAGS = 24  # Reduce from 72 to 24 hours
LOAD_LAGS = 24   # Keep at 24 hours
WEATHER_LAGS = 12  # Reduce to 12 hours
INCLUDE_WEEKLY_LAG = True

# Train/test split
TRAIN_END = "2023-12-31"
TEST_START = "2024-01-01"
TEST_END = "2024-01-31"  # Start with January 2024, extend to "2024-12-31" for full year

# Matching parameters
N_NEIGHBORS = 10
DISTANCE_METRICS = ["euclidean", "manhattan", "load_focused"]
USE_GENETIC_MATCHING = False  # Disable for now to save memory and speed up
N_OF_MATCHES = 5  # For genetic matching

# Quantile regression
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # All quantiles
SCALING = "asinh"  # Use same as Niels' code

# Model selection
USE_HYBRID_MODEL = True  # Set to True to use hybrid uncertainty model

# Evaluation
COVERAGE_TARGET = 0.8  # 80% prediction interval