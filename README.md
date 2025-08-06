# Distance-Based Quantile Regression for Electricity Price Forecasting

This repository implements a distance-based approach to quantile regression for probabilistic electricity price forecasting. The key innovation is using covariate-based distances to inform prediction interval widths.

## Overview

Traditional quantile regression models often fail to capture uncertainty based on how "far" a test sample is from historical training data. This project addresses this by explicitly incorporating distance-based features to predict wider intervals for unusual market conditions.

## Key Results

- **Correlation between distance and interval width**: 0.608 (improved from 0.130)
- **Coverage rate**: 95.3% (target: 80%)
- **Quantiles**: Full range from 0.1 to 0.9

## Approach Evolution

### 1. Basic Implementation (Correlation: 0.13)
- Simple k-NN distances as features
- Distance features overshadowed by price lags

### 2. Enhanced Features (Correlation: 0.35)
- Multiple distance metrics (mean, std, percentiles)
- Distance volatility and anomaly scores
- Interaction terms (distance × hour, distance × load)

### 3. Hybrid Uncertainty Model (Correlation: 0.61)
- Explicit uncertainty prediction based on neighbor price variability
- Separate models for normal vs anomalous conditions
- Uncertainty-adjusted interval widths

## Key Components

### Data
- **Dataset**: Belgian electricity market (36,504 hourly observations)
- **Features**: Load, Solar, Wind, neighboring country prices, weather
- **Target**: Electricity spot price

### Models Implemented
1. **Distance-based QR**: LightGBM with quantile loss + distance features
2. **Genetic Matching (GM)**: Adapted from existing research
3. **Net Load Matching**: DAME/FLAME-inspired weighted matching
4. **Hybrid Uncertainty Model**: Explicit uncertainty prediction + anomaly detection

### Feature Engineering
- **Basic distances**: k-NN metrics (mean, min, max, std)
- **Enhanced distances**: Normalized distances, volatility, percentiles
- **Extreme indicators**: Multiple threshold-based features
- **Weighted features**: Distance-weighted versions of key predictors

## Requirements

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.1.0
lightgbm>=3.3.0
matplotlib>=3.5.0
seaborn>=0.12.0
statsmodels>=0.13.0
deap>=1.3.0
scipy>=1.9.0
```

## Usage

```bash
cd distance_based_algorithm
python run.py
```

## Configuration

Edit `config.py` to modify:
- Prediction period
- Feature lag windows
- Number of neighbors
- Quantile levels
- Model selection (standard vs hybrid)

## Results

The hybrid model successfully learns to predict wider intervals when test samples are far from historical data in covariate space, validating the hypothesis that covariate uncertainty should drive interval width predictions.

## Citation

If you use this code, please cite:
```
[Your Name]. (2024). Distance-Based Quantile Regression for Electricity Price Forecasting. 
GitHub repository: https://github.com/[YourUsername]/[RepoName]
```

## Acknowledgments

- Professor Hussain Kazmi for guidance and suggestions
- Niels Vissers for the genetic matching implementation reference