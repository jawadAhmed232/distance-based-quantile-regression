"""
Create features based on net load matching for quantile regression
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

def create_net_load_distance_features(X_train, X_test, y_train, config):
    """
    Create distance features specifically based on net load patterns
    """
    features = {}
    
    # Calculate net load
    if all(col in X_train.columns for col in ['Load', 'Solar', 'Wind']):
        net_load_train = X_train['Load'] - (X_train['Solar'] + X_train['Wind'])
        net_load_test = X_test['Load'] - (X_test['Solar'] + X_test['Wind'])
    else:
        # Fallback to just Load if renewable data not available
        net_load_train = X_train.get('Load', pd.Series(0, index=X_train.index))
        net_load_test = X_test.get('Load', pd.Series(0, index=X_test.index))
    
    # Create net load pattern features (including temporal patterns)
    net_load_features_train = pd.DataFrame({
        'net_load': net_load_train,
        'net_load_lag_1': net_load_train.shift(1).fillna(net_load_train.mean()),
        'net_load_lag_2': net_load_train.shift(2).fillna(net_load_train.mean()),
        'net_load_lag_24': net_load_train.shift(24).fillna(net_load_train.mean()),
        'hour': X_train.index.hour if hasattr(X_train.index, 'hour') else X_train.get('hour', 0)
    })
    
    net_load_features_test = pd.DataFrame({
        'net_load': net_load_test,
        'net_load_lag_1': net_load_test.shift(1).fillna(net_load_test.mean()),
        'net_load_lag_2': net_load_test.shift(2).fillna(net_load_test.mean()),
        'net_load_lag_24': net_load_test.shift(24).fillna(net_load_test.mean()),
        'hour': X_test.index.hour if hasattr(X_test.index, 'hour') else X_test.get('hour', 0)
    })
    
    # Find k nearest neighbors based on net load patterns
    nbrs = NearestNeighbors(n_neighbors=config.get('N_NEIGHBORS', 10))
    nbrs.fit(net_load_features_train)
    
    distances, indices = nbrs.kneighbors(net_load_features_test)
    
    # Basic net load distance features
    features['net_load_distance_mean'] = np.mean(distances, axis=1)
    features['net_load_distance_min'] = np.min(distances, axis=1)
    features['net_load_distance_std'] = np.std(distances, axis=1)
    
    # Price statistics of net-load-based neighbors
    neighbor_prices = []
    price_uncertainties = []
    net_load_diffs = []
    
    for i in range(len(X_test)):
        neighbor_idx = indices[i]
        prices = y_train.iloc[neighbor_idx].values
        nl_diffs = np.abs(net_load_test.iloc[i] - net_load_train.iloc[neighbor_idx].values)
        
        neighbor_prices.append(np.mean(prices))
        price_uncertainties.append(np.std(prices))
        net_load_diffs.append(np.mean(nl_diffs))
    
    features['net_load_neighbor_price_mean'] = np.array(neighbor_prices)
    features['net_load_neighbor_price_std'] = np.array(price_uncertainties)
    features['net_load_diff_mean'] = np.array(net_load_diffs)
    
    # Uncertainty score based on net load matching
    # High when: far in net load space AND neighbors have high price variance
    features['net_load_uncertainty'] = (
        features['net_load_distance_mean'] * features['net_load_neighbor_price_std']
    ) / (features['net_load_neighbor_price_mean'] + 1e-6)
    
    # Extreme net load indicator
    nl_p90 = np.percentile(net_load_train, 90)
    nl_p10 = np.percentile(net_load_train, 10)
    features['extreme_net_load'] = (
        (net_load_test > nl_p90) | (net_load_test < nl_p10)
    ).astype(float)
    
    # Net load volatility in neighborhood
    nl_volatilities = []
    for i in range(len(X_test)):
        neighbor_idx = indices[i]
        neighbor_net_loads = net_load_train.iloc[neighbor_idx].values
        nl_volatilities.append(np.std(neighbor_net_loads) / (np.mean(neighbor_net_loads) + 1e-6))
    
    features['net_load_neighborhood_volatility'] = np.array(nl_volatilities)
    
    return features, indices