"""
Extreme distance handling to force the model to pay attention to distance-based uncertainty
"""
import numpy as np
import pandas as pd

def create_extreme_distance_features(distance_features, neighbor_stats, X_test):
    """
    Create features that explicitly capture extreme/unusual cases
    """
    extreme_features = {}
    
    # 1. Extreme distance indicator with multiple thresholds
    mean_dist = distance_features['mean_distance']
    
    # Multiple percentile thresholds
    for pct in [80, 90, 95, 99]:
        threshold = np.percentile(mean_dist, pct)
        extreme_features[f'extreme_distance_p{pct}'] = (mean_dist > threshold).astype(float)
    
    # 2. Distance anomaly score (how many standard deviations away)
    dist_mean = np.mean(mean_dist)
    dist_std = np.std(mean_dist)
    extreme_features['distance_z_score'] = (mean_dist - dist_mean) / (dist_std + 1e-6)
    extreme_features['distance_z_score_squared'] = extreme_features['distance_z_score'] ** 2
    
    # 3. Neighbor price uncertainty when far
    # High distance + high neighbor volatility = very uncertain
    extreme_features['uncertainty_interaction'] = (
        extreme_features['distance_z_score'] * 
        (neighbor_stats['neighbor_std'] / (neighbor_stats['neighbor_mean'] + 1e-6))
    )
    
    # 4. Create strong categorical features for tree models
    # Trees can split on these easily
    dist_quartiles = pd.qcut(mean_dist, q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        extreme_features[f'distance_quartile_{q}'] = (dist_quartiles == q).astype(float)
    
    # 5. Interaction with time features
    if 'hour' in X_test.columns:
        # Unusual hour + far distance = extra uncertain
        unusual_hours = ((X_test['hour'] < 6) | (X_test['hour'] > 20)).astype(float)
        extreme_features['unusual_hour_x_distance'] = unusual_hours * mean_dist
        
    # 6. Cumulative uncertainty score
    # Combine multiple indicators
    uncertainty_components = [
        extreme_features['distance_z_score'].clip(0, 3),  # Cap at 3 std devs
        (neighbor_stats['neighbor_std'] / neighbor_stats['neighbor_mean']).clip(0, 1),
        extreme_features.get('unusual_hour_x_distance', 0) / mean_dist.max()
    ]
    
    extreme_features['combined_uncertainty_score'] = sum(uncertainty_components) / len(uncertainty_components)
    
    # 7. Rank-based features (models can learn thresholds)
    extreme_features['distance_rank'] = pd.Series(mean_dist).rank(pct=True).values
    extreme_features['distance_rank_squared'] = extreme_features['distance_rank'] ** 2
    
    # 8. Local outlier factor approximation
    # How different is this distance from its neighbors' distances
    if len(mean_dist) > 10:
        rolling_mean = pd.Series(mean_dist).rolling(10, center=True, min_periods=5).mean()
        rolling_std = pd.Series(mean_dist).rolling(10, center=True, min_periods=5).std()
        extreme_features['local_distance_anomaly'] = (
            (mean_dist - rolling_mean) / (rolling_std + 1e-6)
        ).fillna(0).values
    
    return extreme_features

def weight_features_by_distance(X_combined, distance_features):
    """
    Create weighted versions of key features based on distance
    This forces the model to consider distance when using other features
    """
    weighted_features = {}
    
    # Normalize distance to [0, 1]
    mean_dist = distance_features['mean_distance']
    dist_normalized = (mean_dist - mean_dist.min()) / (mean_dist.max() - mean_dist.min() + 1e-6)
    
    # Weight key features by distance
    key_features = ['Price_lag_1', 'Price_lag_2', 'Price_lag_3', 'Load_lag_1', 'hour']
    
    for feature in key_features:
        if feature in X_combined.columns:
            # Create distance-weighted version
            weighted_features[f'{feature}_dist_weighted'] = (
                X_combined[feature] * (1 + dist_normalized)
            )
            
            # Create inverse distance-weighted version
            weighted_features[f'{feature}_inv_dist_weighted'] = (
                X_combined[feature] * (1 / (1 + dist_normalized))
            )
    
    return weighted_features