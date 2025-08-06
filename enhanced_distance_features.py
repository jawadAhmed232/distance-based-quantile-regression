"""
Enhanced distance features to increase their importance in the model
"""
import numpy as np
import pandas as pd

def create_enhanced_distance_features(distance_features, X_test, neighbor_stats):
    """
    Create more predictive distance-based features
    """
    enhanced_features = {}
    
    # 1. Normalized distances (relative to training distribution)
    mean_dist = distance_features['mean_distance']
    enhanced_features['normalized_distance'] = (mean_dist - np.mean(mean_dist)) / np.std(mean_dist)
    
    # 2. Distance percentile (where does this distance rank)
    enhanced_features['distance_percentile'] = pd.Series(mean_dist).rank(pct=True).values
    
    # 3. Extreme distance indicator
    p90_distance = np.percentile(mean_dist, 90)
    enhanced_features['is_extreme_distance'] = (mean_dist > p90_distance).astype(int)
    
    # 4. Distance volatility (std/mean ratio)
    enhanced_features['distance_volatility'] = distance_features['std_distance'] / (distance_features['mean_distance'] + 1e-6)
    
    # 5. Neighbor price volatility × distance interaction
    enhanced_features['neighbor_volatility_x_distance'] = neighbor_stats['neighbor_std'] * mean_dist
    
    # 6. Distance-based uncertainty score
    # Combines multiple distance metrics
    uncertainty_score = (
        0.4 * enhanced_features['normalized_distance'] +
        0.3 * enhanced_features['distance_volatility'] +
        0.3 * (neighbor_stats['neighbor_range'] / (neighbor_stats['neighbor_mean'] + 1e-6))
    )
    enhanced_features['uncertainty_score'] = uncertainty_score
    
    # 7. Hour-specific distance anomaly
    if 'hour' in X_test.columns:
        hour = X_test['hour'].values
        hour_groups = pd.cut(hour, bins=[0, 6, 12, 18, 24], labels=['night', 'morning', 'afternoon', 'evening'])
        
        # Calculate mean distance per hour group
        hour_mean_distances = {}
        for group in ['night', 'morning', 'afternoon', 'evening']:
            mask = (hour_groups == group) & (~pd.isna(hour_groups))
            if mask.any():
                hour_mean_distances[group] = np.mean(mean_dist[mask])
            else:
                hour_mean_distances[group] = np.mean(mean_dist)
        
        # Distance anomaly relative to hour group
        hour_expected_distance = []
        for g in hour_groups:
            if pd.isna(g):
                hour_expected_distance.append(np.mean(mean_dist))
            else:
                hour_expected_distance.append(hour_mean_distances[g])
        
        hour_expected_distance = np.array(hour_expected_distance)
        enhanced_features['hour_distance_anomaly'] = mean_dist / (hour_expected_distance + 1e-6)
    
    # 8. Cumulative distance features (for trends)
    enhanced_features['distance_ma_3'] = pd.Series(mean_dist).rolling(3, min_periods=1).mean().values
    enhanced_features['distance_ma_24'] = pd.Series(mean_dist).rolling(24, min_periods=1).mean().values
    
    # 9. Distance × Load interaction (domain-specific)
    if 'Load' in X_test.columns:
        load_normalized = (X_test['Load'] - X_test['Load'].mean()) / X_test['Load'].std()
        enhanced_features['distance_x_load_normalized'] = mean_dist * load_normalized
    
    # 10. Categorical distance bins
    try:
        distance_bins = pd.qcut(mean_dist, q=[0, 0.25, 0.5, 0.75, 1.0], labels=['close', 'medium', 'far', 'very_far'])
        for bin_label in ['close', 'medium', 'far', 'very_far']:
            enhanced_features[f'distance_bin_{bin_label}'] = (distance_bins == bin_label).astype(int)
    except Exception as e:
        # If qcut fails (e.g., not enough unique values), use simple bins
        print(f"Warning: qcut failed, using simple bins: {e}")
        distance_median = np.median(mean_dist)
        enhanced_features['distance_bin_close'] = (mean_dist < distance_median).astype(int)
        enhanced_features['distance_bin_far'] = (mean_dist >= distance_median).astype(int)
    
    # 11. Neighbor diversity score
    # High when neighbors have diverse prices (high std) and are far away
    enhanced_features['neighbor_diversity_score'] = (
        neighbor_stats['neighbor_std'] * np.log(mean_dist + 1)
    )
    
    # 12. Confidence score (inverse of uncertainty)
    enhanced_features['confidence_score'] = 1 / (1 + enhanced_features['uncertainty_score'])
    
    return enhanced_features

def add_lagged_distance_features(enhanced_features, lags=[1, 24]):
    """
    Add lagged versions of key distance features
    """
    lagged_features = {}
    
    key_features = ['uncertainty_score', 'normalized_distance', 'neighbor_diversity_score']
    
    for feature in key_features:
        if feature in enhanced_features:
            series = pd.Series(enhanced_features[feature])
            for lag in lags:
                lagged_features[f'{feature}_lag_{lag}'] = series.shift(lag).fillna(series.mean())
    
    return lagged_features