import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist

def calculate_distances(X_train, X_test, metric='euclidean', focus_features=None):
    """
    Calculate distances between test and training samples
    
    Args:
        X_train: Training features
        X_test: Test features
        metric: Distance metric to use
        focus_features: List of feature names to focus on (for load_focused metric)
    
    Returns:
        distances: Array of shape (n_test, n_train)
    """
    if metric == 'load_focused':
        # Focus on load-related features
        load_cols = [col for col in X_train.columns if 'Load' in col or 'load' in col]
        if load_cols:
            X_train_focus = X_train[load_cols]
            X_test_focus = X_test[load_cols]
            distances = cdist(X_test_focus, X_train_focus, metric='euclidean')
        else:
            # Fallback to regular euclidean if no load columns found
            distances = cdist(X_test, X_train, metric='euclidean')
    elif metric in ['euclidean', 'manhattan', 'minkowski', 'chebyshev']:
        distances = cdist(X_test, X_train, metric=metric)
    else:
        raise ValueError(f"Unknown distance metric: {metric}")
    
    return distances

def get_knn_distances(X_train, X_test, n_neighbors=10):
    """
    Get distances to k nearest neighbors for each test sample
    
    Returns:
        knn_distances: Array of shape (n_test, n_neighbors)
        knn_indices: Array of shape (n_test, n_neighbors)
    """
    nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean')
    nbrs.fit(X_train)
    
    knn_distances, knn_indices = nbrs.kneighbors(X_test)
    
    return knn_distances, knn_indices

def compute_distance_features(X_train, X_test, config, y_train=None):
    """
    Compute various distance-based features for quantile regression
    
    Returns:
        Dictionary of distance features
    """
    distance_features = {}
    neighbor_stats = {}
    
    # Standard k-NN distances
    knn_distances, knn_indices = get_knn_distances(
        X_train, X_test, n_neighbors=config['N_NEIGHBORS']
    )
    
    # Basic distance statistics
    distance_features['mean_distance'] = np.mean(knn_distances, axis=1)
    distance_features['min_distance'] = np.min(knn_distances, axis=1)
    distance_features['max_distance'] = np.max(knn_distances, axis=1)
    distance_features['std_distance'] = np.std(knn_distances, axis=1)
    
    # Percentile distances
    distance_features['p25_distance'] = np.percentile(knn_distances, 25, axis=1)
    distance_features['p50_distance'] = np.percentile(knn_distances, 50, axis=1)
    distance_features['p75_distance'] = np.percentile(knn_distances, 75, axis=1)
    
    # Weighted average distance (closer neighbors have more weight)
    weights = 1 / (np.arange(1, config['N_NEIGHBORS'] + 1))
    distance_features['weighted_distance'] = np.average(knn_distances, weights=weights, axis=1)
    
    # Log transform of mean distance
    distance_features['log_mean_distance'] = np.log(distance_features['mean_distance'] + 1)
    
    # Inverse distance (for interaction terms)
    distance_features['inv_mean_distance'] = 1 / (distance_features['mean_distance'] + 0.1)
    
    # Load-focused distance using KNN instead of full distance matrix
    load_cols = [col for col in X_train.columns if 'Load' in col or 'load' in col]
    if load_cols:
        # Use KNN on load features only
        nbrs_load = NearestNeighbors(n_neighbors=config['N_NEIGHBORS'], metric='euclidean')
        nbrs_load.fit(X_train[load_cols])
        load_knn_distances, _ = nbrs_load.kneighbors(X_test[load_cols])
        distance_features['load_mean_distance'] = np.mean(load_knn_distances, axis=1)
    else:
        # If no load columns, use regular mean distance
        distance_features['load_mean_distance'] = distance_features['mean_distance']
    
    # If genetic matching is enabled and y_train provided
    if config.get('USE_GENETIC_MATCHING', False) and y_train is not None:
        # Only do genetic matching for test set to save memory
        if len(X_test) <= len(X_train):  # Only when predicting, not during training
            try:
                from genetic_matching import compute_gm_distance_features
                gm_features, gm_stats = compute_gm_distance_features(X_train, X_test, y_train, config)
                distance_features.update(gm_features)
                neighbor_stats.update(gm_stats)
            except ImportError:
                print("Warning: genetic_matching module not found, skipping GM features")
            except Exception as e:
                print(f"Warning: Error in genetic matching: {e}")
    
    return distance_features, knn_indices, neighbor_stats

def get_target_statistics_from_neighbors(y_train, knn_indices):
    """
    Get target variable statistics from nearest neighbors
    
    Returns:
        Dictionary with target statistics
    """
    neighbor_stats = {}
    
    # Initialize lists to store statistics
    neighbor_means = []
    neighbor_stds = []
    neighbor_mins = []
    neighbor_maxs = []
    neighbor_ranges = []
    
    # Process each sample's neighbors
    for i in range(knn_indices.shape[0]):
        # Get indices for this sample's neighbors
        sample_neighbor_indices = knn_indices[i]
        
        # Get target values of neighbors
        neighbor_targets = y_train.iloc[sample_neighbor_indices].values
        
        # Calculate statistics
        neighbor_means.append(np.mean(neighbor_targets))
        neighbor_stds.append(np.std(neighbor_targets))
        neighbor_mins.append(np.min(neighbor_targets))
        neighbor_maxs.append(np.max(neighbor_targets))
        neighbor_ranges.append(np.max(neighbor_targets) - np.min(neighbor_targets))
    
    # Convert to arrays
    neighbor_stats['neighbor_mean'] = np.array(neighbor_means)
    neighbor_stats['neighbor_std'] = np.array(neighbor_stds)
    neighbor_stats['neighbor_min'] = np.array(neighbor_mins)
    neighbor_stats['neighbor_max'] = np.array(neighbor_maxs)
    neighbor_stats['neighbor_range'] = np.array(neighbor_ranges)
    
    return neighbor_stats