"""
Net load matching and analysis based on Professor Kazmi's suggestion
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist

def calculate_net_load(df):
    """
    Calculate net load = Load - Renewable Generation (Solar + Wind)
    """
    if all(col in df.columns for col in ['Load', 'Solar', 'Wind']):
        net_load = df['Load'] - (df['Solar'] + df['Wind'])
    elif 'Load' in df.columns:
        # If no renewable data, just use load
        net_load = df['Load']
    else:
        raise ValueError("Load column not found in dataframe")
    
    return net_load

def find_net_load_based_matches(X_train, X_test, y_train, n_matches=10):
    """
    Find matches based primarily on net load patterns
    Following DAME/FLAME concept of weighted feature matching
    """
    # Calculate net load for train and test
    net_load_train = calculate_net_load(X_train)
    net_load_test = calculate_net_load(X_test)
    
    # Create net load features (current + recent history)
    net_load_features_train = []
    net_load_features_test = []
    
    # Include current net load and recent lags
    lags = [0, 1, 2, 3, 24]  # Current, 1-3 hours ago, and same hour yesterday
    
    for lag in lags:
        if lag == 0:
            net_load_features_train.append(net_load_train.values)
            net_load_features_test.append(net_load_test.values)
        else:
            # Create lagged features
            lag_col = f'Net_Load_lag_{lag}'
            if lag_col in X_train.columns:
                net_load_features_train.append(X_train[lag_col].values)
                net_load_features_test.append(X_test[lag_col].values)
            else:
                # Create the lag if it doesn't exist
                net_load_features_train.append(net_load_train.shift(lag).fillna(net_load_train.mean()).values)
                net_load_features_test.append(net_load_test.shift(lag).fillna(net_load_test.mean()).values)
    
    # Stack features
    net_load_matrix_train = np.column_stack(net_load_features_train)
    net_load_matrix_test = np.column_stack(net_load_features_test)
    
    # Find nearest neighbors based on net load patterns
    nbrs = NearestNeighbors(n_neighbors=n_matches, metric='euclidean')
    nbrs.fit(net_load_matrix_train)
    
    distances, indices = nbrs.kneighbors(net_load_matrix_test)
    
    # Calculate net load differences and forecast errors
    results = {
        'test_index': [],
        'train_index': [],
        'net_load_diff': [],
        'forecast_error': [],
        'distance': [],
        'test_net_load': [],
        'train_net_load': [],
        'test_price': [],
        'train_price': []
    }
    
    for i in range(len(X_test)):
        test_net_load = net_load_test.iloc[i]
        test_price = y_train.iloc[i] if i < len(y_train) else np.nan
        
        for j, train_idx in enumerate(indices[i]):
            train_net_load = net_load_train.iloc[train_idx]
            train_price = y_train.iloc[train_idx]
            
            results['test_index'].append(i)
            results['train_index'].append(train_idx)
            results['net_load_diff'].append(abs(test_net_load - train_net_load))
            results['forecast_error'].append(abs(test_price - train_price) if not np.isnan(test_price) else np.nan)
            results['distance'].append(distances[i, j])
            results['test_net_load'].append(test_net_load)
            results['train_net_load'].append(train_net_load)
            results['test_price'].append(test_price)
            results['train_price'].append(train_price)
    
    return pd.DataFrame(results), distances, indices

def create_dame_flame_weights(X_train, X_test, y_train, feature_groups):
    """
    Create feature weights inspired by DAME/FLAME matching
    Different weights for different feature groups
    """
    weights = {}
    
    # Define feature importance weights based on domain knowledge
    # Higher weight = more important for matching
    weight_schema = {
        'net_load': 3.0,      # Most important
        'load': 2.5,
        'hour': 2.0,          # Time of day is important
        'renewable': 1.5,     # Solar/Wind
        'weather': 1.0,       # Temperature/Humidity
        'price_lag': 0.5,     # Less important - we want to reduce dependency
        'other': 0.1
    }
    
    # Assign weights to each feature
    for col in X_train.columns:
        col_lower = col.lower()
        
        if 'net_load' in col_lower:
            weights[col] = weight_schema['net_load']
        elif 'load' in col_lower and 'net' not in col_lower:
            weights[col] = weight_schema['load']
        elif 'hour' in col_lower or 'time' in col_lower:
            weights[col] = weight_schema['hour']
        elif 'solar' in col_lower or 'wind' in col_lower:
            weights[col] = weight_schema['renewable']
        elif 'temp' in col_lower or 'hum' in col_lower:
            weights[col] = weight_schema['weather']
        elif 'price' in col_lower:
            weights[col] = weight_schema['price_lag']
        else:
            weights[col] = weight_schema['other']
    
    return weights

def weighted_distance_matching(X_train, X_test, weights, n_neighbors=10):
    """
    Perform matching with weighted features
    """
    # Convert weights dict to array in correct order
    weight_array = np.array([weights[col] for col in X_train.columns])
    
    # Normalize weights
    weight_array = weight_array / weight_array.sum()
    
    # Apply weights to features
    X_train_weighted = X_train * np.sqrt(weight_array)
    X_test_weighted = X_test * np.sqrt(weight_array)
    
    # Find nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean')
    nbrs.fit(X_train_weighted)
    
    distances, indices = nbrs.kneighbors(X_test_weighted)
    
    return distances, indices, weight_array

def analyze_net_load_matching(X_train, X_test, y_train, y_test):
    """
    Comprehensive analysis of net load based matching
    """
    # Add net load features if not present
    net_load_train = calculate_net_load(X_train)
    net_load_test = calculate_net_load(X_test)
    
    X_train = X_train.copy()
    X_test = X_test.copy()
    
    X_train['Net_Load'] = net_load_train
    X_test['Net_Load'] = net_load_test
    
    # Create lagged net load features
    for lag in [1, 2, 3, 24]:
        X_train[f'Net_Load_lag_{lag}'] = net_load_train.shift(lag).fillna(net_load_train.mean())
        X_test[f'Net_Load_lag_{lag}'] = net_load_test.shift(lag).fillna(net_load_test.mean())
    
    # Get DAME/FLAME style weights
    weights = create_dame_flame_weights(X_train, X_test, y_train, None)
    
    # Perform weighted matching
    distances, indices, weight_array = weighted_distance_matching(X_train, X_test, weights)
    
    # Analyze results
    results = {
        'weighted_distance': distances.mean(axis=1),
        'net_load_test': net_load_test.values,
        'actual_price': y_test.values,
        'matched_price_mean': [],
        'matched_price_std': [],
        'matched_net_load_diff': []
    }
    
    for i in range(len(X_test)):
        matched_indices = indices[i]
        matched_prices = y_train.iloc[matched_indices].values
        matched_net_loads = net_load_train.iloc[matched_indices].values
        
        results['matched_price_mean'].append(np.mean(matched_prices))
        results['matched_price_std'].append(np.std(matched_prices))
        results['matched_net_load_diff'].append(
            np.mean(np.abs(net_load_test.iloc[i] - matched_net_loads))
        )
    
    results_df = pd.DataFrame(results)
    
    # Calculate forecast error
    results_df['forecast_error'] = np.abs(
        results_df['actual_price'] - results_df['matched_price_mean']
    )
    
    return results_df, weights, weight_array

def plot_net_load_analysis(results_df, save_path='net_load_analysis.png'):
    """
    Plot net load difference vs forecast error as suggested by Professor
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Net load difference vs forecast error
    ax1 = axes[0, 0]
    ax1.scatter(results_df['matched_net_load_diff'], 
                results_df['forecast_error'], alpha=0.5)
    ax1.set_xlabel('Net Load Difference (MW)')
    ax1.set_ylabel('Forecast Error (€/MWh)')
    ax1.set_title('Net Load Difference vs Forecast Error')
    
    # Add regression line
    z = np.polyfit(results_df['matched_net_load_diff'], 
                   results_df['forecast_error'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(results_df['matched_net_load_diff'].min(),
                        results_df['matched_net_load_diff'].max(), 100)
    ax1.plot(x_line, p(x_line), "r--", alpha=0.8)
    
    corr = np.corrcoef(results_df['matched_net_load_diff'], 
                       results_df['forecast_error'])[0, 1]
    ax1.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
            transform=ax1.transAxes, verticalalignment='top')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Weighted distance vs forecast error
    ax2 = axes[0, 1]
    ax2.scatter(results_df['weighted_distance'], 
                results_df['forecast_error'], alpha=0.5)
    ax2.set_xlabel('Weighted Distance')
    ax2.set_ylabel('Forecast Error (€/MWh)')
    ax2.set_title('Weighted Distance vs Forecast Error')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Net load difference vs price uncertainty
    ax3 = axes[1, 0]
    ax3.scatter(results_df['matched_net_load_diff'], 
                results_df['matched_price_std'], alpha=0.5)
    ax3.set_xlabel('Net Load Difference (MW)')
    ax3.set_ylabel('Price Std of Matches (€/MWh)')
    ax3.set_title('Net Load Difference vs Price Uncertainty')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Distribution of net load differences
    ax4 = axes[1, 1]
    ax4.hist(results_df['matched_net_load_diff'], bins=30, alpha=0.7)
    ax4.set_xlabel('Net Load Difference (MW)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Distribution of Net Load Differences')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig