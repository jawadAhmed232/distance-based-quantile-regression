import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Import modules
from data_preprocessing import (
    load_data, prepare_features, split_data, scale_features
)
from matching import (
    compute_distance_features, get_target_statistics_from_neighbors
)
from quantile_regression import (
    combine_features, DistanceBasedQuantileRegressor
)
from evaluation import (
    evaluate_predictions, plot_predictions, analyze_feature_importance
)
import config

def main():
    """Main pipeline for distance-based quantile regression"""
    
    print("=== Distance-Based Quantile Regression ===")
    print(f"Started at: {datetime.now()}")
    
    # Convert config module to dict
    config_dict = {k: v for k, v in config.__dict__.items() if not k.startswith('__')}
    
    # 1. Load and prepare data
    print("\n1. Loading data...")
    df = load_data(config_dict['DATA_PATH'])
    print(f"   Loaded {len(df)} rows")
    
    # 2. Feature engineering
    print("\n2. Creating features...")
    df_features = prepare_features(df, config_dict)
    print(f"   Created {len(df_features.columns)} features")
    
    # 3. Train/test split
    print("\n3. Splitting data...")
    X_train, y_train, X_test, y_test = split_data(df_features, config_dict)
    print(f"   Train: {len(X_train)} samples")
    print(f"   Test: {len(X_test)} samples")
    
    # 4. Scale features
    print("\n4. Scaling features...")
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, method=config_dict['SCALING']
    )
    
    # 5. Compute distance features
    print("\n5. Computing distance features...")
    distance_features_train, knn_indices_train, gm_neighbor_stats_train = compute_distance_features(
        X_train_scaled, X_train_scaled, config_dict, y_train
    )
    distance_features_test, knn_indices_test, gm_neighbor_stats_test = compute_distance_features(
        X_train_scaled, X_test_scaled, config_dict, y_train
    )
    
    # 6. Get neighbor statistics
    print("\n6. Computing neighbor statistics...")
    neighbor_stats_train = get_target_statistics_from_neighbors(y_train, knn_indices_train)
    neighbor_stats_test = get_target_statistics_from_neighbors(y_train, knn_indices_test)
    
    # Merge GM neighbor stats if available
    if gm_neighbor_stats_train:
        neighbor_stats_train.update(gm_neighbor_stats_train)
    if gm_neighbor_stats_test:
        neighbor_stats_test.update(gm_neighbor_stats_test)
    
    # 6.5 Create enhanced distance features
    print("\n6.5. Creating enhanced distance features...")
    try:
        from enhanced_distance_features import create_enhanced_distance_features, add_lagged_distance_features
        from extreme_distance_handling import create_extreme_distance_features, weight_features_by_distance
        
        # Enhanced distance features
        enhanced_train = create_enhanced_distance_features(
            distance_features_train, X_train_scaled, neighbor_stats_train
        )
        enhanced_test = create_enhanced_distance_features(
            distance_features_test, X_test_scaled, neighbor_stats_test
        )
        
        # Add lagged features
        lagged_test = add_lagged_distance_features(enhanced_test)
        enhanced_test.update(lagged_test)
        lagged_train = add_lagged_distance_features(enhanced_train)
        enhanced_train.update(lagged_train)
        
        # Extreme distance features
        extreme_train = create_extreme_distance_features(
            distance_features_train, neighbor_stats_train, X_train_scaled
        )
        extreme_test = create_extreme_distance_features(
            distance_features_test, neighbor_stats_test, X_test_scaled
        )
        
        # Merge all enhanced features
        enhanced_train.update(extreme_train)
        enhanced_test.update(extreme_test)
        
        print(f"   Added {len(enhanced_train)} enhanced distance features")
    except ImportError as e:
        print(f"   Enhanced distance features module not found: {e}")
        enhanced_train = None
        enhanced_test = None
    
    # 7. Combine features
    print("\n7. Combining features...")
    X_train_combined = combine_features(
        X_train_scaled, distance_features_train, neighbor_stats_train, enhanced_train
    )
    X_test_combined = combine_features(
        X_test_scaled, distance_features_test, neighbor_stats_test, enhanced_test
    )
    
    # 7.5 Add weighted features
    if enhanced_train is not None:
        try:
            # Create distance-weighted versions of key features
            weighted_train = weight_features_by_distance(X_train_combined, distance_features_train)
            weighted_test = weight_features_by_distance(X_test_combined, distance_features_test)
            
            # Add to combined features
            for feat_name, feat_values in weighted_train.items():
                X_train_combined[feat_name] = feat_values
            for feat_name, feat_values in weighted_test.items():
                X_test_combined[feat_name] = feat_values
                
            print(f"   Added {len(weighted_train)} distance-weighted features")
        except Exception as e:
            print(f"   Error creating weighted features: {e}")
    
    print(f"   Final feature count: {len(X_train_combined.columns)}")
    
    # 8. Train quantile regression
    print("\n8. Training quantile regression models...")
    
    # Check if we should use hybrid model
    use_hybrid = config_dict.get('USE_HYBRID_MODEL', False)
    
    if use_hybrid:
        print("Using Hybrid Uncertainty Model...")
        from hybrid_uncertainty_model import HybridUncertaintyQuantileRegressor
        model = HybridUncertaintyQuantileRegressor(
            quantiles=config_dict['QUANTILES'],
            anomaly_threshold=0.1
        )
    else:
        print("Using Standard Distance-Based Model...")
        model = DistanceBasedQuantileRegressor(
            quantiles=config_dict['QUANTILES'],
            model_type='lightgbm'
        )
    
    # Use validation split for early stopping
    val_size = int(0.2 * len(X_train_combined))
    X_val = X_train_combined[-val_size:]
    y_val = y_train[-val_size:]
    X_train_final = X_train_combined[:-val_size]
    y_train_final = y_train[:-val_size]
    
    model.fit(X_train_final, y_train_final, X_val, y_val)
    
    # 9. Make predictions
    print("\n9. Making predictions...")
    
    if use_hybrid:
        # Hybrid model returns dict with predictions and metadata
        predictions_dict = model.predict(X_test_combined)
        all_predictions = {k: v for k, v in predictions_dict.items() 
                          if k not in ['predicted_uncertainty', 'is_anomaly']}
        lower, upper = model.predict_interval(X_test_combined)
        
        # Store additional info
        predicted_uncertainty = predictions_dict['predicted_uncertainty']
        is_anomaly = predictions_dict['is_anomaly']
    else:
        # Standard model
        all_predictions = model.predict(X_test_combined)
        lower, upper = model.predict_interval(X_test_combined)
        predicted_uncertainty = None
        is_anomaly = None
    
    # 10. Evaluate
    print("\n10. Evaluating predictions...")
    results = evaluate_predictions(y_test, lower, upper, config_dict['QUANTILES'])
    
    print("\n=== Results ===")
    print(f"Coverage Rate: {results['coverage_rate']:.3f} (target: {config_dict['COVERAGE_TARGET']})")
    print(f"Average Interval Width: {results['avg_interval_width']:.2f}")
    print(f"Relative Width: {results['relative_width']:.3f}")
    print(f"Lower Pinball Loss: {results['lower_pinball']:.3f}")
    print(f"Upper Pinball Loss: {results['upper_pinball']:.3f}")
    
    # Check distance feature importance
    print("\n=== Distance Feature Analysis ===")
    for q in config_dict['QUANTILES']:
        importance_df = model.get_feature_importance(q)
        if importance_df is not None:
            # Find all distance-related features
            distance_features = importance_df[importance_df['feature'].str.contains('distance')]
            total_distance_importance = distance_features['importance'].sum()
            total_importance = importance_df['importance'].sum()
            distance_importance_pct = (total_distance_importance / total_importance) * 100
            
            print(f"\nQuantile {q}:")
            print(f"  Total distance feature importance: {distance_importance_pct:.2f}%")
            print(f"  Top distance features:")
            for _, row in distance_features.head(5).iterrows():
                print(f"    {row['feature']}: {row['importance']:.2f}")
    
    # 11. Visualizations
    print("\n11. Creating visualizations...")
    
    # Prediction plot
    fig1 = plot_predictions(y_test, lower, upper, distance_features_test)
    fig1.savefig('predictions.png', dpi=300, bbox_inches='tight')
    
    # Feature importance
    fig2 = analyze_feature_importance(model, X_train_combined.columns)
    if fig2:
        fig2.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    
    # Distance analysis
    fig3, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(distance_features_test['mean_distance'], 
               upper - lower, alpha=0.5)
    ax.set_xlabel('Mean Distance to Neighbors')
    ax.set_ylabel('Interval Width')
    ax.set_title('Distance vs Interval Width')
    
    # Add regression line
    z = np.polyfit(distance_features_test['mean_distance'], upper - lower, 1)
    p = np.poly1d(z)
    ax.plot(distance_features_test['mean_distance'], 
            p(distance_features_test['mean_distance']), 
            "r--", alpha=0.8)
    
    corr = np.corrcoef(distance_features_test['mean_distance'], upper - lower)[0, 1]
    ax.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
            transform=ax.transAxes, verticalalignment='top')
    
    fig3.savefig('distance_analysis.png', dpi=300, bbox_inches='tight')
    
    # Save results with ALL quantile predictions
    results_data = {
        'Date': y_test.index,
        'actual': y_test.values
    }
    
    # Add all quantile predictions
    for q in config_dict['QUANTILES']:
        results_data[f'q{int(q*100)}'] = all_predictions[q]
    
    # Add interval width and distance features
    results_data['interval_width'] = upper - lower
    results_data['mean_distance'] = distance_features_test['mean_distance']
    results_data['min_distance'] = distance_features_test['min_distance']
    results_data['max_distance'] = distance_features_test['max_distance']
    results_data['covered'] = (y_test >= lower) & (y_test <= upper)
    
    # Add hybrid model specific outputs if available
    if predicted_uncertainty is not None:
        results_data['predicted_uncertainty'] = predicted_uncertainty
        results_data['is_anomaly'] = is_anomaly
    
    results_df = pd.DataFrame(results_data)
    
    # Save with appropriate filename
    if use_hybrid:
        results_df.to_csv('results_hybrid_model.csv', index=False)
        print(f"Results saved to: results_hybrid_model.csv")
    else:
        results_df.to_csv('results_all_quantiles.csv', index=False)
        print(f"Results saved to: results_all_quantiles.csv")
    
    # 11.5 Net Load Analysis (Professor Kazmi's suggestion)
    print("\n11.5. Performing Net Load Analysis...")
    try:
        from net_load_matching import analyze_net_load_matching, plot_net_load_analysis
        
        # Perform net load based analysis
        net_load_results, feature_weights, weight_array = analyze_net_load_matching(
            X_train, X_test, y_train, y_test
        )
        
        # Plot analysis
        fig_net_load = plot_net_load_analysis(net_load_results)
        
        # Print key insights
        print("\n=== Net Load Analysis Results ===")
        corr_nl_error = np.corrcoef(net_load_results['matched_net_load_diff'], 
                                    net_load_results['forecast_error'])[0, 1]
        print(f"Correlation (Net Load Diff vs Forecast Error): {corr_nl_error:.3f}")
        
        # Show top weighted features
        print("\nTop 10 Features by DAME/FLAME Weights:")
        weight_df = pd.DataFrame({
            'feature': X_train.columns,
            'weight': [feature_weights[col] for col in X_train.columns]
        }).sort_values('weight', ascending=False)
        print(weight_df.head(10))
        
        # Save net load results
        net_load_results.to_csv('net_load_analysis_results.csv', index=False)
        
    except Exception as e:
        print(f"Error in net load analysis: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n=== Pipeline Complete ===")
    print(f"Results saved to: results_all_quantiles.csv")
    print(f"Net load analysis saved to: net_load_analysis_results.csv")
    print(f"Plots saved to: predictions.png, feature_importance.png, distance_analysis.png, net_load_analysis.png")
    
    return model, results, results_df

if __name__ == "__main__":
    model, results, results_df = main()