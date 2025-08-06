import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
import lightgbm as lgb

def combine_features(X, distance_features, neighbor_stats=None, enhanced_distance_features=None):
    """Combine original features with distance-based features"""
    # Convert distance features dict to DataFrame
    distance_df = pd.DataFrame(distance_features, index=X.index)
    
    # Combine with original features
    X_combined = pd.concat([X, distance_df], axis=1)
    
    # Add neighbor statistics if provided
    if neighbor_stats is not None:
        neighbor_df = pd.DataFrame(neighbor_stats, index=X.index)
        X_combined = pd.concat([X_combined, neighbor_df], axis=1)
    
    # Add enhanced distance features if provided
    if enhanced_distance_features is not None:
        enhanced_df = pd.DataFrame(enhanced_distance_features, index=X.index)
        X_combined = pd.concat([X_combined, enhanced_df], axis=1)
    
    # Add interaction terms
    X_combined['distance_x_hour'] = X_combined['mean_distance'] * X_combined['hour']
    X_combined['distance_x_load'] = X_combined['mean_distance'] * X_combined.get('Load', 0)
    X_combined['distance_x_temp'] = X_combined['mean_distance'] * X_combined.get('Temp', 0)
    
    # Add squared distance terms
    X_combined['mean_distance_squared'] = X_combined['mean_distance'] ** 2
    X_combined['log_distance_squared'] = X_combined['log_mean_distance'] ** 2
    
    return X_combined

class DistanceBasedQuantileRegressor:
    def __init__(self, quantiles=[0.1, 0.9], model_type='lightgbm', distance_weight=0.1):
        self.quantiles = quantiles
        self.model_type = model_type
        self.models = {}
        self.feature_importance = {}
        self.distance_weight = distance_weight  # Weight for distance-based penalty
        
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train quantile regression models"""
        
        for q in self.quantiles:
            print(f"Training quantile {q}...")
            
            if self.model_type == 'lightgbm':
                # LightGBM with quantile loss
                params = {
                    'objective': 'quantile',
                    'alpha': q,
                    'metric': 'quantile',
                    'num_leaves': 31,
                    'learning_rate': 0.05,
                    'feature_fraction': 0.9,
                    'bagging_fraction': 0.8,
                    'bagging_freq': 5,
                    'verbose': -1,
                    'min_data_in_leaf': 20,  # Prevent overfitting to price patterns
                    'lambda_l1': 0.1,  # Add regularization
                    'lambda_l2': 0.1
                }
                
                # If distance features are available, boost their importance
                if 'mean_distance' in X_train.columns:
                    # Get indices of distance-related features
                    distance_feature_indices = [
                        i for i, col in enumerate(X_train.columns) 
                        if 'distance' in col or 'uncertainty' in col or 'neighbor' in col
                    ]
                    
                    # Create feature importance initialization
                    feature_importance_init = np.ones(len(X_train.columns))
                    # Boost distance features
                    for idx in distance_feature_indices:
                        feature_importance_init[idx] = 2.0  # Double importance
                    
                    # Normalize
                    feature_importance_init = feature_importance_init / feature_importance_init.sum()
                
                train_data = lgb.Dataset(X_train, label=y_train)
                
                if X_val is not None and y_val is not None:
                    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
                    self.models[q] = lgb.train(
                        params,
                        train_data,
                        valid_sets=[val_data],
                        num_boost_round=100,
                        callbacks=[lgb.early_stopping(stopping_rounds=10), lgb.log_evaluation(0)]
                    )
                else:
                    self.models[q] = lgb.train(
                        params,
                        train_data,
                        num_boost_round=100,
                        callbacks=[lgb.log_evaluation(0)]
                    )
                
                # Store feature importance
                importance = self.models[q].feature_importance(importance_type='gain')
                self.feature_importance[q] = pd.DataFrame({
                    'feature': X_train.columns,
                    'importance': importance
                }).sort_values('importance', ascending=False)
                
            elif self.model_type == 'sklearn':
                # Sklearn QuantileRegressor
                self.models[q] = QuantileRegressor(quantile=q, alpha=0.01, solver='highs')
                self.models[q].fit(X_train, y_train)
                
            elif self.model_type == 'gbm':
                # Gradient Boosting with quantile loss
                self.models[q] = GradientBoostingRegressor(
                    loss='quantile',
                    alpha=q,
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=3,
                    random_state=42
                )
                self.models[q].fit(X_train, y_train)
    
    def predict(self, X_test):
        """Predict quantiles for test data"""
        predictions = {}
        
        for q in self.quantiles:
            if self.model_type == 'lightgbm':
                predictions[q] = self.models[q].predict(X_test, num_iteration=self.models[q].best_iteration)
            else:
                predictions[q] = self.models[q].predict(X_test)
        
        return predictions
    
    def predict_interval(self, X_test):
        """Predict prediction interval"""
        predictions = self.predict(X_test)
        
        lower = predictions[min(self.quantiles)]
        upper = predictions[max(self.quantiles)]
        
        return lower, upper
    
    def get_feature_importance(self, quantile=None):
        """Get feature importance for specified quantile"""
        if quantile:
            return self.feature_importance.get(quantile)
        return self.feature_importance