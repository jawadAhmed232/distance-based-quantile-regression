"""
Hybrid uncertainty model that combines multiple approaches
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

class HybridUncertaintyQuantileRegressor:
    """
    A hybrid approach that:
    1. Uses isolation forest to detect anomalous conditions
    2. Trains separate models for normal vs anomalous conditions
    3. Explicitly models uncertainty as a target
    """
    
    def __init__(self, quantiles=[0.1, 0.9], anomaly_threshold=0.1):
        self.quantiles = quantiles
        self.anomaly_threshold = anomaly_threshold
        self.models_normal = {}
        self.models_anomaly = {}
        self.uncertainty_model = None
        self.isolation_forest = None
        self.scaler = StandardScaler()
        self.feature_importance = {}
        
    def create_uncertainty_target(self, X, y, n_neighbors=10):
        """
        Create an explicit uncertainty target based on local price variability
        """
        from sklearn.neighbors import NearestNeighbors
        
        # Handle NaN values
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Find neighbors
        nbrs = NearestNeighbors(n_neighbors=n_neighbors)
        nbrs.fit(X_clean)
        distances, indices = nbrs.kneighbors(X_clean)
        
        # Calculate local price variability
        uncertainty_scores = []
        for i in range(len(X)):
            neighbor_prices = y[indices[i]]
            # Uncertainty = std of neighbor prices weighted by distance
            weights = 1 / (distances[i] + 1e-6)
            weights = weights / weights.sum()
            
            price_std = np.sqrt(np.average((neighbor_prices - np.mean(neighbor_prices))**2, weights=weights))
            uncertainty_scores.append(price_std)
        
        return np.array(uncertainty_scores)
    
    def detect_anomalies(self, X):
        """
        Use Isolation Forest to detect anomalous market conditions
        """
        # Select features that indicate unusual conditions
        anomaly_features = []
        
        for col in X.columns:
            if any(term in col.lower() for term in ['distance', 'extreme', 'anomaly', 'volatility']):
                anomaly_features.append(col)
        
        if anomaly_features:
            X_anomaly = X[anomaly_features]
        else:
            X_anomaly = X
        
        # Handle NaN values
        X_anomaly_clean = X_anomaly.fillna(0)
        
        # Fit isolation forest
        self.isolation_forest = IsolationForest(
            contamination=self.anomaly_threshold,
            random_state=42
        )
        
        anomaly_labels = self.isolation_forest.fit_predict(X_anomaly_clean)
        # Convert to binary: 1 = normal, 0 = anomaly
        return (anomaly_labels == 1).astype(int)
    
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """
        Fit the hybrid model
        """
        print("Training Hybrid Uncertainty Quantile Regressor...")
        
        # Handle any NaN values in the input
        X_train_clean = X_train.fillna(0)
        
        # 1. Create uncertainty target
        print("Creating uncertainty targets...")
        uncertainty_train = self.create_uncertainty_target(X_train_clean.values, y_train.values)
        
        # 2. Train uncertainty prediction model
        print("Training uncertainty model...")
        self.uncertainty_model = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42
        )
        self.uncertainty_model.fit(X_train_clean, uncertainty_train)
        
        # 3. Detect anomalies
        print("Detecting anomalous conditions...")
        is_normal = self.detect_anomalies(X_train_clean)
        
        # 4. Split data
        X_normal = X_train_clean[is_normal == 1]
        y_normal = y_train[is_normal == 1]
        X_anomaly = X_train_clean[is_normal == 0]
        y_anomaly = y_train[is_normal == 0]
        
        print(f"Normal samples: {len(X_normal)}, Anomalous samples: {len(X_anomaly)}")
        
        # 5. Train separate quantile models
        for q in self.quantiles:
            print(f"Training quantile {q}...")
            
            # Model for normal conditions
            if len(X_normal) > 50:
                params_normal = {
                    'objective': 'quantile',
                    'alpha': q,
                    'metric': 'quantile',
                    'num_leaves': 31,
                    'learning_rate': 0.05,
                    'verbose': -1
                }
                train_data_normal = lgb.Dataset(X_normal, label=y_normal)
                self.models_normal[q] = lgb.train(
                    params_normal,
                    train_data_normal,
                    num_boost_round=100,
                    callbacks=[lgb.log_evaluation(0)]
                )
                
                # Store feature importance
                importance = self.models_normal[q].feature_importance(importance_type='gain')
                self.feature_importance[f'normal_{q}'] = pd.DataFrame({
                    'feature': X_normal.columns,
                    'importance': importance
                }).sort_values('importance', ascending=False)
            
            # Model for anomalous conditions (if enough samples)
            if len(X_anomaly) > 50:
                params_anomaly = {
                    'objective': 'quantile',
                    'alpha': q,
                    'metric': 'quantile',
                    'num_leaves': 31,
                    'learning_rate': 0.05,
                    'verbose': -1,
                    'min_data_in_leaf': 5  # Lower threshold for sparse anomaly data
                }
                train_data_anomaly = lgb.Dataset(X_anomaly, label=y_anomaly)
                self.models_anomaly[q] = lgb.train(
                    params_anomaly,
                    train_data_anomaly,
                    num_boost_round=100,
                    callbacks=[lgb.log_evaluation(0)]
                )
                
                # Store feature importance
                importance = self.models_anomaly[q].feature_importance(importance_type='gain')
                self.feature_importance[f'anomaly_{q}'] = pd.DataFrame({
                    'feature': X_anomaly.columns,
                    'importance': importance
                }).sort_values('importance', ascending=False)
        
        # Store uncertainty model feature importance
        if hasattr(self.uncertainty_model, 'feature_importances_'):
            self.feature_importance['uncertainty'] = pd.DataFrame({
                'feature': X_train_clean.columns,
                'importance': self.uncertainty_model.feature_importances_
            }).sort_values('importance', ascending=False)
    
    def predict(self, X_test):
        """
        Make predictions using the appropriate model based on anomaly detection
        """
        # Handle NaN values
        X_test_clean = X_test.fillna(0)
        
        # 1. Predict uncertainty
        predicted_uncertainty = self.uncertainty_model.predict(X_test_clean)
        
        # 2. Detect if test samples are anomalous
        if self.isolation_forest is not None:
            anomaly_features = []
            for col in X_test_clean.columns:
                if any(term in col.lower() for term in ['distance', 'extreme', 'anomaly', 'volatility']):
                    anomaly_features.append(col)
            
            if anomaly_features:
                X_anomaly_test = X_test_clean[anomaly_features]
            else:
                X_anomaly_test = X_test_clean
                
            is_anomaly = (self.isolation_forest.predict(X_anomaly_test) == -1)
        else:
            is_anomaly = np.zeros(len(X_test_clean), dtype=bool)
        
        # 3. Make predictions
        predictions = {}
        
        for q in self.quantiles:
            preds = np.zeros(len(X_test_clean))
            
            # Normal samples
            normal_mask = ~is_anomaly
            if normal_mask.any() and q in self.models_normal:
                preds[normal_mask] = self.models_normal[q].predict(
                    X_test_clean[normal_mask],
                    num_iteration=self.models_normal[q].best_iteration
                )
            
            # Anomalous samples
            if is_anomaly.any() and q in self.models_anomaly:
                preds[is_anomaly] = self.models_anomaly[q].predict(
                    X_test_clean[is_anomaly],
                    num_iteration=self.models_anomaly[q].best_iteration
                )
            elif is_anomaly.any() and q in self.models_normal:
                # Fallback to normal model with uncertainty adjustment
                base_pred = self.models_normal[q].predict(
                    X_test_clean[is_anomaly],
                    num_iteration=self.models_normal[q].best_iteration
                )
                # Widen intervals for anomalies
                if q < 0.5:
                    preds[is_anomaly] = base_pred - predicted_uncertainty[is_anomaly]
                else:
                    preds[is_anomaly] = base_pred + predicted_uncertainty[is_anomaly]
            
            predictions[q] = preds
        
        # Add uncertainty and anomaly info
        predictions['predicted_uncertainty'] = predicted_uncertainty
        predictions['is_anomaly'] = is_anomaly.astype(int)
        
        return predictions
    
    def predict_interval(self, X_test):
        """Get prediction intervals"""
        predictions = self.predict(X_test)
        lower = predictions[min(self.quantiles)]
        upper = predictions[max(self.quantiles)]
        
        # Adjust intervals based on predicted uncertainty
        uncertainty = predictions['predicted_uncertainty']
        interval_width = upper - lower
        
        # If predicted uncertainty is high, widen the interval
        uncertainty_normalized = (uncertainty - uncertainty.min()) / (uncertainty.max() - uncertainty.min() + 1e-6)
        width_multiplier = 1 + 0.5 * uncertainty_normalized  # Up to 50% wider for high uncertainty
        
        adjusted_width = interval_width * width_multiplier
        center = (upper + lower) / 2
        
        lower_adjusted = center - adjusted_width / 2
        upper_adjusted = center + adjusted_width / 2
        
        return lower_adjusted, upper_adjusted
    
    def get_feature_importance(self, quantile=None):
        """Get feature importance for specified quantile or model type"""
        if quantile is not None:
            # Return normal model importance for the specified quantile
            normal_key = f'normal_{quantile}'
            if normal_key in self.feature_importance:
                return self.feature_importance[normal_key]
            # If no normal model, try anomaly model
            anomaly_key = f'anomaly_{quantile}'
            if anomaly_key in self.feature_importance:
                return self.feature_importance[anomaly_key]
        elif 'uncertainty' in self.feature_importance:
            # Return uncertainty model importance if no quantile specified
            return self.feature_importance['uncertainty']
        
        # Return first available importance if nothing specific found
        if self.feature_importance:
            return list(self.feature_importance.values())[0]
        
        return None