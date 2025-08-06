import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from statsmodels.robust import mad
import warnings
warnings.filterwarnings('ignore')

class MedianScaler:
    """Median scaler from Niels' code"""
    def __init__(self):
        self.fitted = False
        
    def fit(self, data):
        # Convert to numpy array if it's a DataFrame
        if hasattr(data, 'values'):
            data_array = data.values
        else:
            data_array = data
            
        self.median = np.median(data_array, axis=0)
        self.mad = mad(data_array, axis=0)
        self.fitted = True
        return self
        
    def transform(self, data):
        # Convert to numpy array if it's a DataFrame
        if hasattr(data, 'values'):
            data_array = data.values
        else:
            data_array = data
            
        transformed_data = np.zeros_like(data_array)
        for i in range(data_array.shape[1]):
            if self.mad[i] == 0 or np.isclose(self.mad[i], 0):
                transformed_data[:, i] = 0
            else:
                transformed_data[:, i] = (data_array[:, i] - self.median[i]) / self.mad[i]
        return transformed_data
        
    def fit_transform(self, data):
        self.fit(data)
        return self.transform(data)

class AsinhScaler(MedianScaler):
    """Asinh (Invariant) scaler from Niels' code"""
    def transform(self, data):
        transformed_data = super().transform(data)
        return np.arcsinh(transformed_data)
        
    def inverse_transform(self, data):
        transformed_data = np.sinh(data)
        # Inverse median scaling
        for i in range(data.shape[1]):
            transformed_data[:, i] = transformed_data[:, i] * self.mad[i] + self.median[i]
        return transformed_data

def load_data(filepath):
    """Load and parse the CSV data"""
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    return df

def create_lag_features(df, config):
    """Create lagged features for all variables"""
    feature_df = df.copy()
    
    # Price lags
    for lag in range(1, config['PRICE_LAGS'] + 1):
        feature_df[f'Price_lag_{lag}'] = df['Price'].shift(lag)
    
    # Load lags (important for electricity demand patterns)
    for lag in range(1, config['LOAD_LAGS'] + 1):
        feature_df[f'Load_lag_{lag}'] = df['Load'].shift(lag)
    
    # Weather lags
    for lag in range(1, config['WEATHER_LAGS'] + 1):
        feature_df[f'Temp_lag_{lag}'] = df['Temp'].shift(lag)
        feature_df[f'Hum_lag_{lag}'] = df['Hum'].shift(lag)
    
    # Weekly lags (same hour previous week)
    if config['INCLUDE_WEEKLY_LAG']:
        feature_df['Price_week_lag'] = df['Price'].shift(24 * 7)
        feature_df['Load_week_lag'] = df['Load'].shift(24 * 7)
    
    return feature_df

def create_calendar_features(df):
    """Add calendar-based features"""
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek
    df['month'] = df.index.month
    
    # Cyclical encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Weekend indicator
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    return df

def prepare_features(df, config):
    """Main feature preparation pipeline"""
    # Create lag features
    df = create_lag_features(df, config)
    
    # Add calendar features
    df = create_calendar_features(df)
    
    # Remove rows with NaN (due to lagging)
    df = df.dropna()
    
    return df

def split_data(df, config):
    """Split into train and test sets"""
    train = df[df.index <= config['TRAIN_END']]
    test = df[(df.index >= config['TEST_START']) & (df.index <= config['TEST_END'])]
    
    # Separate features and target
    feature_cols = [col for col in df.columns if col != config['TARGET']]
    
    X_train = train[feature_cols]
    y_train = train[config['TARGET']]
    X_test = test[feature_cols]
    y_test = test[config['TARGET']]
    
    return X_train, y_train, X_test, y_test

def scale_features(X_train, X_test, method='standard'):
    """Scale features using specified method"""
    if method is None:
        return X_train, X_test, None
    
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    elif method == 'robust':
        scaler = RobustScaler()
    elif method == 'asinh':
        scaler = AsinhScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        index=X_train.index,
        columns=X_train.columns
    )
    
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        index=X_test.index,
        columns=X_test.columns
    )
    
    return X_train_scaled, X_test_scaled, scaler