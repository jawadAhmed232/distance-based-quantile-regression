import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def pinball_loss(y_true, y_pred, quantile):
    """Calculate pinball loss for quantile predictions"""
    diff = y_true - y_pred
    loss = np.where(diff >= 0, quantile * diff, (quantile - 1) * diff)
    return np.mean(loss)

def coverage_rate(y_true, lower, upper):
    """Calculate coverage rate of prediction intervals"""
    return np.mean((y_true >= lower) & (y_true <= upper))

def interval_width(lower, upper):
    """Calculate average interval width"""
    return np.mean(upper - lower)

def evaluate_predictions(y_true, lower, upper, quantiles=[0.1, 0.9]):
    """Comprehensive evaluation of quantile predictions"""
    results = {
        'coverage_rate': coverage_rate(y_true, lower, upper),
        'avg_interval_width': interval_width(lower, upper),
        'relative_width': interval_width(lower, upper) / np.mean(y_true),
        'lower_pinball': pinball_loss(y_true, lower, quantiles[0]),
        'upper_pinball': pinball_loss(y_true, upper, quantiles[1])
    }
    
    # Check for interval crossing
    results['crossing_rate'] = np.mean(lower > upper)
    
    # Coverage by hour (for electricity data)
    if hasattr(y_true, 'index'):
        hourly_coverage = pd.DataFrame({
            'hour': y_true.index.hour,
            'covered': (y_true >= lower) & (y_true <= upper)
        }).groupby('hour')['covered'].mean()
        results['hourly_coverage'] = hourly_coverage
    
    return results

def plot_predictions(y_true, lower, upper, distance_features=None, sample_size=168):
    """Visualize predictions and intervals"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Sample data for visualization
    idx = slice(0, min(sample_size, len(y_true)))
    
    # Plot 1: Predictions vs actual
    ax1 = axes[0]
    x = np.arange(len(y_true[idx]))
    ax1.plot(x, y_true.iloc[idx].values, 'k-', label='Actual', linewidth=1)
    ax1.fill_between(x, lower[idx], upper[idx], alpha=0.3, label='80% PI')
    ax1.set_ylabel('Price')
    ax1.set_title('Predictions vs Actual')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Interval width over time
    ax2 = axes[1]
    widths = upper[idx] - lower[idx]
    ax2.plot(x, widths, 'b-', linewidth=1)
    ax2.set_ylabel('Interval Width')
    ax2.set_title('Prediction Interval Width')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Distance vs interval width (if distance features provided)
    if distance_features is not None:
        ax3 = axes[2]
        ax3.scatter(distance_features['mean_distance'][idx], widths, alpha=0.5)
        ax3.set_xlabel('Mean Distance to Neighbors')
        ax3.set_ylabel('Interval Width')
        ax3.set_title('Distance vs Interval Width Relationship')
        ax3.grid(True, alpha=0.3)
        
        # Add correlation
        corr = np.corrcoef(distance_features['mean_distance'][idx], widths)[0, 1]
        ax3.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
                transform=ax3.transAxes, verticalalignment='top')
    
    plt.tight_layout()
    return fig

def analyze_feature_importance(model, feature_names):
    """Analyze and plot feature importance"""
    if hasattr(model, 'get_feature_importance'):
        n_quantiles = len(model.quantiles)
        
        # Create appropriate subplot layout
        if n_quantiles <= 2:
            fig, axes = plt.subplots(1, n_quantiles, figsize=(14, 6))
            if n_quantiles == 1:
                axes = [axes]
        elif n_quantiles <= 4:
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))
            axes = axes.ravel()
        elif n_quantiles <= 6:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            axes = axes.ravel()
        else:
            fig, axes = plt.subplots(3, 3, figsize=(18, 16))
            axes = axes.ravel()
        
        for i, q in enumerate(model.quantiles):
            importance_df = model.get_feature_importance(q)
            if importance_df is not None:
                # Get top 20 features
                top_features = importance_df.head(20)
                
                ax = axes[i]
                ax.barh(range(len(top_features)), top_features['importance'])
                ax.set_yticks(range(len(top_features)))
                ax.set_yticklabels(top_features['feature'])
                ax.set_xlabel('Importance')
                ax.set_title(f'Feature Importance - Quantile {q}')
                ax.grid(True, alpha=0.3)
                
                # Highlight distance features
                distance_features = [f for f in top_features['feature'] if 'distance' in f]
                for j, feature in enumerate(top_features['feature']):
                    if feature in distance_features:
                        ax.get_yticklabels()[j].set_color('red')
                        ax.get_yticklabels()[j].set_weight('bold')
        
        # Hide unused subplots
        for i in range(n_quantiles, len(axes)):
            if i < len(axes):
                axes[i].set_visible(False)
        
        plt.tight_layout()
        return fig
    return None