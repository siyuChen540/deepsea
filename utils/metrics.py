"""
Evaluation Metrics for PFT Retrieval

Standard metrics used in ocean color remote sensing validation.
"""

import numpy as np
from typing import Dict, Tuple


def log_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Log-transformed RMSE (standard in ocean color)."""
    log_pred = np.log10(np.clip(pred, 1e-6, None))
    log_target = np.log10(np.clip(target, 1e-6, None))
    return np.sqrt(np.mean((log_pred - log_target) ** 2))


def median_absolute_percentage_error(pred: np.ndarray, target: np.ndarray) -> float:
    """Median Absolute Percentage Error."""
    nonzero = np.abs(target) > 1e-8
    if nonzero.sum() == 0:
        return float('nan')
    return np.median(np.abs((pred[nonzero] - target[nonzero]) / target[nonzero])) * 100


def regression_slope_intercept(
    pred: np.ndarray, target: np.ndarray
) -> Tuple[float, float]:
    """Compute Type-II (major axis) regression slope and intercept."""
    from scipy import stats
    slope, intercept, r_value, p_value, std_err = stats.linregress(target, pred)
    return slope, intercept


def compute_all_metrics(
    pred: np.ndarray, target: np.ndarray
) -> Dict[str, float]:
    """Compute comprehensive regression metrics."""
    metrics = {}
    
    # Basic metrics
    metrics['n'] = len(pred)
    metrics['rmse'] = np.sqrt(np.mean((pred - target) ** 2))
    metrics['mae'] = np.mean(np.abs(pred - target))
    metrics['bias'] = np.mean(pred - target)
    
    # R-squared
    ss_res = np.sum((target - pred) ** 2)
    ss_tot = np.sum((target - target.mean()) ** 2)
    metrics['r2'] = 1 - ss_res / (ss_tot + 1e-8)
    
    # Log-space metrics
    metrics['log_rmse'] = log_rmse(pred, target)
    metrics['mdape'] = median_absolute_percentage_error(pred, target)
    
    # Regression
    slope, intercept = regression_slope_intercept(pred, target)
    metrics['slope'] = slope
    metrics['intercept'] = intercept
    
    return metrics
