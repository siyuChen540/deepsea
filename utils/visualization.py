"""
Visualization utilities for OceanPFT-FM.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import List, Dict, Optional


def plot_scatter_validation(
    pred: np.ndarray,
    target: np.ndarray,
    pft_name: str = "Chlorophyll-a",
    log_scale: bool = True,
    save_path: str = None,
):
    """
    Create scatter plot for model validation (predicted vs observed).
    Standard format used in ocean color publications.
    """
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    
    if log_scale:
        ax.set_xscale('log')
        ax.set_yscale('log')
    
    # Density scatter
    ax.scatter(target, pred, alpha=0.5, s=20, c='steelblue', edgecolors='none')
    
    # 1:1 line
    lims = [
        min(target.min(), pred.min()) * 0.8,
        max(target.max(), pred.max()) * 1.2,
    ]
    ax.plot(lims, lims, 'k--', linewidth=1, label='1:1')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    
    # Metrics
    from .metrics import compute_all_metrics
    metrics = compute_all_metrics(pred, target)
    
    text = (
        f"N = {metrics['n']}\n"
        f"R² = {metrics['r2']:.3f}\n"
        f"RMSE = {metrics['rmse']:.4f}\n"
        f"Bias = {metrics['bias']:.4f}"
    )
    ax.text(0.05, 0.95, text, transform=ax.transAxes,
            verticalalignment='top', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_xlabel(f'In-situ {pft_name}', fontsize=12)
    ax.set_ylabel(f'Predicted {pft_name}', fontsize=12)
    ax.set_title(f'{pft_name} Validation', fontsize=14)
    ax.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: str = None,
):
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, 'b-', label='Train Loss')
    if val_losses:
        ax.plot(epochs, val_losses, 'r-', label='Val Loss')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Progress')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_pft_map(
    pft_data: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    pft_name: str = "Diatoms",
    vmin: float = None,
    vmax: float = None,
    save_path: str = None,
):
    """Plot spatial map of PFT concentration."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    if vmin is None:
        vmin = np.nanpercentile(pft_data, 2)
    if vmax is None:
        vmax = np.nanpercentile(pft_data, 98)
    
    im = ax.pcolormesh(
        lon, lat, pft_data,
        norm=mcolors.LogNorm(vmin=max(vmin, 1e-4), vmax=vmax),
        cmap='viridis',
        shading='auto',
    )
    
    plt.colorbar(im, ax=ax, label=f'{pft_name} (mg/m³)')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title(f'{pft_name} Concentration')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
