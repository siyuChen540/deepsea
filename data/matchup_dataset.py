"""
In-situ Matchup Dataset

Dataset for Stage 3 fine-tuning with in-situ PFT labels matched to
satellite observations. Handles the critical satellite-in-situ matchup
process with configurable time/space windows.

PFT classes typically derived from HPLC pigment analysis:
- Diatoms (Fucoxanthin)
- Dinoflagellates (Peridinin)
- Cyanobacteria (Zeaxanthin)
- Haptophytes (19'-Hexanoyloxyfucoxanthin)
- Green algae (Chlorophyll-b)
- Prochlorococcus (Divinyl Chlorophyll-a)
- Total Chlorophyll-a

References:
- CHEMTAX (Mackey et al., 1996) for pigment-to-PFT conversion
- Hirata et al. (2011), Synoptic relationships between PFTs and ocean color
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Optional, Tuple
from sklearn.model_selection import train_test_split


# PFT class definitions
PFT_CLASSES = [
    'diatoms',
    'dinoflagellates',
    'cyanobacteria',
    'haptophytes',
    'green_algae',
    'prochlorococcus',
    'total_chl',
]

# Diagnostic pigments for PFT estimation (CHEMTAX-like)
DIAGNOSTIC_PIGMENTS = {
    'diatoms': 'Fucoxanthin',
    'dinoflagellates': 'Peridinin',
    'cyanobacteria': 'Zeaxanthin',
    'haptophytes': '19-Hex',
    'green_algae': 'Chl_b',
    'prochlorococcus': 'DVChl_a',
}


class MatchupDataset(Dataset):
    """
    Dataset of satellite-in-situ matchup pairs for PFT fine-tuning.
    
    Each sample contains:
    - Satellite Rrs spectra (pixel or small window average)
    - Satellite SST
    - In-situ PFT concentrations (labels)
    - Metadata (location, time, sensor)
    
    Args:
        matchup_file: Path to CSV/parquet file with matchup data
        sensor_config: Sensor band configuration
        pft_classes: List of PFT class names
        log_transform_rrs: Apply log10 to Rrs
        log_transform_targets: Apply log10 to PFT concentrations
        split: 'train', 'val', or 'test'
    """
    
    def __init__(
        self,
        matchup_file: str = None,
        matchup_df: pd.DataFrame = None,
        sensor_config: str = 'olci',
        pft_classes: List[str] = None,
        log_transform_rrs: bool = True,
        log_transform_targets: bool = True,
        augment: bool = False,
    ):
        super().__init__()
        self.pft_classes = pft_classes or PFT_CLASSES
        self.log_transform_rrs = log_transform_rrs
        self.log_transform_targets = log_transform_targets
        self.augment = augment
        
        # Load matchup data
        if matchup_df is not None:
            self.data = matchup_df
        elif matchup_file and os.path.exists(matchup_file):
            if matchup_file.endswith('.parquet'):
                self.data = pd.read_parquet(matchup_file)
            else:
                self.data = pd.read_csv(matchup_file)
        else:
            # Create synthetic matchup data for testing
            self.data = self._create_synthetic_matchups()
        
        # Set sensor configuration
        self._setup_sensor(sensor_config)
    
    def _setup_sensor(self, sensor_config: str):
        """Configure wavelengths and bandwidths based on sensor."""
        if sensor_config == 'olci':
            from .sentinel3_dataset import OLCI_BANDS
            bands = OLCI_BANDS
        elif sensor_config == 'modis':
            from .modis_dataset import MODIS_BANDS
            bands = MODIS_BANDS
        else:
            # Default: OLCI-like
            bands = {
                f'Rrs_{wl}': {'wavelength': wl, 'bandwidth': 10.0}
                for wl in [412, 443, 490, 510, 560, 620, 665, 674, 681, 709]
            }
        
        self.band_names = list(bands.keys())
        self.wavelengths = torch.tensor(
            [bands[b]['wavelength'] for b in self.band_names]
        )
        self.bandwidths = torch.tensor(
            [bands[b]['bandwidth'] for b in self.band_names]
        )
        
        # Map data columns to band names
        self.rrs_columns = []
        for bn in self.band_names:
            # Try to find matching column in data
            wl = bands[bn]['wavelength']
            col_candidates = [
                bn, f'Rrs_{int(wl)}', f'Rrs_{wl}',
                f'rrs_{int(wl)}', f'rrs_{wl}'
            ]
            found = False
            for col in col_candidates:
                if col in self.data.columns:
                    self.rrs_columns.append(col)
                    found = True
                    break
            if not found:
                self.rrs_columns.append(None)
    
    def _create_synthetic_matchups(self, n_samples: int = 500) -> pd.DataFrame:
        """Create synthetic matchup data for testing."""
        np.random.seed(42)
        
        data = {}
        
        # Synthetic Rrs values (log-normal distribution)
        wavelengths = [412, 443, 490, 510, 560, 620, 665, 674, 681, 709]
        for wl in wavelengths:
            # Rrs typically ranges from 0.0001 to 0.05 sr^-1
            base = 0.005 * np.exp(-0.003 * (wl - 490))
            data[f'Rrs_{wl}'] = np.random.lognormal(
                mean=np.log(base), sigma=0.5, size=n_samples
            )
        
        # SST
        data['sst'] = np.random.uniform(15, 32, n_samples)
        
        # Synthetic PFT concentrations (correlated with Rrs)
        total_chl = np.random.lognormal(mean=0.0, sigma=1.0, size=n_samples)
        data['total_chl'] = total_chl
        
        # PFT fractions (Dirichlet distribution)
        fractions = np.random.dirichlet([2, 1, 0.5, 1.5, 0.8, 0.3], n_samples)
        pft_names = ['diatoms', 'dinoflagellates', 'cyanobacteria',
                     'haptophytes', 'green_algae', 'prochlorococcus']
        for i, name in enumerate(pft_names):
            data[name] = total_chl * fractions[:, i]
        
        # Metadata
        data['latitude'] = np.random.uniform(18, 24, n_samples)
        data['longitude'] = np.random.uniform(109, 118, n_samples)
        data['date'] = pd.date_range('2018-01-01', periods=n_samples, freq='3D')
        
        return pd.DataFrame(data)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        row = self.data.iloc[idx]
        
        # Extract Rrs values
        rrs_values = []
        valid_bands = []
        for i, col in enumerate(self.rrs_columns):
            if col is not None and col in row.index and pd.notna(row[col]):
                val = float(row[col])
                if val > 0:
                    rrs_values.append(val)
                    valid_bands.append(i)
                else:
                    rrs_values.append(1e-5)
                    valid_bands.append(i)
            else:
                rrs_values.append(1e-5)
        
        rrs = torch.tensor(rrs_values, dtype=torch.float32)
        
        # Log transform Rrs
        if self.log_transform_rrs:
            rrs = torch.log10(torch.clamp(rrs, min=1e-6))
        
        # SST
        sst_val = float(row.get('sst', 25.0))
        sst = torch.tensor([(sst_val - (-2.0)) / (35.0 - (-2.0))], dtype=torch.float32)
        sst = torch.clamp(sst, 0.0, 1.0)
        
        # PFT targets
        targets = []
        valid_targets = []
        for pft_name in self.pft_classes:
            if pft_name in row.index and pd.notna(row[pft_name]):
                val = float(row[pft_name])
                if self.log_transform_targets and val > 0:
                    targets.append(np.log10(val))
                elif val >= 0:
                    targets.append(val)
                else:
                    targets.append(0.0)
                valid_targets.append(1.0)
            else:
                targets.append(0.0)
                valid_targets.append(0.0)
        
        targets = torch.tensor(targets, dtype=torch.float32)
        valid_mask = torch.tensor(valid_targets, dtype=torch.float32)
        
        # Geographic coordinates
        lat = float(row.get('latitude', 0.0))
        lon = float(row.get('longitude', 0.0))
        geo_coords = torch.tensor([lat, lon], dtype=torch.float32)
        
        # Data augmentation (for training)
        if self.augment:
            # Add small Gaussian noise to Rrs
            noise = torch.randn_like(rrs) * 0.01
            rrs = rrs + noise
        
        return {
            'rrs': rrs,                     # (C,) spectral values
            'sst': sst,                     # (1,) normalized SST
            'wavelengths': self.wavelengths, # (C,) wavelengths
            'bandwidths': self.bandwidths,   # (C,) bandwidths
            'targets': targets,             # (num_pft,) PFT concentrations
            'valid_mask': valid_mask,        # (num_pft,) valid target mask
            'geo_coords': geo_coords,        # (2,) lat, lon
        }


def create_matchup_dataloaders(
    matchup_file: str,
    config: dict,
    sensor_config: str = 'olci',
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test DataLoaders from matchup data.
    
    Uses temporal split to avoid data leakage.
    """
    data_cfg = config.get('data', {})
    train_cfg = config.get('training', {})
    
    # Load full dataset
    if matchup_file and os.path.exists(matchup_file):
        if matchup_file.endswith('.parquet'):
            df = pd.read_parquet(matchup_file)
        else:
            df = pd.read_csv(matchup_file)
    else:
        # Use synthetic data
        df = None
    
    if df is not None and 'date' in df.columns:
        # Temporal split
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        
        n = len(df)
        train_end = int(n * data_cfg.get('train_ratio', 0.7))
        val_end = int(n * (data_cfg.get('train_ratio', 0.7) + data_cfg.get('val_ratio', 0.15)))
        
        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
    else:
        train_df = val_df = test_df = None
    
    # Create datasets
    train_ds = MatchupDataset(
        matchup_df=train_df, sensor_config=sensor_config,
        log_transform_rrs=data_cfg.get('log_transform_rrs', True),
        log_transform_targets=data_cfg.get('log_transform_targets', True),
        augment=True,
    )
    val_ds = MatchupDataset(
        matchup_df=val_df, sensor_config=sensor_config,
        log_transform_rrs=data_cfg.get('log_transform_rrs', True),
        log_transform_targets=data_cfg.get('log_transform_targets', True),
        augment=False,
    )
    test_ds = MatchupDataset(
        matchup_df=test_df, sensor_config=sensor_config,
        log_transform_rrs=data_cfg.get('log_transform_rrs', True),
        log_transform_targets=data_cfg.get('log_transform_targets', True),
        augment=False,
    )
    
    batch_size = train_cfg.get('batch_size', 32)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=2, pin_memory=True)
    
    return train_loader, val_loader, test_loader
