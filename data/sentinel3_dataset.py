"""
Sentinel-3 OLCI & HY-1C Dataset

Loads regional high-resolution data from Sentinel-3 OLCI and HY-1C
for Stage 2 regional adaptation (South China Sea & Pearl River Estuary).

Data sources:
- Sentinel-3 OLCI: ESA Copernicus Data Space
- HY-1C: National Satellite Ocean Application Service (NSOAS)
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional, Tuple

try:
    import xarray as xr
except ImportError:
    print("Warning: xarray required for Sentinel-3 data loading")


# Sentinel-3 OLCI band configuration (selected bands for ocean color)
OLCI_BANDS = {
    'Oa01_reflectance': {'wavelength': 400.0, 'bandwidth': 15.0},
    'Oa02_reflectance': {'wavelength': 412.5, 'bandwidth': 10.0},
    'Oa03_reflectance': {'wavelength': 442.5, 'bandwidth': 10.0},
    'Oa04_reflectance': {'wavelength': 490.0, 'bandwidth': 10.0},
    'Oa05_reflectance': {'wavelength': 510.0, 'bandwidth': 10.0},
    'Oa06_reflectance': {'wavelength': 560.0, 'bandwidth': 10.0},
    'Oa07_reflectance': {'wavelength': 620.0, 'bandwidth': 10.0},
    'Oa08_reflectance': {'wavelength': 665.0, 'bandwidth': 10.0},
    'Oa09_reflectance': {'wavelength': 673.75, 'bandwidth': 7.5},
    'Oa10_reflectance': {'wavelength': 681.25, 'bandwidth': 7.5},
    'Oa11_reflectance': {'wavelength': 708.75, 'bandwidth': 10.0},
    'Oa12_reflectance': {'wavelength': 753.75, 'bandwidth': 7.5},
    'Oa16_reflectance': {'wavelength': 778.75, 'bandwidth': 15.0},
}

# HY-1C COCTS band configuration
HY1C_BANDS = {
    'Rrs_412': {'wavelength': 412.0, 'bandwidth': 20.0},
    'Rrs_443': {'wavelength': 443.0, 'bandwidth': 20.0},
    'Rrs_490': {'wavelength': 490.0, 'bandwidth': 20.0},
    'Rrs_520': {'wavelength': 520.0, 'bandwidth': 20.0},
    'Rrs_565': {'wavelength': 565.0, 'bandwidth': 20.0},
    'Rrs_670': {'wavelength': 670.0, 'bandwidth': 20.0},
    'Rrs_750': {'wavelength': 750.0, 'bandwidth': 20.0},
    'Rrs_865': {'wavelength': 865.0, 'bandwidth': 40.0},
}


class Sentinel3OLCIDataset(Dataset):
    """
    Dataset for Sentinel-3 OLCI Full Resolution data.
    
    Loads OLCI Level-2 water reflectance data for the South China Sea region.
    Supports both standard and reduced resolution products.
    """
    
    def __init__(
        self,
        data_dir: str,
        patch_size: int = 64,
        stride: int = 16,
        bands: List[str] = None,
        region: Dict = None,
        log_transform: bool = True,
        normalize_sst: bool = True,
        min_valid_ratio: float = 0.3,
        transform=None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.stride = stride
        self.bands = bands or list(OLCI_BANDS.keys())
        self.region = region or {
            'lon_range': [109.0, 118.0],
            'lat_range': [18.0, 24.0],
        }
        self.log_transform = log_transform
        self.normalize_sst = normalize_sst
        self.min_valid_ratio = min_valid_ratio
        self.transform = transform
        
        # Wavelength and bandwidth arrays
        self.wavelengths = torch.tensor(
            [OLCI_BANDS[b]['wavelength'] for b in self.bands]
        )
        self.bandwidths = torch.tensor(
            [OLCI_BANDS[b]['bandwidth'] for b in self.bands]
        )
        
        # Discover files
        self.file_list = self._discover_files()
        self.patch_index = self._build_patch_index()
    
    def _discover_files(self) -> List[str]:
        """Find Sentinel-3 OLCI data files."""
        patterns = [
            os.path.join(self.data_dir, "S3*_OL_2_WFR*", "*.nc"),
            os.path.join(self.data_dir, "**/*OLCI*.nc"),
            os.path.join(self.data_dir, "*.nc"),
        ]
        files = []
        for pattern in patterns:
            files.extend(glob.glob(pattern, recursive=True))
        return sorted(set(files))
    
    def _build_patch_index(self) -> List[Tuple[int, int, int]]:
        """Build patch index for all files."""
        patch_index = []
        for file_idx in range(len(self.file_list)):
            # Sentinel-3 OLCI FR: ~4865 x variable columns
            # For regional data, dimensions depend on the scene
            nrows, ncols = 1024, 1024  # Placeholder
            for r in range(0, nrows - self.patch_size + 1, self.stride):
                for c in range(0, ncols - self.patch_size + 1, self.stride):
                    patch_index.append((file_idx, r, c))
        return patch_index
    
    def __len__(self):
        return len(self.patch_index)
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        file_idx, row, col = self.patch_index[idx]
        P = self.patch_size
        C = len(self.bands)
        
        try:
            filepath = self.file_list[file_idx]
            ds = xr.open_dataset(filepath)
            
            # Extract Rrs bands
            rrs_data = []
            for band_name in self.bands:
                if band_name in ds:
                    data = ds[band_name].values[row:row+P, col:col+P]
                    rrs_data.append(data)
            
            if len(rrs_data) != C:
                raise ValueError("Missing bands")
            
            rrs = np.stack(rrs_data, axis=0).astype(np.float32)
            
            # SST (from SLSTR or co-located)
            sst_var = 'SST' if 'SST' in ds else None
            if sst_var:
                sst = ds[sst_var].values[row:row+P, col:col+P]
                sst = sst[np.newaxis, ...].astype(np.float32)
            else:
                sst = np.full((1, P, P), np.nan, dtype=np.float32)
            
            ds.close()
            
            # Preprocess
            valid_mask = np.all(np.isfinite(rrs) & (rrs > 0), axis=0)
            valid_ratio = valid_mask.sum() / valid_mask.size
            
            if valid_ratio < self.min_valid_ratio:
                raise ValueError("Insufficient valid pixels")
            
            rrs = np.nan_to_num(rrs, nan=0.0)
            sst = np.nan_to_num(sst, nan=0.0)
            
            if self.log_transform:
                rrs = np.where(rrs > 0, np.log10(rrs), -4.0)
            
            if self.normalize_sst:
                sst = (sst - (-2.0)) / (35.0 - (-2.0))
                sst = np.clip(sst, 0.0, 1.0)
            
            return {
                'rrs': torch.from_numpy(rrs),
                'sst': torch.from_numpy(sst),
                'wavelengths': self.wavelengths,
                'bandwidths': self.bandwidths,
                'valid_mask': torch.from_numpy(valid_mask.astype(np.float32)),
                'is_valid': torch.tensor(True),
                'sensor': 'olci',
            }
            
        except Exception:
            return {
                'rrs': torch.zeros(C, P, P),
                'sst': torch.zeros(1, P, P),
                'wavelengths': self.wavelengths,
                'bandwidths': self.bandwidths,
                'valid_mask': torch.zeros(P, P),
                'is_valid': torch.tensor(False),
                'sensor': 'olci',
            }


class HY1CDataset(Dataset):
    """
    Dataset for HY-1C ocean color data.
    
    Similar structure to Sentinel-3 but with different band configuration.
    """
    
    def __init__(
        self,
        data_dir: str,
        patch_size: int = 64,
        stride: int = 16,
        bands: List[str] = None,
        region: Dict = None,
        log_transform: bool = True,
        min_valid_ratio: float = 0.3,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.stride = stride
        self.bands = bands or list(HY1C_BANDS.keys())
        self.region = region
        self.log_transform = log_transform
        self.min_valid_ratio = min_valid_ratio
        
        self.wavelengths = torch.tensor(
            [HY1C_BANDS[b]['wavelength'] for b in self.bands]
        )
        self.bandwidths = torch.tensor(
            [HY1C_BANDS[b]['bandwidth'] for b in self.bands]
        )
        
        self.file_list = self._discover_files()
        self.patch_index = self._build_patch_index()
    
    def _discover_files(self) -> List[str]:
        patterns = [
            os.path.join(self.data_dir, "H1C_OPER_OCT_L2*.nc"),
            os.path.join(self.data_dir, "**/*HY1C*.nc"),
        ]
        files = []
        for pattern in patterns:
            files.extend(glob.glob(pattern, recursive=True))
        return sorted(set(files))
    
    def _build_patch_index(self):
        patch_index = []
        for file_idx in range(len(self.file_list)):
            nrows, ncols = 512, 512
            for r in range(0, nrows - self.patch_size + 1, self.stride):
                for c in range(0, ncols - self.patch_size + 1, self.stride):
                    patch_index.append((file_idx, r, c))
        return patch_index
    
    def __len__(self):
        return len(self.patch_index)
    
    def __getitem__(self, idx):
        P = self.patch_size
        C = len(self.bands)
        # Placeholder implementation - same structure as Sentinel-3
        return {
            'rrs': torch.zeros(C, P, P),
            'sst': torch.zeros(1, P, P),
            'wavelengths': self.wavelengths,
            'bandwidths': self.bandwidths,
            'valid_mask': torch.zeros(P, P),
            'is_valid': torch.tensor(False),
            'sensor': 'hy1c',
        }


class MultiSensorDataset(Dataset):
    """
    Combined dataset that interleaves samples from multiple sensors.
    
    This enables the model to learn cross-sensor representations during
    regional adaptation (Stage 2).
    """
    
    def __init__(self, datasets: List[Dataset], weights: List[float] = None):
        super().__init__()
        self.datasets = datasets
        self.lengths = [len(d) for d in datasets]
        self.total_length = sum(self.lengths)
        
        # Sampling weights (default: proportional to dataset size)
        if weights is None:
            self.weights = [l / self.total_length for l in self.lengths]
        else:
            self.weights = weights
        
        # Build cumulative index
        self.cumulative_lengths = []
        cumsum = 0
        for length in self.lengths:
            cumsum += length
            self.cumulative_lengths.append(cumsum)
    
    def __len__(self):
        return self.total_length
    
    def __getitem__(self, idx):
        # Find which dataset this index belongs to
        for i, cum_len in enumerate(self.cumulative_lengths):
            if idx < cum_len:
                if i == 0:
                    local_idx = idx
                else:
                    local_idx = idx - self.cumulative_lengths[i - 1]
                return self.datasets[i][local_idx]
        
        return self.datasets[-1][idx - self.cumulative_lengths[-2]]
