"""
MODIS Aqua L3 Dataset

Loads global weekly-averaged MODIS Aqua Level-3 ocean color data (4km resolution)
for Stage 1 pre-training. Data includes Rrs at multiple visible bands and SST.

Data source: NASA Ocean Color Web (https://oceancolor.gsfc.nasa.gov/)
Download tool: earthaccess (https://github.com/nsidc/earthaccess)
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional, Dict

try:
    import xarray as xr
    import netCDF4
except ImportError:
    print("Warning: xarray and netCDF4 required for MODIS data loading")


# MODIS Aqua Rrs band configuration
MODIS_BANDS = {
    'Rrs_412': {'wavelength': 412.0, 'bandwidth': 15.0},
    'Rrs_443': {'wavelength': 443.0, 'bandwidth': 10.0},
    'Rrs_488': {'wavelength': 488.0, 'bandwidth': 10.0},
    'Rrs_531': {'wavelength': 531.0, 'bandwidth': 10.0},
    'Rrs_547': {'wavelength': 547.0, 'bandwidth': 10.0},
    'Rrs_667': {'wavelength': 667.0, 'bandwidth': 10.0},
}


class MODISAquaL3Dataset(Dataset):
    """
    Dataset for MODIS Aqua Level-3 global weekly data.
    
    Each sample is a spatial patch of multi-spectral Rrs + SST data.
    Patches are extracted from global weekly composites with overlap.
    
    Args:
        data_dir: Directory containing MODIS L3 netCDF files
        patch_size: Spatial size of extracted patches (pixels)
        stride: Stride for patch extraction
        bands: List of Rrs band names to use
        log_transform: Whether to apply log10 transform to Rrs
        min_valid_ratio: Minimum fraction of valid pixels per patch
        years: List of years to include
        transform: Optional data augmentation transforms
    """
    
    def __init__(
        self,
        data_dir: str,
        patch_size: int = 64,
        stride: int = 32,
        bands: List[str] = None,
        log_transform: bool = True,
        normalize_sst: bool = True,
        min_valid_ratio: float = 0.5,
        years: List[int] = None,
        transform=None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.stride = stride
        self.bands = bands or list(MODIS_BANDS.keys())
        self.log_transform = log_transform
        self.normalize_sst = normalize_sst
        self.min_valid_ratio = min_valid_ratio
        self.transform = transform
        
        # Wavelength and bandwidth arrays
        self.wavelengths = torch.tensor(
            [MODIS_BANDS[b]['wavelength'] for b in self.bands]
        )
        self.bandwidths = torch.tensor(
            [MODIS_BANDS[b]['bandwidth'] for b in self.bands]
        )
        
        # Discover and index data files
        self.file_list = self._discover_files(years)
        
        # Pre-compute patch indices for all files
        self.patch_index = self._build_patch_index()
        
    def _discover_files(self, years: List[int] = None) -> List[str]:
        """Find all MODIS L3 weekly netCDF files."""
        patterns = [
            os.path.join(self.data_dir, "AQUA_MODIS.*.L3m.8D.RRS.*.nc"),
            os.path.join(self.data_dir, "A*.L3m_8D_RRS_*.nc"),
            os.path.join(self.data_dir, "**/*.nc"),
        ]
        
        files = []
        for pattern in patterns:
            files.extend(glob.glob(pattern, recursive=True))
        
        files = sorted(set(files))
        
        if years:
            filtered = []
            for f in files:
                basename = os.path.basename(f)
                for year in years:
                    if str(year) in basename:
                        filtered.append(f)
                        break
            files = filtered
        
        return files
    
    def _build_patch_index(self) -> List[Tuple[int, int, int]]:
        """
        Build an index of (file_idx, row_start, col_start) for all valid patches.
        
        For efficiency, this uses a coarse pre-scan. In practice, you may want
        to cache this index to disk.
        """
        patch_index = []
        
        # For demonstration, create synthetic index
        # In real use, scan each file for valid data regions
        for file_idx in range(len(self.file_list)):
            # Assume global 4km data: ~4320 x 8640 pixels
            nrows, ncols = 4320, 8640
            for r in range(0, nrows - self.patch_size + 1, self.stride):
                for c in range(0, ncols - self.patch_size + 1, self.stride):
                    patch_index.append((file_idx, r, c))
        
        return patch_index
    
    def __len__(self) -> int:
        return len(self.patch_index)
    
    def _load_patch(
        self, file_idx: int, row: int, col: int
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Load a patch of Rrs and SST data from a netCDF file.
        
        Returns:
            rrs: (C, H, W) array of Rrs values
            sst: (1, H, W) array of SST values
        """
        filepath = self.file_list[file_idx]
        P = self.patch_size
        
        try:
            ds = xr.open_dataset(filepath)
            
            # Extract Rrs bands
            rrs_data = []
            for band_name in self.bands:
                if band_name in ds:
                    band_data = ds[band_name].values[row:row+P, col:col+P]
                    rrs_data.append(band_data)
                else:
                    return None, None
            
            rrs = np.stack(rrs_data, axis=0)  # (C, H, W)
            
            # Extract SST
            sst_name = 'sst' if 'sst' in ds else 'sst4'
            if sst_name in ds:
                sst = ds[sst_name].values[row:row+P, col:col+P]
                sst = sst[np.newaxis, ...]  # (1, H, W)
            else:
                sst = np.full((1, P, P), np.nan)
            
            ds.close()
            return rrs, sst
            
        except Exception as e:
            return None, None
    
    def _preprocess(
        self, rrs: np.ndarray, sst: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Preprocess Rrs and SST data.
        
        Returns:
            rrs_tensor: (C, H, W) preprocessed Rrs
            sst_tensor: (1, H, W) preprocessed SST
            valid_mask: (H, W) binary mask of valid pixels
        """
        # Create valid mask (not NaN, not negative for Rrs)
        valid_rrs = np.all(np.isfinite(rrs) & (rrs > 0), axis=0)
        valid_sst = np.isfinite(sst[0])
        valid_mask = valid_rrs & valid_sst
        
        # Check minimum valid ratio
        valid_ratio = valid_mask.sum() / valid_mask.size
        if valid_ratio < self.min_valid_ratio:
            return None, None, None
        
        # Fill NaN with 0 (will be masked in loss)
        rrs = np.nan_to_num(rrs, nan=0.0)
        sst = np.nan_to_num(sst, nan=0.0)
        
        # Log transform Rrs
        if self.log_transform:
            rrs = np.where(rrs > 0, np.log10(rrs), -4.0)  # Floor at 10^-4
        
        # Normalize SST to [0, 1] range (assuming -2 to 35 degrees C)
        if self.normalize_sst:
            sst = (sst - (-2.0)) / (35.0 - (-2.0))
            sst = np.clip(sst, 0.0, 1.0)
        
        rrs_tensor = torch.from_numpy(rrs).float()
        sst_tensor = torch.from_numpy(sst).float()
        valid_tensor = torch.from_numpy(valid_mask).float()
        
        return rrs_tensor, sst_tensor, valid_tensor
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training sample.
        
        Returns dictionary with:
            - rrs: (C, H, W) Rrs values
            - sst: (1, H, W) SST values
            - wavelengths: (C,) center wavelengths
            - bandwidths: (C,) bandwidths
            - valid_mask: (H, W) valid pixel mask
        """
        file_idx, row, col = self.patch_index[idx]
        
        # Load data
        rrs, sst = self._load_patch(file_idx, row, col)
        
        if rrs is None:
            # Return a dummy sample (will be filtered in collate_fn)
            C = len(self.bands)
            P = self.patch_size
            return {
                'rrs': torch.zeros(C, P, P),
                'sst': torch.zeros(1, P, P),
                'wavelengths': self.wavelengths,
                'bandwidths': self.bandwidths,
                'valid_mask': torch.zeros(P, P),
                'is_valid': torch.tensor(False),
            }
        
        # Preprocess
        rrs_t, sst_t, valid_t = self._preprocess(rrs, sst)
        
        if rrs_t is None:
            C = len(self.bands)
            P = self.patch_size
            return {
                'rrs': torch.zeros(C, P, P),
                'sst': torch.zeros(1, P, P),
                'wavelengths': self.wavelengths,
                'bandwidths': self.bandwidths,
                'valid_mask': torch.zeros(P, P),
                'is_valid': torch.tensor(False),
            }
        
        # Apply transforms (data augmentation)
        if self.transform:
            rrs_t, sst_t = self.transform(rrs_t, sst_t)
        
        return {
            'rrs': rrs_t,
            'sst': sst_t,
            'wavelengths': self.wavelengths,
            'bandwidths': self.bandwidths,
            'valid_mask': valid_t,
            'is_valid': torch.tensor(True),
        }


class SyntheticOceanDataset(Dataset):
    """
    Synthetic dataset for testing and development.
    
    Generates random ocean-like spectral data following simplified
    bio-optical relationships.
    """
    
    def __init__(
        self,
        num_samples: int = 10000,
        patch_size: int = 64,
        num_bands: int = 6,
        wavelengths: List[float] = None,
        bandwidths: List[float] = None,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.num_bands = num_bands
        
        self.wavelengths = torch.tensor(
            wavelengths or [412.0, 443.0, 488.0, 531.0, 547.0, 667.0]
        )
        self.bandwidths = torch.tensor(
            bandwidths or [15.0, 10.0, 10.0, 10.0, 10.0, 10.0]
        )
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        P = self.patch_size
        C = self.num_bands
        
        # Generate synthetic Rrs with spatial correlation
        # Simulate chlorophyll gradient
        chl = torch.rand(1) * 10.0 + 0.01  # 0.01 to 10 mg/m3
        
        # Simple bio-optical model: Rrs decreases with wavelength for clear water
        # and increases at blue-green for productive water
        base_rrs = torch.zeros(C)
        for i, wl in enumerate(self.wavelengths):
            # Simplified spectral shape
            base_rrs[i] = 0.01 * torch.exp(-0.005 * (wl - 490)) + \
                          0.001 * chl * torch.exp(-0.01 * (wl - 443) ** 2 / 1000)
        
        # Add spatial variation
        noise = torch.randn(C, P, P) * 0.001
        spatial_field = base_rrs.view(C, 1, 1).expand(C, P, P) + noise
        spatial_field = torch.clamp(spatial_field, min=1e-5)
        
        # Log transform
        rrs = torch.log10(spatial_field)
        
        # Synthetic SST
        sst_base = torch.rand(1) * 30 + 5  # 5-35 degrees C
        sst = (sst_base + torch.randn(1, P, P) * 0.5 - (-2.0)) / (35.0 - (-2.0))
        sst = torch.clamp(sst, 0.0, 1.0)
        
        return {
            'rrs': rrs,
            'sst': sst,
            'wavelengths': self.wavelengths,
            'bandwidths': self.bandwidths,
            'valid_mask': torch.ones(P, P),
            'is_valid': torch.tensor(True),
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function that filters out invalid samples."""
    valid_batch = [s for s in batch if s['is_valid']]
    
    if len(valid_batch) == 0:
        return None
    
    return {
        'rrs': torch.stack([s['rrs'] for s in valid_batch]),
        'sst': torch.stack([s['sst'] for s in valid_batch]),
        'wavelengths': valid_batch[0]['wavelengths'],
        'bandwidths': valid_batch[0]['bandwidths'],
        'valid_mask': torch.stack([s['valid_mask'] for s in valid_batch]),
    }


def create_modis_dataloader(
    data_dir: str,
    config: dict,
    split: str = 'train',
) -> DataLoader:
    """Create DataLoader for MODIS data."""
    data_cfg = config.get('data', {})
    train_cfg = config.get('training', {})
    
    years = data_cfg.get(f'{split}_years', None)
    
    dataset = MODISAquaL3Dataset(
        data_dir=data_dir,
        patch_size=data_cfg.get('patch_size', 64),
        stride=data_cfg.get('stride', 32),
        log_transform=data_cfg.get('log_transform_rrs', True),
        normalize_sst=data_cfg.get('normalize_sst', True),
        min_valid_ratio=data_cfg.get('min_valid_ratio', 0.5),
        years=years,
    )
    
    return DataLoader(
        dataset,
        batch_size=train_cfg.get('batch_size', 64),
        shuffle=(split == 'train'),
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=(split == 'train'),
    )
