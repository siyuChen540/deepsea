"""
OceanPFT-FM Data Module

Provides dataset classes and data loading utilities for:
- MODIS Aqua L3 global data (Stage 1)
- Sentinel-3 OLCI & HY-1C regional data (Stage 2)
- In-situ matchup data (Stage 3)
"""

from .modis_dataset import (
    MODISAquaL3Dataset,
    SyntheticOceanDataset,
    create_modis_dataloader,
    collate_fn,
)
from .sentinel3_dataset import (
    Sentinel3OLCIDataset,
    HY1CDataset,
    MultiSensorDataset,
)
from .matchup_dataset import (
    MatchupDataset,
    create_matchup_dataloaders,
    PFT_CLASSES,
)
