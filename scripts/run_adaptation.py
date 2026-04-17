#!/usr/bin/env python3
"""
Stage 2: Regional Adaptation Entry Point

Usage:
    python scripts/run_adaptation.py --config configs/adapt_regional.yaml
    python scripts/run_adaptation.py --config configs/adapt_regional.yaml --pretrained checkpoints/pretrain/best_model.pth
"""

import os
import sys
import argparse
import logging
import yaml
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import OceanMAE, build_ocean_mae
from data.sentinel3_dataset import Sentinel3OLCIDataset, HY1CDataset, MultiSensorDataset
from data.modis_dataset import SyntheticOceanDataset, collate_fn
from trainers.adaptation_trainer import AdaptationTrainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Stage 2: Regional Adaptation')
    parser.add_argument('--config', type=str, default='configs/adapt_regional.yaml')
    parser.add_argument('--pretrained', type=str, default=None,
                       help='Path to Stage 1 pre-trained checkpoint')
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info("=" * 60)
    logger.info("OceanPFT-FM: Stage 2 - Regional Adaptation")
    logger.info("=" * 60)
    
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    # Build model (same architecture, will load pre-trained weights)
    model = build_ocean_mae(config)
    
    # Create data loaders
    if args.synthetic:
        logger.info("Using synthetic data for testing")
        # Simulate Sentinel-3 OLCI with 13 bands
        olci_wavelengths = [400, 412.5, 442.5, 490, 510, 560, 620, 665, 673.75, 681.25, 708.75, 753.75, 778.75]
        olci_bandwidths = [15, 10, 10, 10, 10, 10, 10, 10, 7.5, 7.5, 10, 7.5, 15]
        
        train_dataset = SyntheticOceanDataset(
            num_samples=500,
            patch_size=config.get('data', {}).get('patch_size', 64),
            num_bands=13,
            wavelengths=olci_wavelengths,
            bandwidths=olci_bandwidths,
        )
        val_dataset = SyntheticOceanDataset(
            num_samples=100,
            patch_size=config.get('data', {}).get('patch_size', 64),
            num_bands=13,
            wavelengths=olci_wavelengths,
            bandwidths=olci_bandwidths,
        )
        
        batch_size = config.get('training', {}).get('batch_size', 32)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=2,
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=2,
        )
    else:
        logger.info("Loading Sentinel-3 and HY-1C data...")
        # In real use, create proper data loaders from config
        raise NotImplementedError(
            "Real data loading requires downloaded Sentinel-3/HY-1C data. "
            "Use --synthetic flag for testing."
        )
    
    # Create trainer
    trainer = AdaptationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )
    
    # Load pre-trained weights
    pretrained_path = args.pretrained or config.get('model', {}).get('pretrained_checkpoint')
    if pretrained_path and os.path.exists(pretrained_path):
        trainer.load_pretrained(pretrained_path)
    else:
        logger.warning("No pre-trained checkpoint found. Training from scratch.")
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()
