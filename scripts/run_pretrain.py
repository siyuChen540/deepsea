#!/usr/bin/env python3
"""
Stage 1: Global Pre-training Entry Point

Usage:
    python scripts/run_pretrain.py --config configs/pretrain_global.yaml
    python scripts/run_pretrain.py --config configs/pretrain_global.yaml --resume checkpoints/pretrain/checkpoint-50.pth
    python scripts/run_pretrain.py --synthetic  # Use synthetic data for testing
"""

import os
import sys
import argparse
import logging
import yaml
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import OceanMAE, build_ocean_mae
from data.modis_dataset import (
    MODISAquaL3Dataset, SyntheticOceanDataset,
    create_modis_dataloader, collate_fn,
)
from trainers.pretrain_trainer import PretrainTrainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Stage 1: Global Pre-training')
    parser.add_argument('--config', type=str, default='configs/pretrain_global.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_dir', type=str, default='./data/modis_l3',
                       help='Directory containing MODIS L3 data')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--synthetic', action='store_true',
                       help='Use synthetic data for testing')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device: auto, cpu, cuda, cuda:0, etc.')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info("=" * 60)
    logger.info("OceanPFT-FM: Stage 1 - Global Pre-training")
    logger.info("=" * 60)
    
    # Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")
    
    # Build model
    model = build_ocean_mae(config)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")
    
    # Create data loaders
    if args.synthetic:
        logger.info("Using synthetic data for testing")
        data_cfg = config.get('data', {})
        
        train_dataset = SyntheticOceanDataset(
            num_samples=1000,
            patch_size=data_cfg.get('patch_size', 64),
        )
        val_dataset = SyntheticOceanDataset(
            num_samples=200,
            patch_size=data_cfg.get('patch_size', 64),
        )
        
        batch_size = config.get('training', {}).get('batch_size', 64)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=2, pin_memory=True,
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=2, pin_memory=True,
        )
    else:
        logger.info(f"Loading MODIS data from: {args.data_dir}")
        train_loader = create_modis_dataloader(args.data_dir, config, split='train')
        val_loader = create_modis_dataloader(args.data_dir, config, split='val')
    
    # Create trainer
    trainer = PretrainTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()
    
    logger.info("Pre-training complete!")


if __name__ == '__main__':
    main()
