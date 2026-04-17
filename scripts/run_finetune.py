#!/usr/bin/env python3
"""
Stage 3: Downstream Fine-tuning Entry Point

Usage:
    python scripts/run_finetune.py --config configs/finetune_pft.yaml
    python scripts/run_finetune.py --config configs/finetune_pft.yaml --adapted checkpoints/adaptation/best_model.pth
    python scripts/run_finetune.py --synthetic  # Use synthetic matchup data
"""

import os
import sys
import argparse
import logging
import yaml
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import OceanMAE, OceanViT, build_ocean_mae, build_pft_model
from data.matchup_dataset import MatchupDataset, create_matchup_dataloaders
from trainers.finetune_trainer import FinetuneTrainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Stage 3: PFT Fine-tuning')
    parser.add_argument('--config', type=str, default='configs/finetune_pft.yaml')
    parser.add_argument('--adapted', type=str, default=None,
                       help='Path to Stage 2 adapted checkpoint')
    parser.add_argument('--matchup_file', type=str, default=None,
                       help='Path to matchup data CSV/parquet')
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info("=" * 60)
    logger.info("OceanPFT-FM: Stage 3 - PFT Fine-tuning")
    logger.info("=" * 60)
    
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    # Step 1: Build the MAE model to extract encoder
    mae_model = build_ocean_mae(config)
    
    # Step 2: Load adapted weights
    adapted_path = args.adapted or config.get('model', {}).get('pretrained_checkpoint')
    if adapted_path and os.path.exists(adapted_path):
        checkpoint = torch.load(adapted_path, map_location='cpu')
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        mae_model.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded adapted model from: {adapted_path}")
    else:
        logger.warning("No adapted checkpoint. Using randomly initialized encoder.")
    
    # Step 3: Extract encoder and build PFT model
    encoder = mae_model.get_encoder()
    pft_model = build_pft_model(encoder, config)
    
    trainable = pft_model.get_trainable_params()
    total = pft_model.get_total_params()
    logger.info(f"PFT Model: {trainable:,} trainable / {total:,} total params "
                f"({100*trainable/total:.1f}%)")
    
    # Step 4: Create data loaders
    if args.synthetic:
        logger.info("Using synthetic matchup data")
        train_loader, val_loader, test_loader = create_matchup_dataloaders(
            matchup_file=None,  # Will generate synthetic data
            config=config,
            sensor_config='olci',
        )
    else:
        matchup_file = args.matchup_file
        if matchup_file is None:
            logger.error("Please provide --matchup_file or use --synthetic")
            sys.exit(1)
        train_loader, val_loader, test_loader = create_matchup_dataloaders(
            matchup_file=matchup_file,
            config=config,
        )
    
    # Step 5: Create trainer and train
    trainer = FinetuneTrainer(
        model=pft_model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        device=device,
    )
    
    test_metrics = trainer.train()
    
    logger.info("Fine-tuning complete!")
    logger.info(f"Test metrics: {test_metrics}")


if __name__ == '__main__':
    main()
