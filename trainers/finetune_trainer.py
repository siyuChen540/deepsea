"""
Stage 3: Downstream Fine-tuning Trainer

Supervised fine-tuning with in-situ PFT labels.
Supports full fine-tuning, linear probing, and LoRA strategies.
"""

import os
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class FinetuneTrainer:
    """
    Trainer for Stage 3 downstream PFT fine-tuning.
    
    Key features:
    - Multi-task learning with uncertainty weighting
    - Support for LoRA/linear probe/full fine-tuning
    - Early stopping based on validation metrics
    - Comprehensive evaluation metrics
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader = None,
        config: dict = None,
        device: torch.device = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config or {}
        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        train_cfg = self.config.get('training', {})
        self.epochs = train_cfg.get('epochs', 100)
        
        self.model = self.model.to(self.device)
        
        # Log trainable parameters
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"Trainable parameters: {trainable:,} / {total:,} "
            f"({100*trainable/total:.1f}%)"
        )
        
        # Optimizer with different LR for encoder and head
        opt_cfg = train_cfg.get('optimizer', {})
        self.optimizer = self._build_optimizer(opt_cfg)
        
        # Scheduler
        sched_cfg = train_cfg.get('scheduler', {})
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=max(self.epochs // sched_cfg.get('num_cycles', 3), 1),
            eta_min=sched_cfg.get('min_lr', 1e-7),
        )
        
        # Early stopping
        es_cfg = train_cfg.get('early_stopping', {})
        self.early_stopping = EarlyStopping(
            patience=es_cfg.get('patience', 20),
            mode=es_cfg.get('mode', 'max'),
        )
        
        # Mixed precision
        self.use_amp = train_cfg.get('amp', True) and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        
        # Logging
        log_cfg = self.config.get('logging', {})
        self.save_dir = log_cfg.get('save_dir', './checkpoints/finetune')
        self.log_every = log_cfg.get('log_every', 10)
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = -float('inf')
    
    def _build_optimizer(self, opt_cfg: dict):
        """Build optimizer with separate LR for encoder and head."""
        encoder_lr = opt_cfg.get('encoder_lr', 1e-5)
        head_lr = opt_cfg.get('lr', 1e-4)
        weight_decay = opt_cfg.get('weight_decay', 0.01)
        
        # Separate parameter groups
        encoder_params = []
        head_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'encoder' in name:
                encoder_params.append(param)
            else:
                head_params.append(param)
        
        param_groups = [
            {'params': encoder_params, 'lr': encoder_lr, 'weight_decay': weight_decay},
            {'params': head_params, 'lr': head_lr, 'weight_decay': weight_decay},
        ]
        
        return torch.optim.AdamW(param_groups)
    
    def _prepare_pixel_input(self, batch: dict):
        """
        Prepare input for pixel-level (matchup) data.
        
        For matchup data, each sample is a single pixel spectrum (not a patch).
        We need to reshape it to match the model's expected input format.
        """
        rrs = batch['rrs'].to(self.device)           # (B, C)
        sst = batch['sst'].to(self.device)            # (B, 1)
        wavelengths = batch['wavelengths'].to(self.device)
        bandwidths = batch['bandwidths'].to(self.device)
        targets = batch['targets'].to(self.device)     # (B, num_pft)
        valid_mask = batch['valid_mask'].to(self.device)
        
        # For pixel-level data, create 1x1 "images"
        # The model expects (B, C, H, W) but for matchup data we have (B, C)
        # Option 1: Use the encoder directly on spectral features
        # Option 2: Tile to small patches (e.g., 8x8)
        
        # We'll use a simplified forward that bypasses spatial processing
        # and directly uses spectral features
        
        return rrs, sst, wavelengths, bandwidths, targets, valid_mask
    
    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        all_preds = []
        all_targets = []
        all_masks = []
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            rrs, sst, wavelengths, bandwidths, targets, valid_mask = \
                self._prepare_pixel_input(batch)
            
            B, C = rrs.shape
            P = 8  # Patch size
            
            # Tile pixel to small patch for compatibility with ViT
            rrs_img = rrs.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, P, P)
            sst_img = sst.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, P, P)
            
            if self.use_amp:
                with autocast():
                    predictions = self.model(
                        rrs_img, wavelengths, bandwidths, sst_img
                    )
                    loss_dict = self.model.regression_head.compute_loss(
                        predictions, targets, valid_mask
                    )
                    loss = loss_dict['total_loss']
                
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(
                    rrs_img, wavelengths, bandwidths, sst_img
                )
                loss_dict = self.model.regression_head.compute_loss(
                    predictions, targets, valid_mask
                )
                loss = loss_dict['total_loss']
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            total_loss += loss.item()
            all_preds.append(predictions.detach().cpu())
            all_targets.append(targets.detach().cpu())
            all_masks.append(valid_mask.detach().cpu())
            num_batches += 1
            self.global_step += 1
        
        # Compute epoch metrics
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        all_masks = torch.cat(all_masks, dim=0)
        
        metrics = compute_regression_metrics(all_preds, all_targets, all_masks)
        metrics['loss'] = total_loss / max(num_batches, 1)
        
        return metrics
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        
        all_preds = []
        all_targets = []
        all_masks = []
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.val_loader:
            rrs, sst, wavelengths, bandwidths, targets, valid_mask = \
                self._prepare_pixel_input(batch)
            
            B, C = rrs.shape
            P = 8
            rrs_img = rrs.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, P, P)
            sst_img = sst.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, P, P)
            
            predictions = self.model(rrs_img, wavelengths, bandwidths, sst_img)
            loss_dict = self.model.regression_head.compute_loss(
                predictions, targets, valid_mask
            )
            
            total_loss += loss_dict['total_loss'].item()
            all_preds.append(predictions.cpu())
            all_targets.append(targets.cpu())
            all_masks.append(valid_mask.cpu())
            num_batches += 1
        
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        all_masks = torch.cat(all_masks, dim=0)
        
        metrics = compute_regression_metrics(all_preds, all_targets, all_masks)
        metrics['val_loss'] = total_loss / max(num_batches, 1)
        
        return metrics
    
    @torch.no_grad()
    def test(self) -> Dict[str, float]:
        """Run final evaluation on test set."""
        if self.test_loader is None:
            return {}
        
        # Load best model
        best_path = os.path.join(self.save_dir, 'best_model.pth')
        if os.path.exists(best_path):
            checkpoint = torch.load(best_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.model.eval()
        
        all_preds = []
        all_targets = []
        all_masks = []
        
        for batch in self.test_loader:
            rrs, sst, wavelengths, bandwidths, targets, valid_mask = \
                self._prepare_pixel_input(batch)
            
            B, C = rrs.shape
            P = 8
            rrs_img = rrs.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, P, P)
            sst_img = sst.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, P, P)
            
            predictions = self.model(rrs_img, wavelengths, bandwidths, sst_img)
            
            all_preds.append(predictions.cpu())
            all_targets.append(targets.cpu())
            all_masks.append(valid_mask.cpu())
        
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        all_masks = torch.cat(all_masks, dim=0)
        
        metrics = compute_regression_metrics(all_preds, all_targets, all_masks)
        
        logger.info("=" * 60)
        logger.info("TEST RESULTS")
        logger.info("=" * 60)
        for k, v in metrics.items():
            logger.info(f"  {k}: {v:.4f}")
        
        return metrics
    
    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step,
            'config': self.config,
            'metrics': metrics,
        }
        if is_best:
            path = os.path.join(self.save_dir, 'best_model.pth')
            torch.save(checkpoint, path)
            logger.info(f"Saved best fine-tuned model: {path}")
    
    def train(self):
        """Full fine-tuning loop with early stopping."""
        logger.info(f"Starting PFT fine-tuning for {self.epochs} epochs")
        
        for epoch in range(self.current_epoch, self.epochs):
            train_metrics = self.train_one_epoch(epoch)
            val_metrics = self.validate()
            self.scheduler.step()
            
            # Track best metric (mean R2 across PFTs)
            val_r2 = val_metrics.get('mean_r2', 0.0)
            is_best = val_r2 > self.best_metric
            if is_best:
                self.best_metric = val_r2
            
            self.save_checkpoint(
                epoch, {**train_metrics, **val_metrics}, is_best
            )
            
            logger.info(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | "
                f"Val R2: {val_r2:.4f} | "
                f"Best R2: {self.best_metric:.4f}"
            )
            
            # Early stopping
            if self.early_stopping(val_r2):
                logger.info(f"Early stopping at epoch {epoch}")
                break
        
        # Final test evaluation
        test_metrics = self.test()
        logger.info("Fine-tuning complete!")
        
        return test_metrics


class EarlyStopping:
    """Early stopping based on validation metric."""
    
    def __init__(self, patience: int = 20, mode: str = 'max'):
        self.patience = patience
        self.mode = mode
        self.counter = 0
        self.best = -float('inf') if mode == 'max' else float('inf')
    
    def __call__(self, metric: float) -> bool:
        if self.mode == 'max':
            improved = metric > self.best
        else:
            improved = metric < self.best
        
        if improved:
            self.best = metric
            self.counter = 0
        else:
            self.counter += 1
        
        return self.counter >= self.patience


def compute_regression_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute regression metrics for each PFT class.
    
    Args:
        predictions: (N, num_pft) predicted values
        targets: (N, num_pft) target values
        valid_mask: (N, num_pft) valid target mask
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    num_pft = predictions.shape[1]
    r2_values = []
    
    for i in range(num_pft):
        mask = valid_mask[:, i].bool()
        if mask.sum() < 2:
            continue
        
        pred = predictions[mask, i].numpy()
        target = targets[mask, i].numpy()
        
        # R-squared
        ss_res = np.sum((target - pred) ** 2)
        ss_tot = np.sum((target - target.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        r2_values.append(r2)
        metrics[f'pft_{i}_r2'] = r2
        
        # RMSE
        rmse = np.sqrt(np.mean((pred - target) ** 2))
        metrics[f'pft_{i}_rmse'] = rmse
        
        # MAPE
        nonzero = np.abs(target) > 1e-8
        if nonzero.sum() > 0:
            mape = np.mean(np.abs((pred[nonzero] - target[nonzero]) / target[nonzero])) * 100
            metrics[f'pft_{i}_mape'] = mape
        
        # Bias
        bias = np.mean(pred - target)
        metrics[f'pft_{i}_bias'] = bias
    
    if r2_values:
        metrics['mean_r2'] = np.mean(r2_values)
    else:
        metrics['mean_r2'] = 0.0
    
    return metrics
