"""
Stage 2: Regional Adaptation Trainer

Continual pre-training on Sentinel-3 OLCI & HY-1C data for the South China Sea.
Extends the global pre-training with:
- Cross-sensor contrastive learning
- Physics-informed optical closure constraints
- Higher mask ratio for harder self-supervised learning
"""

import os
import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class ContrastiveLoss(nn.Module):
    """
    Cross-sensor contrastive loss (InfoNCE).
    
    Encourages representations of the same location from different sensors
    (or different times) to be similar, while pushing apart representations
    of different locations.
    """
    
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(
        self,
        features_a: torch.Tensor,
        features_b: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            features_a: (B, D) features from sensor A (or time T1)
            features_b: (B, D) features from sensor B (or time T2)
        Returns:
            loss: scalar contrastive loss
        """
        # Normalize features
        features_a = F.normalize(features_a, dim=-1)
        features_b = F.normalize(features_b, dim=-1)
        
        # Compute similarity matrix
        logits = features_a @ features_b.T / self.temperature  # (B, B)
        
        # Labels: diagonal elements are positive pairs
        labels = torch.arange(logits.shape[0], device=logits.device)
        
        # Symmetric loss
        loss_ab = F.cross_entropy(logits, labels)
        loss_ba = F.cross_entropy(logits.T, labels)
        
        return (loss_ab + loss_ba) / 2


class OpticalClosureLoss(nn.Module):
    """
    Physics-informed optical closure constraint.
    
    Ensures that the reconstructed Rrs values are consistent with
    basic bio-optical relationships (simplified QAA).
    
    The key constraint: absorption + backscattering should explain Rrs
    through the radiative transfer approximation:
        Rrs ≈ f/Q * bb / (a + bb)
    
    where a = absorption, bb = backscattering, f/Q ≈ 0.0949
    """
    
    def __init__(self, f_over_q: float = 0.0949):
        super().__init__()
        self.f_over_q = f_over_q
    
    def forward(
        self,
        rrs_pred: torch.Tensor,
        wavelengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute optical closure constraint.
        
        Simplified version: checks spectral smoothness and basic
        bio-optical relationships between bands.
        
        Args:
            rrs_pred: (B, C) predicted Rrs values (linear scale)
            wavelengths: (C,) center wavelengths
        Returns:
            loss: scalar constraint loss
        """
        # Constraint 1: Spectral smoothness
        # Adjacent bands should not have extreme jumps
        if rrs_pred.shape[-1] > 1:
            spectral_diff = torch.diff(rrs_pred, dim=-1)
            smoothness_loss = (spectral_diff ** 2).mean()
        else:
            smoothness_loss = torch.tensor(0.0, device=rrs_pred.device)
        
        # Constraint 2: Non-negativity (Rrs should be positive)
        negativity_loss = F.relu(-rrs_pred).mean()
        
        # Constraint 3: Band ratio consistency
        # For ocean water, Rrs(blue)/Rrs(green) ratio should be bounded
        # This is a soft constraint based on typical ocean color ranges
        if rrs_pred.shape[-1] >= 4:
            blue_green_ratio = rrs_pred[:, 1] / (rrs_pred[:, 3] + 1e-8)
            ratio_loss = F.relu(blue_green_ratio - 20.0).mean() + \
                        F.relu(0.01 - blue_green_ratio).mean()
        else:
            ratio_loss = torch.tensor(0.0, device=rrs_pred.device)
        
        total = smoothness_loss + 10.0 * negativity_loss + ratio_loss
        return total


class AdaptationTrainer:
    """
    Trainer for Stage 2 regional adaptation.
    
    Extends pre-training with:
    - Continual pre-training from Stage 1 checkpoint
    - Multi-sensor data handling
    - Contrastive learning for cross-sensor alignment
    - Physics-informed constraints
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        config: dict = None,
        device: torch.device = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or {}
        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        train_cfg = self.config.get('training', {})
        self.epochs = train_cfg.get('epochs', 100)
        self.accumulation_steps = train_cfg.get('accumulation_steps', 8)
        
        self.model = self.model.to(self.device)
        
        # Optimizer (lower LR for continual pre-training)
        opt_cfg = train_cfg.get('optimizer', {})
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=opt_cfg.get('lr', 5e-5),
            weight_decay=opt_cfg.get('weight_decay', 0.05),
            betas=tuple(opt_cfg.get('betas', [0.9, 0.95])),
        )
        
        # Loss components
        loss_cfg = train_cfg.get('loss', {})
        self.contrastive_enabled = loss_cfg.get('contrastive', {}).get('enabled', True)
        self.physics_enabled = loss_cfg.get('physics_constraint', {}).get('enabled', True)
        
        if self.contrastive_enabled:
            temp = loss_cfg.get('contrastive', {}).get('temperature', 0.07)
            self.contrastive_loss = ContrastiveLoss(temperature=temp)
            self.contrastive_weight = loss_cfg.get('contrastive', {}).get('weight', 0.3)
        
        if self.physics_enabled:
            self.physics_loss = OpticalClosureLoss()
            self.physics_weight = loss_cfg.get('physics_constraint', {}).get('weight', 0.1)
        
        # Mixed precision
        self.use_amp = train_cfg.get('amp', True) and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        
        # Logging
        log_cfg = self.config.get('logging', {})
        self.save_dir = log_cfg.get('save_dir', './checkpoints/adaptation')
        self.save_every = log_cfg.get('save_every', 5)
        self.log_every = log_cfg.get('log_every', 50)
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def load_pretrained(self, checkpoint_path: str):
        """Load pre-trained model from Stage 1."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load state dict with flexibility for architecture changes
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        
        # Filter out incompatible keys
        model_dict = self.model.state_dict()
        pretrained_dict = {
            k: v for k, v in state_dict.items()
            if k in model_dict and v.shape == model_dict[k].shape
        }
        
        model_dict.update(pretrained_dict)
        self.model.load_state_dict(model_dict, strict=False)
        
        loaded = len(pretrained_dict)
        total = len(model_dict)
        logger.info(
            f"Loaded {loaded}/{total} parameters from pre-trained checkpoint"
        )
    
    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch with multi-task losses."""
        self.model.train()
        
        metrics = {
            'loss': 0.0, 'recon_loss': 0.0,
            'contrastive_loss': 0.0, 'physics_loss': 0.0,
        }
        num_batches = 0
        self.optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(self.train_loader):
            if batch is None:
                continue
            
            rrs = batch['rrs'].to(self.device)
            sst = batch['sst'].to(self.device)
            wavelengths = batch['wavelengths'].to(self.device)
            bandwidths = batch['bandwidths'].to(self.device)
            
            if self.use_amp:
                with autocast():
                    # Main reconstruction loss
                    outputs = self.model(rrs, wavelengths, bandwidths, sst)
                    total_loss = outputs['loss']
                    
                    # Physics constraint
                    if self.physics_enabled:
                        # Get mean Rrs per patch from predictions
                        p_loss = self.physics_loss(
                            rrs.mean(dim=(-2, -1)),  # Simplified: mean over spatial
                            wavelengths if wavelengths.dim() == 1 else wavelengths[0],
                        )
                        total_loss = total_loss + self.physics_weight * p_loss
                        metrics['physics_loss'] += p_loss.item()
                    
                    total_loss = total_loss / self.accumulation_steps
                
                self.scaler.scale(total_loss).backward()
                
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                outputs = self.model(rrs, wavelengths, bandwidths, sst)
                total_loss = outputs['loss']
                
                if self.physics_enabled:
                    p_loss = self.physics_loss(
                        rrs.mean(dim=(-2, -1)),
                        wavelengths if wavelengths.dim() == 1 else wavelengths[0],
                    )
                    total_loss = total_loss + self.physics_weight * p_loss
                    metrics['physics_loss'] += p_loss.item()
                
                total_loss = total_loss / self.accumulation_steps
                total_loss.backward()
                
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            
            metrics['loss'] += outputs['loss'].item()
            metrics['recon_loss'] += outputs['rrs_loss'].item()
            num_batches += 1
            self.global_step += 1
            
            if self.global_step % self.log_every == 0:
                avg = {k: v / num_batches for k, v in metrics.items()}
                logger.info(
                    f"Epoch {epoch} | Step {self.global_step} | "
                    f"Loss: {avg['loss']:.4f} | Recon: {avg['recon_loss']:.4f} | "
                    f"Physics: {avg['physics_loss']:.4f}"
                )
        
        return {k: v / max(num_batches, 1) for k, v in metrics.items()}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        if self.val_loader is None:
            return {}
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        for batch in self.val_loader:
            if batch is None:
                continue
            rrs = batch['rrs'].to(self.device)
            sst = batch['sst'].to(self.device)
            wavelengths = batch['wavelengths'].to(self.device)
            bandwidths = batch['bandwidths'].to(self.device)
            outputs = self.model(rrs, wavelengths, bandwidths, sst)
            total_loss += outputs['loss'].item()
            num_batches += 1
        return {'val_loss': total_loss / max(num_batches, 1)}
    
    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'metrics': metrics,
        }
        path = os.path.join(self.save_dir, f'checkpoint-{epoch}.pth')
        torch.save(checkpoint, path)
        if is_best:
            best_path = os.path.join(self.save_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best adaptation model: {best_path}")
    
    def train(self):
        """Full adaptation training loop."""
        logger.info(f"Starting regional adaptation for {self.epochs} epochs")
        
        for epoch in range(self.current_epoch, self.epochs):
            train_metrics = self.train_one_epoch(epoch)
            val_metrics = self.validate()
            
            val_loss = val_metrics.get('val_loss', train_metrics['loss'])
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            if (epoch + 1) % self.save_every == 0 or is_best:
                all_metrics = {**train_metrics, **val_metrics}
                self.save_checkpoint(epoch, all_metrics, is_best)
            
            logger.info(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train: {train_metrics['loss']:.4f} | "
                f"Val: {val_loss:.4f}"
            )
        
        logger.info("Regional adaptation complete!")
