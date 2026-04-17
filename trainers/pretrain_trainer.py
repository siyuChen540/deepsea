"""
Stage 1: Global Pre-training Trainer

Handles the self-supervised pre-training of OceanMAE on global MODIS data.
Implements masked autoencoder training with cosine learning rate scheduling.
"""

import os
import time
import math
import logging
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class PretrainTrainer:
    """
    Trainer for Stage 1 global pre-training.
    
    Implements:
    - Masked autoencoder training loop
    - Cosine learning rate scheduling with warmup
    - Mixed precision training
    - Gradient accumulation
    - Checkpoint saving and resuming
    - Logging to TensorBoard/WandB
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
        
        # Training config
        train_cfg = self.config.get('training', {})
        self.epochs = train_cfg.get('epochs', 200)
        self.accumulation_steps = train_cfg.get('accumulation_steps', 4)
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Optimizer
        opt_cfg = train_cfg.get('optimizer', {})
        self.optimizer = self._build_optimizer(opt_cfg)
        
        # Scheduler
        sched_cfg = train_cfg.get('scheduler', {})
        self.scheduler = self._build_scheduler(sched_cfg)
        
        # Mixed precision
        self.use_amp = train_cfg.get('amp', True) and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        
        # Logging
        log_cfg = self.config.get('logging', {})
        self.save_dir = log_cfg.get('save_dir', './checkpoints/pretrain')
        self.save_every = log_cfg.get('save_every', 10)
        self.log_every = log_cfg.get('log_every', 100)
        os.makedirs(self.save_dir, exist_ok=True)
        
        # State
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # WandB
        self.use_wandb = log_cfg.get('use_wandb', False)
        if self.use_wandb:
            try:
                import wandb
                wandb.init(
                    project=log_cfg.get('project', 'OceanPFT-FM'),
                    name=log_cfg.get('run_name', 'pretrain'),
                    config=self.config,
                )
            except ImportError:
                self.use_wandb = False
    
    def _build_optimizer(self, opt_cfg: dict) -> torch.optim.Optimizer:
        """Build optimizer with weight decay."""
        lr = opt_cfg.get('lr', 1.5e-4)
        weight_decay = opt_cfg.get('weight_decay', 0.05)
        betas = tuple(opt_cfg.get('betas', [0.9, 0.95]))
        
        # Separate weight decay for different parameter groups
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'norm' in name or 'cls_token' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        param_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ]
        
        return torch.optim.AdamW(param_groups, lr=lr, betas=betas)
    
    def _build_scheduler(self, sched_cfg: dict):
        """Build learning rate scheduler."""
        warmup_epochs = sched_cfg.get('warmup_epochs', 20)
        min_lr = sched_cfg.get('min_lr', 1e-6)
        
        # Custom cosine scheduler with warmup
        return CosineWarmupScheduler(
            self.optimizer,
            warmup_epochs=warmup_epochs,
            total_epochs=self.epochs,
            min_lr=min_lr,
        )
    
    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        total_rrs_loss = 0.0
        total_sst_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(self.train_loader):
            if batch is None:
                continue
            
            # Move to device
            rrs = batch['rrs'].to(self.device)
            sst = batch['sst'].to(self.device)
            wavelengths = batch['wavelengths'].to(self.device)
            bandwidths = batch['bandwidths'].to(self.device)
            
            # Forward pass
            if self.use_amp:
                with autocast():
                    outputs = self.model(rrs, wavelengths, bandwidths, sst)
                    loss = outputs['loss'] / self.accumulation_steps
                
                self.scaler.scale(loss).backward()
                
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                outputs = self.model(rrs, wavelengths, bandwidths, sst)
                loss = outputs['loss'] / self.accumulation_steps
                loss.backward()
                
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            
            # Accumulate metrics
            total_loss += outputs['loss'].item()
            total_rrs_loss += outputs['rrs_loss'].item()
            total_sst_loss += outputs['sst_loss'].item()
            num_batches += 1
            self.global_step += 1
            
            # Log
            if self.global_step % self.log_every == 0:
                avg_loss = total_loss / num_batches
                logger.info(
                    f"Epoch {epoch} | Step {self.global_step} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"Rrs Loss: {total_rrs_loss/num_batches:.4f} | "
                    f"SST Loss: {total_sst_loss/num_batches:.4f} | "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
                )
                
                if self.use_wandb:
                    import wandb
                    wandb.log({
                        'train/loss': avg_loss,
                        'train/rrs_loss': total_rrs_loss / num_batches,
                        'train/sst_loss': total_sst_loss / num_batches,
                        'train/lr': self.optimizer.param_groups[0]['lr'],
                        'train/epoch': epoch,
                        'train/step': self.global_step,
                    })
        
        metrics = {
            'loss': total_loss / max(num_batches, 1),
            'rrs_loss': total_rrs_loss / max(num_batches, 1),
            'sst_loss': total_sst_loss / max(num_batches, 1),
        }
        
        return metrics
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation."""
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
        
        metrics = {'val_loss': total_loss / max(num_batches, 1)}
        return metrics
    
    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'metrics': metrics,
        }
        
        # Save periodic checkpoint
        path = os.path.join(self.save_dir, f'checkpoint-{epoch}.pth')
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint: {path}")
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.save_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model: {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Resume from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        logger.info(f"Resumed from epoch {self.current_epoch}")
    
    def train(self):
        """Full training loop."""
        logger.info(f"Starting pre-training for {self.epochs} epochs")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.current_epoch, self.epochs):
            # Update learning rate
            self.scheduler.step(epoch)
            
            # Train
            train_metrics = self.train_one_epoch(epoch)
            
            # Validate
            val_metrics = self.validate()
            
            # Check if best
            val_loss = val_metrics.get('val_loss', train_metrics['loss'])
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            # Save checkpoint
            if (epoch + 1) % self.save_every == 0 or is_best:
                all_metrics = {**train_metrics, **val_metrics}
                self.save_checkpoint(epoch, all_metrics, is_best)
            
            # Log epoch summary
            logger.info(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Best: {self.best_val_loss:.4f}"
            )
        
        logger.info("Pre-training complete!")


class CosineWarmupScheduler:
    """Cosine learning rate scheduler with linear warmup."""
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr: float = 1e-6,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]
    
    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            # Linear warmup
            scale = (epoch + 1) / self.warmup_epochs
        else:
            # Cosine decay
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            scale = 0.5 * (1 + math.cos(math.pi * progress))
        
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = max(self.min_lr, base_lr * scale)
