"""
PFT Regression Head

Downstream task head for predicting phytoplankton functional type (PFT)
concentrations from the pre-trained OceanViT encoder features.

Supports multiple fine-tuning strategies:
1. Linear probing (freeze encoder, train only head)
2. Full fine-tuning (train everything)
3. LoRA fine-tuning (freeze encoder, add low-rank adapters)

References:
- Hu et al. (2021), LoRA: Low-Rank Adaptation of Large Language Models
- Zhang et al. (2026), Global PFT estimation using deep ensemble learning
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

from .ocean_vit import OceanViT


class LoRALayer(nn.Module):
    """
    Low-Rank Adaptation (LoRA) layer.
    
    Adds a low-rank decomposition to an existing linear layer:
    h = W_0 * x + (alpha / rank) * B * A * x
    
    where A and B are low-rank matrices, and W_0 is frozen.
    """
    
    def __init__(
        self,
        original_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.original_layer = original_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        
        # Low-rank matrices
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.lora_dropout = nn.Dropout(p=dropout)
        
        # Initialize A with Kaiming, B with zeros (so initial output = original)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        
        # Freeze original weights
        for param in self.original_layer.parameters():
            param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original output
        result = self.original_layer(x)
        # LoRA adaptation
        lora_out = self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
        result = result + self.scaling * lora_out
        return result


def apply_lora_to_encoder(
    encoder: OceanViT,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.1,
    target_modules: List[str] = None,
) -> OceanViT:
    """
    Apply LoRA adapters to specified modules in the encoder.
    
    Args:
        encoder: Pre-trained OceanViT encoder
        rank: LoRA rank
        alpha: LoRA scaling factor
        dropout: LoRA dropout
        target_modules: List of module name patterns to apply LoRA
    Returns:
        Modified encoder with LoRA layers
    """
    if target_modules is None:
        target_modules = ["qkv", "proj"]
    
    # Freeze all encoder parameters first
    for param in encoder.parameters():
        param.requires_grad = False
    
    # Collect modules to replace (avoid modifying during iteration)
    replacements = []
    for name, module in encoder.named_modules():
        if isinstance(module, nn.Linear):
            # Only apply LoRA to attention layers in TransformerBlocks,
            # skip layers inside nn.MultiheadAttention (e.g., out_proj)
            # and skip layers in patch_embed or other sub-modules
            is_in_block = 'blocks.' in name
            is_in_mha = 'cross_band_attn' in name or 'attn_pool' in name
            if is_in_block and not is_in_mha:
                for target in target_modules:
                    if target in name.split('.')[-1]:
                        replacements.append((name, module))
                        break
    
    for name, module in replacements:
        parent_name = '.'.join(name.split('.')[:-1])
        child_name = name.split('.')[-1]
        parent = encoder
        for part in parent_name.split('.'):
            if part:
                parent = getattr(parent, part)
        
        lora_layer = LoRALayer(
            module, rank=rank, alpha=alpha, dropout=dropout
        )
        setattr(parent, child_name, lora_layer)
    
    return encoder


class PFTRegressionHead(nn.Module):
    """
    Multi-task regression head for PFT concentration prediction.
    
    Takes the CLS token (or pooled features) from the encoder and
    predicts concentrations for multiple PFT classes.
    """
    
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dims: List[int] = [512, 256, 128],
        num_outputs: int = 7,
        dropout: float = 0.3,
        activation: str = "gelu",
        use_uncertainty_weighting: bool = True,
    ):
        super().__init__()
        self.num_outputs = num_outputs
        self.use_uncertainty_weighting = use_uncertainty_weighting
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU() if activation == "gelu" else nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim
        
        self.shared_mlp = nn.Sequential(*layers)
        
        # Per-PFT output heads (each PFT gets its own final layer)
        self.output_heads = nn.ModuleList([
            nn.Linear(prev_dim, 1) for _ in range(num_outputs)
        ])
        
        # Learnable uncertainty weights for multi-task learning
        # (Kendall et al., 2018, "Multi-Task Learning Using Uncertainty")
        if use_uncertainty_weighting:
            self.log_vars = nn.Parameter(torch.zeros(num_outputs))
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, D) encoder features (CLS token or pooled)
        Returns:
            predictions: (B, num_outputs) PFT concentrations
        """
        shared = self.shared_mlp(features)  # (B, hidden_dim[-1])
        
        outputs = []
        for head in self.output_heads:
            outputs.append(head(shared))  # (B, 1)
        
        predictions = torch.cat(outputs, dim=-1)  # (B, num_outputs)
        return predictions
    
    def compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor = None,
    ) -> dict:
        """
        Compute multi-task loss with optional uncertainty weighting.
        
        Args:
            predictions: (B, num_outputs) predicted PFT concentrations
            targets: (B, num_outputs) ground truth concentrations
            valid_mask: (B, num_outputs) binary mask for valid targets
        Returns:
            Dictionary with total_loss and per-task losses
        """
        if valid_mask is None:
            valid_mask = torch.ones_like(targets)
        
        losses = {}
        total_loss = 0.0
        
        for i in range(self.num_outputs):
            # Per-task MSE loss (on log-transformed values)
            mask_i = valid_mask[:, i].bool()
            if mask_i.sum() == 0:
                losses[f'pft_{i}_loss'] = torch.tensor(0.0, device=predictions.device)
                continue
            
            pred_i = predictions[mask_i, i]
            target_i = targets[mask_i, i]
            
            task_loss = F.mse_loss(pred_i, target_i)
            losses[f'pft_{i}_loss'] = task_loss
            
            if self.use_uncertainty_weighting:
                # Uncertainty-weighted loss
                precision = torch.exp(-self.log_vars[i])
                total_loss += precision * task_loss + self.log_vars[i]
            else:
                total_loss += task_loss
        
        losses['total_loss'] = total_loss
        return losses


class OceanPFTModel(nn.Module):
    """
    Complete model for PFT retrieval: encoder + regression head.
    
    This is the model used in Stage 3 (Downstream Fine-tuning).
    """
    
    def __init__(
        self,
        encoder: OceanViT,
        regression_head: PFTRegressionHead,
        finetune_strategy: str = "lora",
        lora_config: dict = None,
        pool_strategy: str = "cls",
    ):
        super().__init__()
        self.pool_strategy = pool_strategy
        self.finetune_strategy = finetune_strategy
        
        # Apply fine-tuning strategy to encoder
        if finetune_strategy == "lora" and lora_config:
            self.encoder = apply_lora_to_encoder(
                encoder,
                rank=lora_config.get('rank', 16),
                alpha=lora_config.get('alpha', 32),
                dropout=lora_config.get('dropout', 0.1),
                target_modules=lora_config.get('target_modules', ['qkv', 'proj']),
            )
        elif finetune_strategy == "linear_probe":
            self.encoder = encoder
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:  # full fine-tuning
            self.encoder = encoder
        
        self.regression_head = regression_head
        
        # Optional: feature aggregation for non-CLS pooling
        if pool_strategy == "attention_pool":
            self.attn_pool = nn.MultiheadAttention(
                embed_dim=encoder.embed_dim,
                num_heads=1,
                batch_first=True,
            )
            self.pool_query = nn.Parameter(
                torch.randn(1, 1, encoder.embed_dim) * 0.02
            )
    
    def forward(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
        bandwidths: torch.Tensor,
        sst: torch.Tensor = None,
        geo_coords: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass for PFT prediction.
        
        Args:
            x: (B, C, H, W) multi-spectral Rrs image
            wavelengths: center wavelengths
            bandwidths: bandwidths
            sst: sea surface temperature
            geo_coords: geographic coordinates
        Returns:
            predictions: (B, num_outputs) PFT concentrations
        """
        # Get encoder features
        features = self.encoder.forward_features(
            x, wavelengths, bandwidths, sst, geo_coords
        )  # (B, N+1, D)
        
        # Pool features
        if self.pool_strategy == "cls":
            pooled = features[:, 0]  # CLS token
        elif self.pool_strategy == "mean":
            pooled = features[:, 1:].mean(dim=1)  # Mean of patch tokens
        elif self.pool_strategy == "attention_pool":
            query = self.pool_query.expand(features.shape[0], -1, -1)
            pooled, _ = self.attn_pool(query, features, features)
            pooled = pooled.squeeze(1)
        else:
            pooled = features[:, 0]
        
        # Predict PFT concentrations
        predictions = self.regression_head(pooled)
        
        return predictions
    
    def get_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())


def build_pft_model(
    encoder: OceanViT,
    config: dict,
) -> OceanPFTModel:
    """Build PFT model from configuration."""
    model_cfg = config.get('model', {})
    head_cfg = model_cfg.get('regression_head', {})
    
    regression_head = PFTRegressionHead(
        input_dim=encoder.embed_dim,
        hidden_dims=head_cfg.get('hidden_dims', [512, 256, 128]),
        num_outputs=head_cfg.get('num_outputs', 7),
        dropout=head_cfg.get('dropout', 0.3),
        activation=head_cfg.get('activation', 'gelu'),
    )
    
    lora_config = model_cfg.get('lora', {})
    
    return OceanPFTModel(
        encoder=encoder,
        regression_head=regression_head,
        finetune_strategy=model_cfg.get('finetune_strategy', 'lora'),
        lora_config=lora_config,
    )
