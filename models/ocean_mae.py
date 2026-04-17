"""
Ocean Masked Autoencoder (OceanMAE)

Self-supervised pre-training model that learns ocean spectral representations
by reconstructing masked patches of multi-spectral satellite imagery.

The model follows the MAE paradigm (He et al., 2022) adapted for:
1. Sensor-agnostic spectral input (variable number of bands)
2. Ocean-specific physical constraints
3. Multi-modal input (Rrs + SST)

References:
- He et al. (2022), Masked Autoencoders Are Scalable Vision Learners, CVPR
- Yang et al. (2025), OCFM, IEEE TGRS
- Dawson et al. (2025), Granite-geospatial-ocean
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np

from .ocean_vit import OceanViT, TransformerBlock
from .spectral_embedding import SensorAgnosticPatchEmbedding


class OceanMAE(nn.Module):
    """
    Masked Autoencoder for Ocean Remote Sensing Data.
    
    Pre-training strategy:
    - Randomly mask a high percentage (75-90%) of spatial patches
    - Encode only the visible patches with the ViT encoder
    - Decode all patches (visible + masked) to reconstruct the original
      multi-spectral image
    """
    
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        # Encoder config
        encoder_embed_dim: int = 768,
        encoder_depth: int = 12,
        encoder_num_heads: int = 12,
        # Decoder config
        decoder_embed_dim: int = 512,
        decoder_depth: int = 8,
        decoder_num_heads: int = 16,
        # Other config
        mlp_ratio: float = 4.0,
        spectral_hidden_dim: int = 256,
        mask_ratio: float = 0.75,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.img_size = img_size
        self.num_patches = (img_size // patch_size) ** 2
        self.norm_pix_loss = norm_pix_loss
        
        # ===================== Encoder =====================
        self.encoder = OceanViT(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=encoder_embed_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            mlp_ratio=mlp_ratio,
            spectral_hidden_dim=spectral_hidden_dim,
        )
        
        # ===================== Decoder =====================
        self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim)
        
        # Mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        
        # Decoder positional embedding (fixed sinusoidal)
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, decoder_embed_dim),
            requires_grad=False,
        )
        self._init_decoder_pos_embed()
        
        # Decoder transformer blocks
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(
                dim=decoder_embed_dim,
                num_heads=decoder_num_heads,
                mlp_ratio=mlp_ratio,
            )
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        
        # Reconstruction heads (will be set dynamically based on input)
        # For Rrs: predict per-band reflectance values for each pixel in patch
        # For SST: predict SST values for each pixel in patch
        self.max_bands = 30  # Maximum number of spectral bands
        self.rrs_head = nn.Linear(
            decoder_embed_dim,
            self.max_bands * patch_size * patch_size,
        )
        self.sst_head = nn.Linear(
            decoder_embed_dim,
            patch_size * patch_size,
        )
        
    def _init_decoder_pos_embed(self):
        """Initialize decoder positional embedding with sinusoidal encoding."""
        num_patches = self.num_patches
        embed_dim = self.decoder_pos_embed.shape[-1]
        
        # Simple 1D sinusoidal encoding
        position = torch.arange(num_patches + 1).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-np.log(10000.0) / embed_dim)
        )
        pe = torch.zeros(1, num_patches + 1, embed_dim)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.decoder_pos_embed.data.copy_(pe)
    
    def random_masking(self, x: torch.Tensor, mask_ratio: float = None):
        """
        Perform per-sample random masking by per-sample shuffling.
        
        Args:
            x: (B, N, D) sequence of patch tokens
            mask_ratio: fraction of patches to mask
        Returns:
            x_masked: (B, N_visible, D) visible tokens
            mask: (B, N) binary mask, 0 = keep, 1 = remove
            ids_restore: (B, N) indices to restore original order
        """
        if mask_ratio is None:
            mask_ratio = self.mask_ratio
            
        B, N, D = x.shape
        num_keep = int(N * (1 - mask_ratio))
        
        # Random noise for shuffling
        noise = torch.rand(B, N, device=x.device)
        
        # Sort noise to get shuffled indices
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        # Keep the first num_keep tokens
        ids_keep = ids_shuffle[:, :num_keep]
        x_masked = torch.gather(
            x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D)
        )
        
        # Generate binary mask: 0 = keep, 1 = remove
        mask = torch.ones(B, N, device=x.device)
        mask[:, :num_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        
        return x_masked, mask, ids_restore
    
    def forward_encoder(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
        bandwidths: torch.Tensor,
        sst: torch.Tensor = None,
        mask_ratio: float = None,
    ):
        """
        Encode visible patches.
        
        Returns:
            latent: (B, N_visible+1, D) encoded visible tokens + CLS
            mask: (B, N) binary mask
            ids_restore: (B, N) restore indices
        """
        B = x.shape[0]
        
        # Get patch embeddings (without CLS token)
        tokens = self.encoder.patch_embed(x, wavelengths, bandwidths, sst)
        
        # Add positional encoding
        tokens = self.encoder.pos_embed(tokens)
        
        # Masking
        tokens, mask, ids_restore = self.random_masking(tokens, mask_ratio)
        
        # Prepend CLS token
        cls_token = self.encoder.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_token, tokens], dim=1)
        
        # Apply transformer blocks
        for block in self.encoder.blocks:
            tokens = block(tokens)
        tokens = self.encoder.norm(tokens)
        
        return tokens, mask, ids_restore
    
    def forward_decoder(
        self,
        latent: torch.Tensor,
        ids_restore: torch.Tensor,
    ):
        """
        Decode all patches (visible + masked) to reconstruct the image.
        
        Args:
            latent: (B, N_visible+1, encoder_dim) encoded visible tokens
            ids_restore: (B, N) indices to restore original order
        Returns:
            rrs_pred: (B, N, max_bands * P * P) predicted Rrs
            sst_pred: (B, N, P * P) predicted SST
        """
        B = latent.shape[0]
        
        # Project encoder output to decoder dimension
        x = self.decoder_embed(latent)
        
        # Append mask tokens
        mask_tokens = self.mask_token.repeat(
            B, ids_restore.shape[1] + 1 - x.shape[1], 1
        )
        
        # Separate CLS token
        cls_token = x[:, :1, :]
        x_no_cls = x[:, 1:, :]
        
        # Unshuffle: put mask tokens in correct positions
        x_full = torch.cat([x_no_cls, mask_tokens], dim=1)
        x_full = torch.gather(
            x_full, dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, x_full.shape[-1])
        )
        
        # Re-add CLS token
        x_full = torch.cat([cls_token, x_full], dim=1)
        
        # Add decoder positional embedding
        x_full = x_full + self.decoder_pos_embed
        
        # Apply decoder transformer blocks
        for block in self.decoder_blocks:
            x_full = block(x_full)
        x_full = self.decoder_norm(x_full)
        
        # Remove CLS token
        x_full = x_full[:, 1:, :]  # (B, N, decoder_dim)
        
        # Predict Rrs and SST
        rrs_pred = self.rrs_head(x_full)   # (B, N, max_bands * P * P)
        sst_pred = self.sst_head(x_full)   # (B, N, P * P)
        
        return rrs_pred, sst_pred
    
    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Convert images to patches for loss computation.
        
        Args:
            imgs: (B, C, H, W)
        Returns:
            patches: (B, N, C * P * P)
        """
        P = self.patch_size
        B, C, H, W = imgs.shape
        assert H == W == self.img_size
        
        patches = rearrange(
            imgs, 'b c (nh p1) (nw p2) -> b (nh nw) (c p1 p2)',
            p1=P, p2=P
        )
        return patches
    
    def compute_loss(
        self,
        rrs_pred: torch.Tensor,
        sst_pred: torch.Tensor,
        rrs_target: torch.Tensor,
        sst_target: torch.Tensor,
        mask: torch.Tensor,
        num_bands: int,
    ):
        """
        Compute reconstruction loss on masked patches only.
        
        Args:
            rrs_pred: (B, N, max_bands * P * P) predicted Rrs
            sst_pred: (B, N, P * P) predicted SST
            rrs_target: (B, C, H, W) original Rrs image
            sst_target: (B, 1, H, W) original SST image
            mask: (B, N) binary mask (1 = masked)
            num_bands: actual number of Rrs bands
        Returns:
            total_loss, rrs_loss, sst_loss
        """
        P = self.patch_size
        
        # Patchify targets
        rrs_patches = self.patchify(rrs_target)  # (B, N, C*P*P)
        sst_patches = self.patchify(sst_target)  # (B, N, 1*P*P)
        
        # Trim prediction to actual number of bands
        rrs_pred_trimmed = rrs_pred[:, :, :num_bands * P * P]
        
        # Normalize targets if needed
        if self.norm_pix_loss:
            rrs_mean = rrs_patches.mean(dim=-1, keepdim=True)
            rrs_var = rrs_patches.var(dim=-1, keepdim=True)
            rrs_patches = (rrs_patches - rrs_mean) / (rrs_var + 1e-6).sqrt()
            
            sst_mean = sst_patches.mean(dim=-1, keepdim=True)
            sst_var = sst_patches.var(dim=-1, keepdim=True)
            sst_patches = (sst_patches - sst_mean) / (sst_var + 1e-6).sqrt()
        
        # MSE loss on masked patches only
        rrs_loss = F.mse_loss(rrs_pred_trimmed, rrs_patches, reduction='none')
        rrs_loss = rrs_loss.mean(dim=-1)  # (B, N)
        rrs_loss = (rrs_loss * mask).sum() / mask.sum()
        
        sst_loss = F.mse_loss(sst_pred, sst_patches, reduction='none')
        sst_loss = sst_loss.mean(dim=-1)  # (B, N)
        sst_loss = (sst_loss * mask).sum() / mask.sum()
        
        total_loss = rrs_loss + 0.5 * sst_loss
        
        return total_loss, rrs_loss, sst_loss
    
    def forward(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
        bandwidths: torch.Tensor,
        sst: torch.Tensor = None,
        mask_ratio: float = None,
    ):
        """
        Full forward pass: encode visible patches, decode all, compute loss.
        
        Args:
            x: (B, C, H, W) multi-spectral Rrs image
            wavelengths: (B, C) or (C,) center wavelengths
            bandwidths: (B, C) or (C,) bandwidths
            sst: (B, 1, H, W) sea surface temperature
            mask_ratio: override default mask ratio
        Returns:
            total_loss, rrs_loss, sst_loss, rrs_pred, mask
        """
        num_bands = x.shape[1]
        
        # Encode
        latent, mask, ids_restore = self.forward_encoder(
            x, wavelengths, bandwidths, sst, mask_ratio
        )
        
        # Decode
        rrs_pred, sst_pred = self.forward_decoder(latent, ids_restore)
        
        # Compute loss
        sst_target = sst if sst is not None else torch.zeros(
            x.shape[0], 1, self.img_size, self.img_size, device=x.device
        )
        total_loss, rrs_loss, sst_loss = self.compute_loss(
            rrs_pred, sst_pred, x, sst_target, mask, num_bands
        )
        
        return {
            'loss': total_loss,
            'rrs_loss': rrs_loss,
            'sst_loss': sst_loss,
            'rrs_pred': rrs_pred,
            'mask': mask,
        }
    
    def get_encoder(self) -> OceanViT:
        """Return the encoder for downstream tasks."""
        return self.encoder


def build_ocean_mae(config: dict) -> OceanMAE:
    """Build OceanMAE from configuration dictionary."""
    model_cfg = config.get('model', {})
    encoder_cfg = model_cfg.get('encoder', {})
    decoder_cfg = model_cfg.get('decoder', {})
    
    return OceanMAE(
        img_size=config.get('data', {}).get('patch_size', 64),
        patch_size=model_cfg.get('spatial_embedding', {}).get('patch_pixels', 8),
        encoder_embed_dim=encoder_cfg.get('embed_dim', 768),
        encoder_depth=encoder_cfg.get('depth', 12),
        encoder_num_heads=encoder_cfg.get('num_heads', 12),
        decoder_embed_dim=decoder_cfg.get('embed_dim', 512),
        decoder_depth=decoder_cfg.get('depth', 8),
        decoder_num_heads=decoder_cfg.get('num_heads', 16),
        mlp_ratio=encoder_cfg.get('mlp_ratio', 4.0),
        spectral_hidden_dim=model_cfg.get('spectral_embedding', {}).get('hidden_dim', 256),
        mask_ratio=model_cfg.get('mask_ratio', 0.75),
    )
