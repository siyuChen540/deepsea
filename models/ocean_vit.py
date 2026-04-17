"""
Ocean Vision Transformer (OceanViT) Backbone

A ViT encoder designed for ocean remote sensing data, with sensor-agnostic
spectral embedding and spatial positional encoding.

References:
- Dosovitskiy et al. (2021), An Image is Worth 16x16 Words, ICLR
- He et al. (2022), Masked Autoencoders Are Scalable Vision Learners, CVPR
- Dawson et al. (2025), A Sentinel-3 foundation model for ocean colour
"""

import torch
import torch.nn as nn
from functools import partial

from .spectral_embedding import (
    SensorAgnosticPatchEmbedding,
    SpatialPositionalEncoding,
)


class Attention(nn.Module):
    """Multi-head self-attention with optional LoRA support."""
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MLP(nn.Module):
    """Feed-forward network with GELU activation."""
    
    def __init__(
        self,
        in_features: int,
        hidden_features: int = None,
        out_features: int = None,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """Standard Transformer encoder block with pre-norm."""
    
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            drop=drop,
        )
        # Stochastic depth (drop path)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class DropPath(nn.Module):
    """Drop paths (stochastic depth) per sample."""
    
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        output = x / keep_prob * random_tensor
        return output


class OceanViT(nn.Module):
    """
    Ocean Vision Transformer Encoder.
    
    Sensor-agnostic design that accepts multi-spectral data from any
    ocean color sensor (MODIS, Sentinel-3 OLCI, HY-1C, etc.).
    """
    
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        spectral_hidden_dim: int = 256,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2
        num_patches_side = img_size // patch_size
        
        # Sensor-agnostic patch embedding
        self.patch_embed = SensorAgnosticPatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            spectral_hidden_dim=spectral_hidden_dim,
        )
        
        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Spatial positional encoding
        self.pos_embed = SpatialPositionalEncoding(
            embed_dim=embed_dim,
            num_patches_h=num_patches_side,
            num_patches_w=num_patches_side,
        )
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # Transformer blocks with stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
            )
            for i in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_module_weights)
        
    def _init_module_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
    
    def forward_features(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
        bandwidths: torch.Tensor,
        sst: torch.Tensor = None,
        geo_coords: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Extract features from multi-spectral ocean data.
        
        Args:
            x: (B, C, H, W) multi-spectral Rrs image
            wavelengths: (B, C) or (C,) center wavelengths
            bandwidths: (B, C) or (C,) bandwidths
            sst: (B, 1, H, W) sea surface temperature
            geo_coords: (B, N, 2) geographic coordinates per patch
        Returns:
            features: (B, N+1, D) encoded features (including CLS token)
        """
        B = x.shape[0]
        
        # Patch embedding
        tokens = self.patch_embed(x, wavelengths, bandwidths, sst)  # (B, N, D)
        
        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)  # (B, N+1, D)
        
        # Add positional encoding (skip CLS token position)
        patch_tokens = tokens[:, 1:, :]
        patch_tokens = self.pos_embed(patch_tokens, geo_coords)
        tokens = torch.cat([tokens[:, :1, :], patch_tokens], dim=1)
        tokens = self.pos_drop(tokens)
        
        # Transformer blocks
        for block in self.blocks:
            tokens = block(tokens)
        
        tokens = self.norm(tokens)
        return tokens
    
    def forward(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
        bandwidths: torch.Tensor,
        sst: torch.Tensor = None,
        geo_coords: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass returning CLS token features.
        """
        features = self.forward_features(x, wavelengths, bandwidths, sst, geo_coords)
        return features[:, 0]  # CLS token: (B, D)
    
    def get_intermediate_features(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
        bandwidths: torch.Tensor,
        sst: torch.Tensor = None,
        layers: list = None,
    ) -> list:
        """
        Get features from intermediate transformer layers.
        Useful for multi-scale feature extraction in downstream tasks.
        """
        B = x.shape[0]
        tokens = self.patch_embed(x, wavelengths, bandwidths, sst)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)
        
        patch_tokens = tokens[:, 1:, :]
        patch_tokens = self.pos_embed(patch_tokens)
        tokens = torch.cat([tokens[:, :1, :], patch_tokens], dim=1)
        tokens = self.pos_drop(tokens)
        
        if layers is None:
            layers = list(range(len(self.blocks)))
        
        intermediate = []
        for i, block in enumerate(self.blocks):
            tokens = block(tokens)
            if i in layers:
                intermediate.append(self.norm(tokens))
        
        return intermediate
