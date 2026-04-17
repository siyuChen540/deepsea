"""
Sensor-Agnostic Spectral Embedding Module

This module encodes spectral bands from any satellite sensor into a unified
embedding space. Instead of using fixed channel dimensions, each band is
encoded along with its physical metadata (center wavelength and bandwidth),
enabling the model to accept inputs from MODIS, Sentinel-3, HY-1C, etc.

Inspired by:
- Zheng (2025), Transformer-Based Sensor-Agnostic Model, IEEE TGRS
- Hong et al. (2024), SpectralGPT, IEEE TPAMI
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class WavelengthPositionalEncoding(nn.Module):
    """
    Encode the center wavelength of each band using sinusoidal positional
    encoding, similar to how Transformers encode token positions.
    
    This allows the model to understand the spectral ordering and spacing
    of bands from any sensor without retraining.
    """
    
    def __init__(self, d_model: int, max_wavelength: float = 1000.0):
        super().__init__()
        self.d_model = d_model
        self.max_wavelength = max_wavelength
        
    def forward(self, wavelengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            wavelengths: (B, C) tensor of center wavelengths in nm
        Returns:
            encoding: (B, C, d_model) positional encoding
        """
        # Normalize wavelengths to [0, 1] range
        normalized = wavelengths / self.max_wavelength  # (B, C)
        
        # Create sinusoidal encoding
        dim = self.d_model
        pe = torch.zeros(*wavelengths.shape, dim, device=wavelengths.device)
        
        position = normalized.unsqueeze(-1)  # (B, C, 1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, device=wavelengths.device).float()
            * (-math.log(10000.0) / dim)
        )  # (dim/2,)
        
        pe[..., 0::2] = torch.sin(position * div_term)
        pe[..., 1::2] = torch.cos(position * div_term)
        
        return pe


class SpectralBandEncoder(nn.Module):
    """
    Encode a single spectral band's reflectance value along with its
    physical metadata (wavelength, bandwidth) into a feature vector.
    """
    
    def __init__(self, hidden_dim: int = 256, output_dim: int = 768):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Encode the reflectance value
        self.value_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Encode bandwidth information
        self.bandwidth_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, hidden_dim),
        )
        
        # Wavelength positional encoding
        self.wavelength_pe = WavelengthPositionalEncoding(hidden_dim)
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )
        
    def forward(
        self,
        values: torch.Tensor,
        wavelengths: torch.Tensor,
        bandwidths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            values: (B, C) spectral reflectance values
            wavelengths: (B, C) center wavelengths in nm
            bandwidths: (B, C) bandwidths in nm
        Returns:
            embeddings: (B, C, output_dim) spectral embeddings
        """
        B, C = values.shape
        
        # Encode reflectance values
        val_emb = self.value_encoder(values.unsqueeze(-1))  # (B, C, hidden_dim)
        
        # Encode wavelength position
        wl_emb = self.wavelength_pe(wavelengths)  # (B, C, hidden_dim)
        
        # Encode bandwidth
        bw_emb = self.bandwidth_encoder(
            bandwidths.unsqueeze(-1) / 50.0  # Normalize bandwidth
        )  # (B, C, hidden_dim)
        
        # Fuse all information
        combined = torch.cat([val_emb, wl_emb, bw_emb], dim=-1)  # (B, C, hidden_dim*3)
        embeddings = self.fusion(combined)  # (B, C, output_dim)
        
        return embeddings


class SensorAgnosticPatchEmbedding(nn.Module):
    """
    Convert a multi-spectral image patch into a sequence of tokens.
    
    Unlike standard patch embeddings that use a fixed Conv2d with fixed
    input channels, this module:
    1. Encodes each spectral band independently with wavelength metadata
    2. Aggregates spectral information per spatial patch
    3. Produces a sequence of spatial tokens with spectral information
    
    This design allows the same model to process data from any sensor.
    """
    
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        embed_dim: int = 768,
        spectral_hidden_dim: int = 256,
        max_bands: int = 30,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2
        self.pixels_per_patch = patch_size * patch_size
        
        # Spectral band encoder
        self.spectral_encoder = SpectralBandEncoder(
            hidden_dim=spectral_hidden_dim,
            output_dim=embed_dim,
        )
        
        # Spatial aggregation within each patch
        self.spatial_aggregator = nn.Sequential(
            nn.Linear(self.pixels_per_patch, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        
        # Cross-band attention to fuse spectral information
        self.cross_band_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            batch_first=True,
        )
        self.band_norm = nn.LayerNorm(embed_dim)
        
        # Final projection
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        
        # SST embedding (treated as a special "band")
        self.sst_encoder = nn.Sequential(
            nn.Linear(self.pixels_per_patch, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        
    def forward(
        self,
        x: torch.Tensor,
        wavelengths: torch.Tensor,
        bandwidths: torch.Tensor,
        sst: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) multi-spectral image, C = number of Rrs bands
            wavelengths: (B, C) or (C,) center wavelengths
            bandwidths: (B, C) or (C,) bandwidths
            sst: (B, 1, H, W) sea surface temperature (optional)
        Returns:
            tokens: (B, num_patches, embed_dim) patch tokens
        """
        B, C, H, W = x.shape
        P = self.patch_size
        nP = self.num_patches
        
        # Ensure wavelengths/bandwidths have batch dimension
        if wavelengths.dim() == 1:
            wavelengths = wavelengths.unsqueeze(0).expand(B, -1)
        if bandwidths.dim() == 1:
            bandwidths = bandwidths.unsqueeze(0).expand(B, -1)
        
        # Step 1: Reshape image into patches
        # (B, C, H, W) -> (B, C, nH, P, nW, P) -> (B, C, nP, P*P)
        x_patches = rearrange(
            x, 'b c (nh p1) (nw p2) -> b c (nh nw) (p1 p2)',
            p1=P, p2=P
        )  # (B, C, nP, P*P)
        
        # Step 2: Get mean spectral value per band per patch for spectral encoding
        patch_mean_spectra = x_patches.mean(dim=-1)  # (B, C, nP) -> mean over pixels
        # Transpose to (B*nP, C) for spectral encoding
        patch_mean_flat = rearrange(patch_mean_spectra, 'b c np -> (b np) c')
        wl_expanded = wavelengths.unsqueeze(2).expand(-1, -1, nP)
        wl_flat = rearrange(wl_expanded, 'b c np -> (b np) c')
        bw_expanded = bandwidths.unsqueeze(2).expand(-1, -1, nP)
        bw_flat = rearrange(bw_expanded, 'b c np -> (b np) c')
        
        # Spectral embeddings: (B*nP, C, embed_dim)
        spectral_emb = self.spectral_encoder(patch_mean_flat, wl_flat, bw_flat)
        
        # Step 3: Cross-band attention to fuse spectral information per patch
        spectral_emb = self.band_norm(spectral_emb)
        fused_spectral, _ = self.cross_band_attn(
            spectral_emb, spectral_emb, spectral_emb
        )  # (B*nP, C, embed_dim)
        
        # Aggregate across bands: mean pooling
        patch_tokens = fused_spectral.mean(dim=1)  # (B*nP, embed_dim)
        patch_tokens = rearrange(patch_tokens, '(b np) d -> b np d', b=B)
        
        # Step 4: Add SST information if available
        if sst is not None:
            sst_patches = rearrange(
                sst, 'b 1 (nh p1) (nw p2) -> b (nh nw) (p1 p2)',
                p1=P, p2=P
            )  # (B, nP, P*P)
            sst_emb = self.sst_encoder(sst_patches)  # (B, nP, embed_dim)
            patch_tokens = patch_tokens + sst_emb
        
        # Step 5: Final projection
        tokens = self.norm(self.proj(patch_tokens))
        
        return tokens


class SpatialPositionalEncoding(nn.Module):
    """
    2D sinusoidal positional encoding for spatial patches.
    Optionally includes geographic coordinates (lat/lon).
    """
    
    def __init__(self, embed_dim: int, num_patches_h: int, num_patches_w: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches_h = num_patches_h
        self.num_patches_w = num_patches_w
        
        # Create fixed 2D sinusoidal encoding
        pe = self._create_2d_sinusoidal(embed_dim, num_patches_h, num_patches_w)
        self.register_buffer('pe', pe)
        
        # Optional: learnable geographic encoding
        self.geo_encoder = nn.Sequential(
            nn.Linear(2, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim),
        )
        
    def _create_2d_sinusoidal(self, embed_dim, h, w):
        """Create 2D sinusoidal positional encoding."""
        assert embed_dim % 4 == 0
        pe = torch.zeros(h * w, embed_dim)
        d = embed_dim // 4
        
        pos_h = torch.arange(h).unsqueeze(1).float()
        pos_w = torch.arange(w).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d, 1).float() * (-math.log(10000.0) / d))
        
        pe_h_sin = torch.sin(pos_h * div_term)  # (h, d)
        pe_h_cos = torch.cos(pos_h * div_term)  # (h, d)
        pe_w_sin = torch.sin(pos_w * div_term)  # (w, d)
        pe_w_cos = torch.cos(pos_w * div_term)  # (w, d)
        
        # Combine: repeat h encoding for each w, and vice versa
        pe_h_sin = pe_h_sin.unsqueeze(1).expand(-1, w, -1).reshape(h * w, d)
        pe_h_cos = pe_h_cos.unsqueeze(1).expand(-1, w, -1).reshape(h * w, d)
        pe_w_sin = pe_w_sin.unsqueeze(0).expand(h, -1, -1).reshape(h * w, d)
        pe_w_cos = pe_w_cos.unsqueeze(0).expand(h, -1, -1).reshape(h * w, d)
        
        pe = torch.cat([pe_h_sin, pe_h_cos, pe_w_sin, pe_w_cos], dim=-1)
        return pe.unsqueeze(0)  # (1, h*w, embed_dim)
    
    def forward(self, tokens: torch.Tensor, geo_coords: torch.Tensor = None):
        """
        Args:
            tokens: (B, N, D) patch tokens
            geo_coords: (B, N, 2) optional lat/lon coordinates per patch
        Returns:
            tokens with positional encoding added
        """
        tokens = tokens + self.pe[:, :tokens.size(1), :]
        
        if geo_coords is not None:
            # Normalize coords: lat to [-1,1], lon to [-1,1]
            normalized_coords = geo_coords.clone()
            normalized_coords[..., 0] = geo_coords[..., 0] / 90.0   # latitude
            normalized_coords[..., 1] = geo_coords[..., 1] / 180.0  # longitude
            geo_emb = self.geo_encoder(normalized_coords)
            tokens = tokens + geo_emb
        
        return tokens
