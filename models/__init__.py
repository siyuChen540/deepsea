"""
OceanPFT-FM Model Components

- spectral_embedding: Sensor-agnostic spectral encoding
- ocean_vit: Vision Transformer backbone for ocean data
- ocean_mae: Masked Autoencoder for self-supervised pre-training
- pft_head: PFT regression head for downstream fine-tuning
"""

from .spectral_embedding import (
    WavelengthPositionalEncoding,
    SpectralBandEncoder,
    SensorAgnosticPatchEmbedding,
    SpatialPositionalEncoding,
)
from .ocean_vit import OceanViT
from .ocean_mae import OceanMAE, build_ocean_mae
from .pft_head import (
    LoRALayer,
    PFTRegressionHead,
    OceanPFTModel,
    build_pft_model,
    apply_lora_to_encoder,
)

__all__ = [
    'WavelengthPositionalEncoding',
    'SpectralBandEncoder',
    'SensorAgnosticPatchEmbedding',
    'SpatialPositionalEncoding',
    'OceanViT',
    'OceanMAE',
    'build_ocean_mae',
    'LoRALayer',
    'PFTRegressionHead',
    'OceanPFTModel',
    'build_pft_model',
    'apply_lora_to_encoder',
]
