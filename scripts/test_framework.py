#!/usr/bin/env python3
"""
End-to-end test of the OceanPFT-FM framework using synthetic data.
Validates all three stages of the pipeline.
"""

import os
import sys
import torch
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

device = torch.device('cpu')


def test_spectral_embedding():
    """Test sensor-agnostic spectral embedding."""
    logger.info("=" * 50)
    logger.info("Test 1: Spectral Embedding")
    logger.info("=" * 50)
    
    from models.spectral_embedding import (
        WavelengthPositionalEncoding,
        SpectralBandEncoder,
        SensorAgnosticPatchEmbedding,
    )
    
    # Test wavelength encoding
    wpe = WavelengthPositionalEncoding(d_model=256)
    wavelengths = torch.tensor([[412.0, 443.0, 488.0, 531.0, 547.0, 667.0]])
    encoding = wpe(wavelengths)
    assert encoding.shape == (1, 6, 256), f"Expected (1,6,256), got {encoding.shape}"
    logger.info(f"  WavelengthPE output: {encoding.shape}")
    
    # Test band encoder
    encoder = SpectralBandEncoder(hidden_dim=256, output_dim=768)
    values = torch.randn(2, 6)
    wl = wavelengths.expand(2, -1)
    bw = torch.tensor([[15., 10., 10., 10., 10., 10.]]).expand(2, -1)
    emb = encoder(values, wl, bw)
    assert emb.shape == (2, 6, 768), f"Expected (2,6,768), got {emb.shape}"
    logger.info(f"  SpectralBandEncoder output: {emb.shape}")
    
    # Test patch embedding with different band counts
    patch_emb = SensorAgnosticPatchEmbedding(img_size=64, patch_size=8, embed_dim=768)
    
    # MODIS: 6 bands
    x_modis = torch.randn(2, 6, 64, 64)
    wl_modis = torch.tensor([412., 443., 488., 531., 547., 667.])
    bw_modis = torch.tensor([15., 10., 10., 10., 10., 10.])
    sst = torch.randn(2, 1, 64, 64)
    tokens_modis = patch_emb(x_modis, wl_modis, bw_modis, sst)
    logger.info(f"  MODIS (6 bands) -> tokens: {tokens_modis.shape}")
    
    # OLCI: 13 bands (same model!)
    x_olci = torch.randn(2, 13, 64, 64)
    wl_olci = torch.tensor([400., 412.5, 442.5, 490., 510., 560., 620., 665., 673.75, 681.25, 708.75, 753.75, 778.75])
    bw_olci = torch.tensor([15., 10., 10., 10., 10., 10., 10., 10., 7.5, 7.5, 10., 7.5, 15.])
    tokens_olci = patch_emb(x_olci, wl_olci, bw_olci, sst)
    logger.info(f"  OLCI (13 bands) -> tokens: {tokens_olci.shape}")
    
    assert tokens_modis.shape == tokens_olci.shape, "Sensor-agnostic: same output shape for different sensors!"
    logger.info("  [PASS] Sensor-agnostic embedding works for different band counts!")
    return True


def test_ocean_vit():
    """Test OceanViT backbone."""
    logger.info("=" * 50)
    logger.info("Test 2: OceanViT Backbone")
    logger.info("=" * 50)
    
    from models.ocean_vit import OceanViT
    
    vit = OceanViT(
        img_size=64, patch_size=8, embed_dim=384,
        depth=6, num_heads=6, spectral_hidden_dim=128,
    )
    
    x = torch.randn(2, 6, 64, 64)
    wl = torch.tensor([412., 443., 488., 531., 547., 667.])
    bw = torch.tensor([15., 10., 10., 10., 10., 10.])
    sst = torch.randn(2, 1, 64, 64)
    
    # CLS token output
    cls_out = vit(x, wl, bw, sst)
    logger.info(f"  CLS output: {cls_out.shape}")
    assert cls_out.shape == (2, 384)
    
    # Full features
    features = vit.forward_features(x, wl, bw, sst)
    num_patches = (64 // 8) ** 2
    logger.info(f"  Full features: {features.shape} (expected: (2, {num_patches+1}, 384))")
    assert features.shape == (2, num_patches + 1, 384)
    
    params = sum(p.numel() for p in vit.parameters())
    logger.info(f"  Parameters: {params:,}")
    logger.info("  [PASS] OceanViT works correctly!")
    return True


def test_ocean_mae():
    """Test OceanMAE pre-training model."""
    logger.info("=" * 50)
    logger.info("Test 3: OceanMAE Pre-training")
    logger.info("=" * 50)
    
    from models.ocean_mae import OceanMAE
    
    mae = OceanMAE(
        img_size=64, patch_size=8,
        encoder_embed_dim=384, encoder_depth=4, encoder_num_heads=6,
        decoder_embed_dim=256, decoder_depth=2, decoder_num_heads=8,
        spectral_hidden_dim=128, mask_ratio=0.75,
    )
    
    x = torch.randn(2, 6, 64, 64)
    wl = torch.tensor([412., 443., 488., 531., 547., 667.])
    bw = torch.tensor([15., 10., 10., 10., 10., 10.])
    sst = torch.randn(2, 1, 64, 64)
    
    outputs = mae(x, wl, bw, sst)
    
    logger.info(f"  Total loss: {outputs['loss'].item():.4f}")
    logger.info(f"  Rrs loss: {outputs['rrs_loss'].item():.4f}")
    logger.info(f"  SST loss: {outputs['sst_loss'].item():.4f}")
    logger.info(f"  Mask shape: {outputs['mask'].shape}")
    logger.info(f"  Mask ratio: {outputs['mask'].float().mean().item():.2f}")
    
    # Test backward pass
    outputs['loss'].backward()
    logger.info("  [PASS] OceanMAE forward + backward pass works!")
    return True


def test_pft_model():
    """Test PFT fine-tuning model with LoRA."""
    logger.info("=" * 50)
    logger.info("Test 4: PFT Model with LoRA")
    logger.info("=" * 50)
    
    from models.ocean_vit import OceanViT
    from models.pft_head import PFTRegressionHead, OceanPFTModel, build_pft_model
    
    # Create encoder
    encoder = OceanViT(
        img_size=64, patch_size=8, embed_dim=384,
        depth=4, num_heads=6, spectral_hidden_dim=128,
    )
    
    # Build PFT model with LoRA
    config = {
        'model': {
            'finetune_strategy': 'lora',
            'lora': {'rank': 8, 'alpha': 16, 'dropout': 0.1, 'target_modules': ['qkv', 'proj']},
            'regression_head': {
                'hidden_dims': [256, 128],
                'num_outputs': 7,
                'dropout': 0.3,
                'activation': 'gelu',
            },
        }
    }
    
    pft_model = build_pft_model(encoder, config)
    
    trainable = pft_model.get_trainable_params()
    total = pft_model.get_total_params()
    logger.info(f"  Trainable: {trainable:,} / Total: {total:,} ({100*trainable/total:.1f}%)")
    
    # Forward pass
    x = torch.randn(4, 6, 64, 64)  # Tile pixel to patch
    wl = torch.tensor([412., 443., 488., 531., 547., 667.])
    bw = torch.tensor([15., 10., 10., 10., 10., 10.])
    sst = torch.randn(4, 1, 64, 64)
    
    predictions = pft_model(x, wl, bw, sst)
    logger.info(f"  Predictions shape: {predictions.shape}")
    assert predictions.shape == (4, 7), f"Expected (4,7), got {predictions.shape}"
    
    # Test loss computation
    targets = torch.randn(4, 7)
    valid_mask = torch.ones(4, 7)
    losses = pft_model.regression_head.compute_loss(predictions, targets, valid_mask)
    logger.info(f"  Total loss: {losses['total_loss'].item():.4f}")
    
    # Backward
    losses['total_loss'].backward()
    logger.info("  [PASS] PFT model with LoRA works correctly!")
    return True


def test_synthetic_training():
    """Test a few training steps with synthetic data."""
    logger.info("=" * 50)
    logger.info("Test 5: Synthetic Training Loop")
    logger.info("=" * 50)
    
    from models.ocean_mae import OceanMAE
    from data.modis_dataset import SyntheticOceanDataset
    
    # Small model for testing
    mae = OceanMAE(
        img_size=64, patch_size=8,
        encoder_embed_dim=192, encoder_depth=2, encoder_num_heads=3,
        decoder_embed_dim=128, decoder_depth=1, decoder_num_heads=4,
        spectral_hidden_dim=64, mask_ratio=0.75,
    )
    
    dataset = SyntheticOceanDataset(num_samples=32, patch_size=64)
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True)
    
    optimizer = torch.optim.AdamW(mae.parameters(), lr=1e-3)
    
    mae.train()
    for step, batch in enumerate(loader):
        rrs = batch['rrs']
        sst = batch['sst']
        wl = batch['wavelengths']
        bw = batch['bandwidths']
        
        outputs = mae(rrs, wl, bw, sst)
        loss = outputs['loss']
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        logger.info(f"  Step {step}: loss = {loss.item():.4f}")
        
        if step >= 3:
            break
    
    logger.info("  [PASS] Training loop works!")
    return True


def main():
    logger.info("=" * 60)
    logger.info("OceanPFT-FM Framework Validation Tests")
    logger.info("=" * 60)
    
    results = {}
    
    tests = [
        ("Spectral Embedding", test_spectral_embedding),
        ("OceanViT Backbone", test_ocean_vit),
        ("OceanMAE Pre-training", test_ocean_mae),
        ("PFT Model + LoRA", test_pft_model),
        ("Synthetic Training", test_synthetic_training),
    ]
    
    for name, test_fn in tests:
        try:
            results[name] = test_fn()
        except Exception as e:
            logger.error(f"  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()
            results[name] = False
    
    # Summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        logger.info(f"  [{status}] {name}")
    
    all_passed = all(results.values())
    logger.info(f"\n{'All tests passed!' if all_passed else 'Some tests failed.'}")
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
