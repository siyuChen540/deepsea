# OceanPFT-FM: Ocean Phytoplankton Functional Type Foundation Model

A foundation model framework for remote sensing retrieval of phytoplankton functional types (PFTs), inspired by the pretrain-finetune paradigm of large language models.

## Architecture

The model follows a three-stage training pipeline:

1. **Stage 1 - Global Pre-training**: Self-supervised masked autoencoder pre-training on global MODIS Aqua L3 data (Rrs + SST)
2. **Stage 2 - Regional Adaptation**: Continual pre-training on Sentinel-3 OLCI / HY-1C data for South China Sea & Pearl River Estuary
3. **Stage 3 - Downstream Fine-tuning**: Supervised fine-tuning with in-situ PFT labels

## Project Structure

```
OceanPFT-FM/
├── configs/                 # Configuration files for each training stage
│   ├── pretrain_global.yaml
│   ├── adapt_regional.yaml
│   └── finetune_pft.yaml
├── data/                    # Data loading and preprocessing
│   ├── __init__.py
│   ├── modis_dataset.py     # MODIS Aqua L3 dataset
│   ├── sentinel3_dataset.py # Sentinel-3 OLCI dataset
│   ├── matchup_dataset.py   # In-situ matchup dataset for fine-tuning
│   └── download_utils.py    # Data download utilities
├── models/                  # Model architectures
│   ├── __init__.py
│   ├── spectral_embedding.py    # Sensor-agnostic spectral embedding
│   ├── ocean_mae.py             # Masked Autoencoder for ocean data
│   ├── ocean_vit.py             # Vision Transformer backbone
│   └── pft_head.py              # PFT regression head
├── trainers/                # Training logic for each stage
│   ├── __init__.py
│   ├── pretrain_trainer.py      # Stage 1: Global pre-training
│   ├── adaptation_trainer.py    # Stage 2: Regional adaptation
│   └── finetune_trainer.py      # Stage 3: Downstream fine-tuning
├── utils/                   # Utility functions
│   ├── __init__.py
│   ├── metrics.py               # Evaluation metrics
│   ├── visualization.py         # Plotting and visualization
│   └── ocean_physics.py         # Physical constraints (QAA, etc.)
├── scripts/                 # Entry point scripts
│   ├── run_pretrain.py
│   ├── run_adaptation.py
│   └── run_finetune.py
├── notebooks/               # Jupyter notebooks for exploration
├── requirements.txt
└── README.md
```

## Requirements

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# Stage 1: Global Pre-training
python scripts/run_pretrain.py --config configs/pretrain_global.yaml

# Stage 2: Regional Adaptation
python scripts/run_adaptation.py --config configs/adapt_regional.yaml

# Stage 3: Fine-tuning for PFT retrieval
python scripts/run_finetune.py --config configs/finetune_pft.yaml
```

## Citation

If you use this code, please cite the relevant works that inspired this framework.
