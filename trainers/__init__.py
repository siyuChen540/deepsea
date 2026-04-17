"""
OceanPFT-FM Trainers

Training logic for each stage of the pipeline:
- PretrainTrainer: Stage 1 global self-supervised pre-training
- AdaptationTrainer: Stage 2 regional continual pre-training
- FinetuneTrainer: Stage 3 downstream supervised fine-tuning
"""

from .pretrain_trainer import PretrainTrainer
from .adaptation_trainer import AdaptationTrainer
from .finetune_trainer import FinetuneTrainer
