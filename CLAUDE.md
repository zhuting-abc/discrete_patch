# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is a time series forecasting research repository focusing on PatchTST (Patch Time Series Transformer) and related Transformer-based models with Vector Quantization (VQ) enhancements. The repository implements multiple forecasting models including PatchTST variants, traditional transformer models, and VQ-enhanced versions.

## Core Architecture

### Model Implementations
- **Base Models**: `models/PatchTST.py`, `models/Transformer.py`, `models/Informer.py`, `models/Autoformer.py`
- **Linear Baselines**: `models/DLinear.py`, `models/Linear.py`, `models/NLinear.py`
- **VQ-Enhanced Models**: `models/PatchTST_VQ.py`, `models/VQVAE.py`, `models/improved_vqvae.py`
- **Autoregressive Models**: `models/TimeLM_AR.py`, `models/PatchTST_AR.py`, `models/TimeLM_DecoderOnly.py`

### Key Components
- **PatchTST Backbone**: `layers/PatchTST_backbone.py` - Core patch-based transformer architecture
- **VQ Layers**: `layers/PatchTST_layers.py`, `models/stable_vq_quantizer.py` - Vector quantization implementations
- **Normalization**: `layers/RevIN.py` - Reversible Instance Normalization
- **Data Processing**: `data_provider/data_factory.py` - Dataset loading and preprocessing

### Experiment Framework
- **Main Experiment**: `exp/exp_main.py` - Unified training/testing pipeline
- **Baseline**: `exp/exp_basic.py` - Base experiment class
- **Enhanced**: `exp/exp_main_with_logging.py` - Extended with detailed logging

## Common Development Commands

### Running Experiments

#### Single Model Training
```bash
# Basic PatchTST training
python run_longExp.py \
    --model PatchTST \
    --data ETTh1 \
    --seq_len 336 \
    --pred_len 96 \
    --batch_size 32 \
    --train_epochs 30 \
    --learning_rate 0.0001

# VQ-Enhanced PatchTST
python simple_vq_patchtst.py \
    --seq_len 336 \
    --pred_len 96 \
    --d_model 64 \
    --train_epochs 10

# Test PatchTST_AR model
python test_patchtst_ar.py
```

#### Batch Experiments
```bash
# Run all datasets for a model (ETTh1, ETTm1, ETTm2, weather)
./run_all_datasets.sh PatchTST
./run_all_datasets.sh DLinear

# Background execution
nohup ./run_all_datasets.sh PatchTST > run.log 2>&1 &
```

### Model Testing
```bash
# Quick model validation
python test_patchtst_ar.py

# Run specific test with custom config
python -c "
from models.PatchTST_AR import Model
from simple_vq_patchtst import SimpleConfig
import torch

args = SimpleConfig('test')
model = Model(args)
print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
"
```

### Key Training Parameters
- **PatchTST Standard**: `--d_model 128 --n_heads 16 --patch_len 16 --stride 8`
- **VQ Models**: `--use_vq True --num_embeddings 256 --embedding_dim 64`
- **Autoregressive**: `--model TimeLM_AR --decode_strategy topk`
- **RevIN**: `--revin 1 --affine 0 --subtract_last 0`

## Dataset Configuration

### Supported Datasets
- **ETTh1/ETTm1/ETTm2**: Electricity Transformer Temperature (7 features)
- **Weather**: Weather forecasting (21 features)
- **Custom**: Support for additional CSV datasets

### Dataset Path Structure
```
./dataset/
├── ETTh1.csv
├── ETTm1.csv
├── ETTm2.csv
└── weather.csv
```

### Data Format
- CSV format with timestamp features
- Multiple feature columns (7 for ETT datasets, 21 for weather)
- Target prediction columns included in feature set

## Model Architecture Patterns

### PatchTST Variants
1. **PatchTST**: Standard patch-based transformer
2. **PatchTST_AR**: Autoregressive version with teacher forcing
3. **PatchTST_VQ**: VQ-enhanced with discrete representations

### VQ Integration
- Codebook size typically 256 embeddings
- Straight-through estimator for gradients
- Commitment loss for training stability
- RevIN normalization for input preprocessing

### Training Features
- Early stopping with configurable patience
- Learning rate scheduling (TST, type1, type2, type3)
- Multi-GPU support via DataParallel
- Automatic mixed precision (AMP) support

## Development Workflow

### Adding New Models
1. Create model class in `models/` directory
2. Update `exp/exp_main.py` model dictionary
3. Add model-specific arguments to argument parser
4. Test with `run_longExp.py`

### VQ Model Development
- Use `SimpleVQLayer` as base implementation
- Ensure proper gradient flow with straight-through estimator
- Monitor codebook usage and quantization error
- Apply RevIN normalization for better convergence

### Experiment Validation
Always run model tests before full training:
```bash
python test_patchtst_ar.py  # For PatchTST_AR variants
```

### Debugging Common Issues
- **Codebook Collapse**: Check codebook gradients, increase commitment cost
- **Poor Convergence**: Verify RevIN parameters, adjust learning rate
- **Memory Issues**: Reduce batch size, use gradient accumulation
- **Dataset Path**: Verify `--root_path` points to correct dataset location

## Configuration Notes

### Default Hyperparameters
- **Sequence Length**: 336 (input), variable (prediction)
- **Patch Configuration**: patch_len=16, stride=8
- **Transformer**: d_model=128, n_heads=16, e_layers=3
- **Training**: lr=0.0001, batch_size=32, epochs=30-50
- **Regularization**: dropout=0.2, early stopping patience=3

### Hardware Requirements
- **GPU**: CUDA-capable GPU recommended for training
- **Memory**: 8GB+ GPU memory for standard PatchTST
- **CPU**: Training possible but significantly slower

This repository is designed for time series forecasting research with emphasis on reproducible experiments and modular model development.