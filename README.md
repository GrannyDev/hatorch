# HATorch

## What is HATorch?

HATorch for _Hardware Aware PyTorch_ is a quantization-aware training framework built on top of PyTorch.

## WARNING

HATorch is still in the early stages of development. Important features are missing.

## Setup Guide

### Requirements

HATorch requires:

- Python ≥ 3.13  
- PyTorch (CPU or CUDA)  
- Torchvision  
- PytorchCV  
- Matplotlib  
- TQDM  

## Python Setup (pip / uv)

### CPU installation (pip)

```bash
pip install .[cpu, dev]
```

### CUDA 13.0 installation (pip)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install .[cu130, dev]
```

### CPU installation (uv)

```bash
uv sync --extra cpu --extra dev
```

### CUDA 13.0 installation (uv)

```bash
uv sync --extra cu130 --extra dev
```

## Getting Started

See `examples/`

## Todo list (in order) mardi + mercredi

- [x] Solve quantizer detached gradients computation
- [x] Create a QTensor class
- [ ] Rewrite QTensor compatible layers
- [ ] Write both graph transformations
- [x] Update interface
- [ ] Add universal quantizer
- [ ] Add per channel qat to universal quantizer
- [ ] Add zero point to universal quantizer
- [ ] Add custom fixed-point scaling support
- [ ] Handle batch-norm folding
- [ ] Handle bias quantization and fusion ??
- [ ] Add actual LUTs
- [x] Add calibration via observers
- [ ] Handle resnets
- [ ] Handle mobilenets

## Experiences

- ? jeudi + vendredi
- which ones ?
