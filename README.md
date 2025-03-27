# HATorch

## What is HATorch?

HATorch for _Hardware Aware PyTorch_ is a quantization-aware training framework built on top of PyTorch.

## WARNING

HATorch is still in the early stages of development. Important features are missing. 

## Getting Started

### Dependencies

#### Classic linux distribution
You need:
- Python >= 3.9
- torch
- torchvision
- torchaudio
- tqdm

#### Nix
This project uses nix flake:
- to enter the development shell, type `nix develop`. 
- to enter a shell with HATorch built and available in a python environment, type `nix develop .\#runShell`. 

### Usage
See `examples/`
