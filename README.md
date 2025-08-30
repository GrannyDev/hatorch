# HATorch

## What is HATorch?

HATorch for _Hardware Aware PyTorch_ is a quantization-aware training framework built on top of PyTorch.

## WARNING

HATorch is still in the early stages of development. Important features are missing.

## Setup guide

### Dependencies

You need:

- Python >= 3.9
- torch
- torchvision
- torchaudio
- pytorchcv
- matplotlib
- tqdm

#### Nix

This project uses nix flake:

- to enter the development shell, type `nix develop`.
- to enter a shell with HATorch built and available in a python environment, type `nix develop .\#runShell`.
- to build and test with CUDA: `nix build`
- to build and test without CUDA: `nix build .#hatorch-no-cuda`

## Getting Started

See `examples/`

## Todo list
- [x] Add activations quantization
- [x] Minimum working example
- [x] Debugging
- [ ] Full inference in integer (work in progress)
- [ ] Fix the BN issues
- [ ] Dataviz LSQ with Tensorboard
- [ ] Replace GEMM with an integer CUDA kernel
- [ ] See what can be done with poolings
- [ ] Output QONNX
- [ ] investigate softmax in resnet models
- [X] Merge datasets into model, dataset selection from the model (CIFAR10, CIFAR100, MNIST, etc.)
- [X] Be able to pass dataset transforms to the model
- [X] Generate UML diagram from the code
- [X] Make everything as private as possible (naming convention)
- [X] In quantizers Qw vs qweight()
- [ ] More recents backwards pass for quantization functions
- [ ] Try to have a scaling of one or power of two by modifying the loss (ask Cedric)
- [ ] Regarder gradient des poids et des arrondis avec tensorboard + mail cédric (voir thèse aussi)
- [ ] Viser ICLR deadline fin septembre (papier outil ou formats de nombre non uniformes ou LNS)
- [ ] Readme how to install, how to use and how it works
