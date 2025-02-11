import torch
import torchvision
import torchaudio
import sys

def main():
    # Print the Python version to the console
    print("Python version")
    print(sys.version)

    # Torch
    print("Torch version: ", torch.__version__)
    print("Torchvision version: ", torchvision.__version__)
    print("Torchaudio version: ", torchaudio.__version__)

    x = torch.rand(5, 3)
    print(x)

    # CUDA
    if torch.cuda.is_available():
        print("Cuda is available")
    else:
        print("Cuda is NOT available")