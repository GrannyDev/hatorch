import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms
from torch import nn
import torch.nn.functional as F
import numpy as np

from HATorch.quantizer import *
from HATorch.models import QLeNet

# CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device}")

# Model
lenet = QLeNet()
lenet = lenet.to(device)


# Apply model quantization
@torch.no_grad()
def init_weights_number_format(m):
    if hasattr(m, "weight_number_format"):
        # m.weight_number_format = SFix(2, -5)
        m.weight_number_format = ScaledInt(1.0, 8, 1.0 / 128)
        m.reset_quant_function()


lenet.apply(init_weights_number_format)
print(lenet)

# Hyperparameters
batch_size = 64
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(lenet.parameters(), lr=1e-3)
epochs = 5
print_freq = 100  # print every 100 mini-batches

# Dataset
trans = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize(mean=0.5, std=0.5)]
)

training_data = datasets.MNIST(root="data", train=True, download=True, transform=trans)

validation_data = datasets.MNIST(
    root="data", train=False, download=True, transform=trans
)
trainloader = DataLoader(dataset=training_data, batch_size=batch_size, shuffle=True)

testloader = DataLoader(dataset=validation_data, batch_size=batch_size, shuffle=False)

# Training
size = len(trainloader.dataset)
for epoch in range(epochs):  # loop over the dataset multiple times
    print(f"Epoch {epoch}/{epochs}")
    for i, data in enumerate(trainloader, 0):
        # get the inputs; data is a list of [inputs, labels]
        inputs, labels = data[0].to(device), data[1].to(device)

        # zero the parameter gradients
        optimizer.zero_grad()

        # forward + backward + optimize
        outputs = lenet(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        if i % print_freq == 0:
            loss, current = loss.item(), i * len(inputs)
            print(f"loss is {loss}  [{current} / {size}]")

print("FINISHED TRAINING")

# Valid
correct = 0
total = 0
# since we're not training, we don't need to calculate the gradients for our outputs
with torch.no_grad():
    for data in testloader:
        inputs, labels = data[0].to(device), data[1].to(device)
        # calculate outputs by running images through the network
        outputs = lenet(inputs)
        # the class with the highest energy is what we choose as prediction
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Accuracy of the network on test images: {100 * correct // total} %")

# Bake quantization
print("Bake")


@torch.no_grad()
def bake_weights(m):
    if hasattr(m, "Qw"):
        m.weight.data = m.Qw(m.weight, *m.weight_number_format.parameters())
        m.weight_number_format = None


lenet.apply(bake_weights)

# Valid
correct = 0
total = 0
# since we're not training, we don't need to calculate the gradients for our outputs
with torch.no_grad():
    for data in testloader:
        inputs, labels = data[0].to(device), data[1].to(device)
        # calculate outputs by running images through the network
        outputs = lenet(inputs)
        # the class with the highest energy is what we choose as prediction
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

# No difference with previous valid accuracy
print(f"Accuracy of the quantized network on test images: {100 * correct // total} %")
