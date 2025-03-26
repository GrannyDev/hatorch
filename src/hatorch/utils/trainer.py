import random
import numpy as np
import torch
from tqdm import tqdm

from hatorch.models import Model


class Trainer:
    def __init__(self, model : Model, optimizer : torch.optim.Optimizer, criterion : torch.nn.Module, device : torch.device, seed : int = None):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        if seed:
            self.set_seed(seed)

    @staticmethod
    def set_seed(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
        np.random.seed(seed)  # Numpy module.
        random.seed(seed)  # Python random module.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def eval(self, valid_loader):
        correct = 0
        total = 0
        self.model.model.eval()
        with torch.no_grad():
            for i, (images, labels) in enumerate(tqdm(valid_loader, desc="Validation")):
                inputs, labs = images.to(self.device), labels.to(self.device)
                outputs = self.model.model(inputs)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labs).sum().item()

        print(f"Accuracy of the network on test images: {100 * correct / total:.2f} %")

    def train(self, train_loader, valid_loader, epochs, update_freq=200):
        loss_int = None
        self.model.model.to(self.device)
        self.model.model.train(True)

        for epoch in range(epochs):
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}. Loss: {loss_int}")
            for i, (images, labels) in enumerate(progress_bar):
                inputs, labs = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                outputs = self.model.model(inputs)
                loss = self.criterion(outputs, labs)
                loss.backward()
                self.optimizer.step()

                # Update tqdm every 'update_freq' iterations
                if i % update_freq == 0:
                    loss_int = loss.item()
                    progress_bar.set_description(f"Epoch {epoch + 1}/{epochs}. Loss: {loss_int:.4f}")

        self.eval(valid_loader)
