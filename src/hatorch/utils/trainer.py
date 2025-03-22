import torch
from tqdm import tqdm

from models import Model


class Trainer:
    def __init__(self, model : Model, optimizer : torch.optim.Optimizer, criterion : torch.nn.Module, device : torch.device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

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

        print(f"Accuracy of the network on test images: {100 * correct // total} %")

    def train(self, train_loader, valid_loader, epochs, update_freq=10):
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
                loss_int = loss.item()

                # Update tqdm every 'update_freq' iterations
                if i % update_freq == 0:
                    progress_bar.set_description(f"Epoch {epoch + 1}/{epochs}. Loss: {loss_int:.4f}")

        self.eval(valid_loader)
