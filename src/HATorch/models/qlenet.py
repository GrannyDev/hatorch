import torch
import torch.nn as nn
import torch.nn.functional as F

import HATorch.nn as qnn


__all__ = ["QLeNet"]


class QLeNet(nn.Module):
    r"""
    LeNet-5 from
        Y. Lecun, L. Bottou, Y. Bengio, and P. Haffner, 'Gradient-based learning applied to document recognition',
        Proceedings of the IEEE, vol. 86, no. 11, pp. 2278–2324, Nov. 1998, doi: 10.1109/5.726791.
    """

    def __init__(self):
        super(QLeNet, self).__init__()
        self.conv1 = qnn.QConv2d(1, 6, 5)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = qnn.QConv2d(6, 16, 5)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1 = qnn.QLinear(16 * 4 * 4, 120)
        self.fc2 = qnn.QLinear(120, 84)
        self.fc3 = qnn.QLinear(84, 10)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)
        return logits
