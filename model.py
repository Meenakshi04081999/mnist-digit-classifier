import torch
from torch import nn


class MnistModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(784, 128)
        self.hidden2 = nn.Linear(128, 64)
        self.output = nn.Linear(64, 10)
        
    def forward(self, xb):
        xb = xb.view(xb.size(0), -1)
        xb = torch.relu(self.hidden1(xb))
        xb = torch.relu(self.hidden2(xb))
        return self.output(xb)