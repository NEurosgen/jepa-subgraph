import torch.nn as nn

class MLPPredictor(nn.Module):
    def __init__(self, dim=128, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hid), nn.ReLU(), nn.Linear(hid, dim))
    def forward(self, h):
        return self.net(h)
