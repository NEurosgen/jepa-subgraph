# src/models/backbones/gin_tiny.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyGIN(nn.Module):
    def __init__(self, in_dim, hint_dim=1, out_dim=128,hid = 128):
        super().__init__()
        self.input_adapt = nn.Linear(in_dim + hint_dim, in_dim)
        self.lin = nn.Linear(in_dim, out_dim)

    def encode_subgraph(self, data, node_idx, hint=None):
        x = data.x[node_idx]
        if hint is None:
            hint = x.new_zeros((x.size(0), 1))
        x = torch.cat([x, hint], dim=-1)
        x = self.input_adapt(x)
        h = self.lin(x)
        return h.mean(0, keepdim=True)

