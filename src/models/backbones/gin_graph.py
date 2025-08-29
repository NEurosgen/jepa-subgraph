# src/models/backbones/gin_real.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv
from torch_geometric.utils import subgraph

class GINBackbone(nn.Module):
    def __init__(self, in_dim: int, hint_dim: int = 1,
                 hidden_dim: int = 128, out_dim: int = 128,
                 num_layers: int = 3, dropout: float = 0.0, norm: str = "batch"):
        super().__init__()
        self.in_dim = in_dim
        self.hint_dim = hint_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_layers = num_layers
        self.dropout = dropout

        self.input_adapt = nn.Linear(in_dim + hint_dim, hidden_dim)

        Norm = {"batch": nn.BatchNorm1d, "layer": nn.LayerNorm, "none": None}.get(norm, nn.BatchNorm1d)

        self.gin_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.gin_layers.append(GINConv(mlp, train_eps=True))
            self.norms.append(Norm(hidden_dim) if Norm is not None else nn.Identity())

        self.proj = nn.Linear(hidden_dim, out_dim)

    @torch.no_grad()
    def _build_hint(self, x_like: torch.Tensor, size: int) -> torch.Tensor:
        return x_like.new_zeros((size, self.hint_dim))

    def encode_subgraph(self, data, node_idx: torch.Tensor, hint: torch.Tensor | None = None) -> torch.Tensor:
        device = data.x.device
        node_idx = node_idx.to(device)

        edge_index_sub, _, mapping, _ = subgraph(
            node_idx, data.edge_index, relabel_nodes=True
        )
        x_sub = data.x[node_idx] 

        if hint is None:
            hint = self._build_hint(x_sub, x_sub.size(0))
        else:
            hint = hint.to(device, dtype=x_sub.dtype)
            if hint.dim() == 1:
                hint = hint.unsqueeze(-1)
            if hint.size(-1) != self.hint_dim:
                if hint.size(-1) > self.hint_dim:
                    hint = hint[:, :self.hint_dim]
                else:
                    pad = self.hint_dim - hint.size(-1)
                    hint = torch.cat([hint, x_sub.new_zeros((hint.size(0), pad))], dim=-1)

        h = torch.cat([x_sub, hint], dim=-1) 
        h = self.input_adapt(h)          

        for conv, norm in zip(self.gin_layers, self.norms):
            h = conv(h, edge_index_sub)
            h = norm(h)
            h = F.relu(h, inplace=True)
            if self.dropout > 0:
                h = F.dropout(h, p=self.dropout, training=self.training)

        z = self.proj(h.mean(dim=0, keepdim=True))
        return z
