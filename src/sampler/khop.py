import torch
from torch_geometric.utils import k_hop_subgraph
from torch_geometric.data import Data

def _as_data(obj):
    if isinstance(obj, (list, tuple)):
        assert len(obj) == 1, "Waiiting for one graph in list"
        obj = obj[0]

    if not hasattr(obj, "edge_index") or not hasattr(obj, "num_nodes"):
        raise TypeError(f"Expected PyG Data/Batch, got {type(obj)}")
    return obj

class KHopSampler:
    def __init__(self, k=2, use_boundary_hint=True, gen=None):
        self.k = k
        self.use_boundary_hint = use_boundary_hint
        self.gen = gen or torch.Generator().manual_seed(0)

    def sample(self, data):
        data = _as_data(data)
        N = int(data.num_nodes)

        center = torch.randint(0, N, (1,), generator=self.gen,
                               device='cpu').item()

        S_idx, _, _, _ = k_hop_subgraph(
            center, self.k, data.edge_index, relabel_nodes=False
        )

        mask = torch.ones(N, dtype=torch.bool, device=S_idx.device)
        mask[S_idx] = False
        C_idx = mask.nonzero(as_tuple=False).view(-1)

        hint = None
        if self.use_boundary_hint:
            src, dst = data.edge_index
            in_S = torch.zeros(N, dtype=torch.bool, device=S_idx.device)
            in_S[S_idx] = True
            boundary = ((in_S[src] & ~in_S[dst]) | (in_S[dst] & ~in_S[src]))
            boundary_nodes = torch.unique(torch.where(boundary, dst, src))
            boundary_mask = torch.zeros(N, dtype=torch.float32, device=S_idx.device)
            boundary_mask[boundary_nodes] = 1.0
            hint = boundary_mask[C_idx].unsqueeze(-1)

        return {"S_idx": S_idx, "C_idx": C_idx, "hint": hint}
