import pytorch_lightning as pl
from torch_geometric.datasets import Planetoid
from torch_geometric.loader import DataLoader

def _collate_take_first(batch):
    return batch[0]
class CoraDataModule(pl.LightningDataModule):
    def __init__(self, root="Cora", name="Cora"):
        super().__init__()
        self.root = root
        self.name = name
        self.data = None
    def prepare_data(self):
        Planetoid(root=self.root, name=self.name)

    def setup(self, stage=None):
        dataset = Planetoid(root=self.root, name=self.name)
        self.data = dataset[0]

    def train_dataloader(self):
        return DataLoader(
            [self.data],
            batch_size=1,
            shuffle=False,
            collate_fn=_collate_take_first,
        )
