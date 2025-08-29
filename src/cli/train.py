# src/cli/train.py
import pytorch_lightning as pl
from src.datasets.cora_dataset import CoraDataModule
from src.sampler.khop import KHopSampler
from src.models.backbones.gin_tiny import TinyGIN
from src.models.predictors.mlp import MLPPredictor
from src.jepa.lighting_module import JEPAModule

def main():
    dm = CoraDataModule(root="Cora", name="Cora")
    dm.prepare_data(); dm.setup()
    sampler = KHopSampler(k=2, use_boundary_hint=True)
    student = TinyGIN(in_dim=dm.data.num_node_features, hid=128, out_dim=128)
    predictor = MLPPredictor(dim=128, hid=256)
    module = JEPAModule(student, predictor, lr=1e-2, ema_m=0.996, loss_name="mse", sampler=sampler)

    trainer = pl.Trainer(max_epochs=100, log_every_n_steps=1)
    trainer.fit(module, train_dataloaders=dm.train_dataloader())

if __name__ == "__main__":
    main()
