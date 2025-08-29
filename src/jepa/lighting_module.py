import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from copy import deepcopy

class JEPAModule(pl.LightningModule):
    def __init__(self, student, predictor, lr=1e-3, ema_m=0.996, loss_name="mse", sampler=None):
        super().__init__()
        self.student = student
        self.teacher = deepcopy(student).eval()
        for p in self.teacher.parameters(): p.requires_grad = False
        self.predictor = predictor
        self.lr, self.ema_m = lr, ema_m
        self.loss_name = loss_name
        self.sampler = sampler 

    def _loss(self, z_s, z_t):
        if self.loss_name == "mse":
            return F.mse_loss(z_s, z_t)
        z_s = F.normalize(z_s, dim=-1); z_t = F.normalize(z_t, dim=-1)
        return 1 - (z_s * z_t).sum(-1).mean()

    def training_step(self, batch, _):
        data = batch  
        out = self.sampler.sample(data)
        S_idx, C_idx, hint = out["S_idx"], out["C_idx"], out["hint"]

        with torch.no_grad():
            z_t = self.teacher.encode_subgraph(data, S_idx)
        
        h_c = self.student.encode_subgraph(data, C_idx, hint=hint)
        z_s = self.predictor(h_c)
        loss = self._loss(z_s, z_t)
        self.log("train/loss", loss, prog_bar=True)
        with torch.no_grad():
            for p_t, p_s in zip(self.teacher.parameters(), self.student.parameters()):
                p_t.data.mul_(self.ema_m).add_(p_s.data, alpha=1 - self.ema_m)
        return loss
    def configure_optimizers(self):
        return torch.optim.Adam(
            list(self.student.parameters()) + list(self.predictor.parameters()),
            lr=self.lr
        )
