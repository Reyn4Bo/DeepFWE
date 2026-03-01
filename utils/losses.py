import torch
import torch.nn as nn


class RMSELoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        return torch.sqrt(torch.mean((pred - target) ** 2))


class L1RegularizedRMSE(nn.Module):
    def __init__(self, l1_weight=1e-5):
        super().__init__()
        self.l1_weight = l1_weight
        self.rmse = RMSELoss()

    def forward(self, pred, target, model):
        rmse_loss = self.rmse(pred, target)
        l1_loss = sum(p.abs().sum() for p in model.parameters())
        return rmse_loss + self.l1_weight * l1_loss


def compute_rmse(pred, target):
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()


def compute_mae(pred, target):
    return torch.mean(torch.abs(pred - target)).item()
