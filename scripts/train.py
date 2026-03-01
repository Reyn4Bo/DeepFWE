import sys
sys.path.insert(0, '.')

import argparse
import yaml
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from pathlib import Path

from models.fwe_net import FWENet
from data.dataset import build_dataloaders
from utils.losses import RMSELoss, L1RegularizedRMSE, compute_rmse


def train_epoch(model, loader, criterion, optimizer, device, l1_reg=0):
    model.train()
    total_loss = 0
    n_batches = 0
    for batch in tqdm(loader, desc='Train', leave=False):
        sh = batch['sh_coeffs'].to(device)
        mask = batch['shell_mask'].to(device)
        target = batch['fw_target'].to(device)

        pred = model(sh, mask)
        loss = criterion(pred, target)

        if l1_reg > 0:
            l1 = sum(p.abs().sum() for p in model.parameters())
            loss = loss + l1_reg * l1

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    for batch in tqdm(loader, desc='Eval', leave=False):
        sh = batch['sh_coeffs'].to(device)
        mask = batch['shell_mask'].to(device)
        target = batch['fw_target'].to(device)

        pred = model(sh, mask)
        all_preds.append(pred)
        all_targets.append(target)

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    rmse = compute_rmse(preds, targets)
    return rmse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(cfg['training']['seed'])

    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    model = FWENet(
        num_shells=cfg['model']['num_shells'],
        sh_degree=cfg['data']['sh_degree'],
        s2_channels=cfg['model']['s2_channels'],
        so3_channels=cfg['model']['so3_channels'],
        bandlimits=cfg['model']['bandlimits'],
        fc_hidden=cfg['model']['fc_hidden'],
        dropout=cfg['model']['dropout'],
    ).to(device)

    criterion = RMSELoss()
    optimizer = Adam(model.parameters(), lr=cfg['training']['lr'],
                     weight_decay=cfg['training']['weight_decay'])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg['training']['epochs'])

    ckpt_dir = Path(cfg['output']['checkpoint_dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_rmse = float('inf')
    l1_reg = cfg['training'].get('l1_reg', 0)

    for epoch in range(cfg['training']['epochs']):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, l1_reg)
        val_rmse = evaluate(model, val_loader, device)
        scheduler.step()

        print(f'Epoch {epoch+1}/{cfg["training"]["epochs"]} | '
              f'Train Loss: {train_loss:.6f} | Val RMSE: {val_rmse:.6f}')

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_rmse': val_rmse,
                'config': cfg,
            }, ckpt_dir / 'best.pt')

    checkpoint = torch.load(ckpt_dir / 'best.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_rmse = evaluate(model, test_loader, device)
    print(f'Test RMSE: {test_rmse:.6f}')


if __name__ == '__main__':
    main()
