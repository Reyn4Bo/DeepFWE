import sys
sys.path.insert(0, '.')

import argparse
import yaml
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from pathlib import Path

from models.fwe_net import FWENet
from data.dataset import build_dataloaders
from utils.losses import RMSELoss, compute_rmse
from scripts.train import train_epoch, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--pretrained', type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(cfg['training']['seed'])

    checkpoint = torch.load(args.pretrained, map_location=device, weights_only=False)

    model = FWENet(
        num_shells=cfg['model']['num_shells'],
        sh_degree=cfg['data']['sh_degree'],
        s2_channels=cfg['model']['s2_channels'],
        so3_channels=cfg['model']['so3_channels'],
        bandlimits=cfg['model']['bandlimits'],
        fc_hidden=cfg['model']['fc_hidden'],
        dropout=cfg['model']['dropout'],
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'], strict=False)

    if cfg['training'].get('freeze_backbone', False):
        model.freeze_backbone()
        trainable_params = [p for p in model.fc.parameters()]
    else:
        trainable_params = model.parameters()

    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    criterion = RMSELoss()
    optimizer = Adam(trainable_params, lr=cfg['training']['lr'],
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
                'val_rmse': val_rmse,
                'config': cfg,
            }, ckpt_dir / 'finetuned_best.pt')

    checkpoint = torch.load(ckpt_dir / 'finetuned_best.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_rmse = evaluate(model, test_loader, device)
    print(f'Fine-tuned Test RMSE: {test_rmse:.6f}')


if __name__ == '__main__':
    main()
