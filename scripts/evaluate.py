import sys
sys.path.insert(0, '.')

import argparse
import yaml
import numpy as np
import torch
from pathlib import Path

from models.fwe_net import FWENet
from data.dataset import build_dataloaders
from utils.losses import compute_rmse


def evaluate_shell_configs(model, test_loader, device, num_shells):
    """Evaluate model across different shell configurations (single, two, three shell)."""
    model.eval()
    configs = {}

    for k in range(1, num_shells + 1):
        from itertools import combinations
        shell_combos = list(combinations(range(num_shells), k))
        config_name = f'{k}-shell'
        rmses = []

        for combo in shell_combos:
            all_preds, all_targets = [], []
            for batch in test_loader:
                sh = batch['sh_coeffs'].to(device)
                target = batch['fw_target'].to(device)
                B = sh.shape[0]

                mask = torch.zeros(B, num_shells, device=device)
                for s in combo:
                    mask[:, s] = 1.0

                with torch.no_grad():
                    pred = model(sh, mask)
                all_preds.append(pred)
                all_targets.append(target)

            preds = torch.cat(all_preds)
            targets = torch.cat(all_targets)
            rmses.append(compute_rmse(preds, targets))

        configs[config_name] = {
            'mean_rmse': np.mean(rmses),
            'std_rmse': np.std(rmses),
            'n_configs': len(shell_combos),
        }

    return configs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = FWENet(
        num_shells=cfg['model']['num_shells'],
        sh_degree=cfg['data']['sh_degree'],
        s2_channels=cfg['model']['s2_channels'],
        so3_channels=cfg['model']['so3_channels'],
        bandlimits=cfg['model']['bandlimits'],
        fc_hidden=cfg['model']['fc_hidden'],
        dropout=cfg['model']['dropout'],
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    _, _, test_loader = build_dataloaders(cfg)

    results = evaluate_shell_configs(model, test_loader, device, cfg['model']['num_shells'])

    print('\n=== Shell Configuration Evaluation ===')
    for config_name, metrics in results.items():
        print(f'{config_name}: RMSE = {metrics["mean_rmse"]:.6f} ± {metrics["std_rmse"]:.6f} '
              f'({metrics["n_configs"]} configs)')


if __name__ == '__main__':
    main()
