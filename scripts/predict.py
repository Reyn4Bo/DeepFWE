import sys
sys.path.insert(0, '.')

import argparse
import yaml
import numpy as np
import nibabel as nib
import torch
from pathlib import Path

from models.fwe_net import FWENet
from utils.spherical_harmonics import fit_sh_coefficients
from utils.bvalue_mapping import (
    normalize_signal, bvalue_remap, eliminate_fw_from_signal, md_regularization
)
from utils.dti_metrics import compute_fa_volume


def load_dwi(dwi_path, bval_path, bvec_path):
    dwi_img = nib.load(dwi_path)
    dwi = dwi_img.get_fdata()
    bvals = np.loadtxt(bval_path)
    bvecs = np.loadtxt(bvec_path)
    if bvecs.shape[0] == 3:
        bvecs = bvecs.T
    return dwi, bvals, bvecs, dwi_img.affine, dwi_img.header


def predict_fw(model, dwi, bvals, bvecs, mask, cfg, device):
    sh_degree = cfg['data']['sh_degree']
    n_coeffs = (sh_degree + 1) ** 2
    target_b = cfg['model'].get('target_b_values', [1000, 2000, 3000])
    K = cfg['model']['num_shells']
    b_remap = cfg['data'].get('b_remap', None)

    b0_idx = bvals < 50
    s0 = dwi[..., b0_idx].mean(axis=-1, keepdims=True)

    coords = np.argwhere(mask)
    n_voxels = len(coords)

    sh_all = np.zeros((n_voxels, K, n_coeffs))

    for shell_idx, tb in enumerate(target_b):
        matched = None
        orig_b = None
        for bv in np.unique(bvals):
            if bv < 50:
                continue
            if b_remap and int(bv) in b_remap and b_remap[int(bv)] == tb:
                matched = np.abs(bvals - bv) < 50
                orig_b = bv
                break
            elif np.abs(bv - tb) < 50:
                matched = np.abs(bvals - bv) < 50
                orig_b = bv
                break

        if matched is None or matched.sum() == 0:
            continue

        shell_signal = dwi[..., matched]
        shell_bvecs = bvecs[matched]

        if b_remap and orig_b != tb:
            shell_signal = bvalue_remap(shell_signal, s0, orig_b, tb)

        shell_signal = normalize_signal(shell_signal, s0)

        for i, c in enumerate(coords):
            sig = shell_signal[c[0], c[1], c[2], :]
            sh_all[i, shell_idx, :] = fit_sh_coefficients(sig, shell_bvecs, sh_degree)

    shell_mask = np.zeros((n_voxels, K), dtype=np.float32)
    for k in range(K):
        if np.any(sh_all[:, k, :] != 0):
            shell_mask[:, k] = 1.0

    model.eval()
    batch_size = 8192
    fw_pred = np.zeros(n_voxels)

    with torch.no_grad():
        for start in range(0, n_voxels, batch_size):
            end = min(start + batch_size, n_voxels)
            sh_batch = torch.tensor(sh_all[start:end], dtype=torch.float32).to(device)
            mask_batch = torch.tensor(shell_mask[start:end], dtype=torch.float32).to(device)
            pred = model(sh_batch, mask_batch)
            fw_pred[start:end] = pred.cpu().numpy()

    fw_map = np.zeros(dwi.shape[:3])
    for i, c in enumerate(coords):
        fw_map[c[0], c[1], c[2]] = fw_pred[i]

    return fw_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--bval', type=str, required=True)
    parser.add_argument('--bvec', type=str, required=True)
    parser.add_argument('--mask', type=str, default=None)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--save_corrected', action='store_true')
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

    dwi, bvals, bvecs, affine, header = load_dwi(args.input, args.bval, args.bvec)

    if args.mask:
        mask = nib.load(args.mask).get_fdata().astype(bool)
    else:
        b0_idx = bvals < 50
        s0 = dwi[..., b0_idx].mean(axis=-1)
        mask = s0 > np.percentile(s0[s0 > 0], 5)

    fw_map = predict_fw(model, dwi, bvals, bvecs, mask, cfg, device)

    md_mask = md_regularization(np.zeros_like(fw_map), threshold=2.7e-3)
    fw_map[md_mask] = 1.0

    fw_img = nib.Nifti1Image(fw_map, affine)
    nib.save(fw_img, args.output)
    print(f'Saved FW map to {args.output}')

    if args.save_corrected:
        out_dir = Path(args.output).parent
        b0_idx = bvals < 50
        s0 = dwi[..., b0_idx].mean(axis=-1)
        dwi_corrected = dwi.copy()

        for i in range(dwi.shape[-1]):
            if bvals[i] > 50:
                dwi_corrected[..., i] = eliminate_fw_from_signal(
                    dwi[..., i], s0, fw_map, bvals[i]
                )

        corr_img = nib.Nifti1Image(dwi_corrected, affine, header)
        corr_path = out_dir / 'dwi_fw_corrected.nii.gz'
        nib.save(corr_img, str(corr_path))
        print(f'Saved corrected DWI to {corr_path}')

        fa_map, md_map = compute_fa_volume(dwi_corrected, bvals, bvecs, mask)
        nib.save(nib.Nifti1Image(fa_map, affine), str(out_dir / 'fa_fwe.nii.gz'))
        nib.save(nib.Nifti1Image(md_map, affine), str(out_dir / 'md_fwe.nii.gz'))
        print('Saved FA and MD maps')


if __name__ == '__main__':
    main()
