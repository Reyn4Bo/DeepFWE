import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib
from pathlib import Path
from utils.spherical_harmonics import fit_sh_coefficients
from utils.bvalue_mapping import normalize_signal, bvalue_remap


class FWEDataset(Dataset):
    def __init__(self, subject_dirs, b_values, sh_degree=8, num_shells=3,
                 target_b_values=(1000, 2000, 3000), b_remap=None,
                 mask_key='brain_mask', shell_dropout=True, mode='train'):
        self.sh_degree = sh_degree
        self.num_shells = num_shells
        self.n_sh_coeffs = (sh_degree + 1) ** 2
        self.target_b_values = target_b_values
        self.shell_dropout = shell_dropout and (mode == 'train')
        self.mode = mode
        self.samples = []
        self.targets = []
        self.shell_masks = []

        for subj_dir in subject_dirs:
            subj_dir = Path(subj_dir)
            data = self._load_subject(subj_dir, b_values, b_remap, mask_key)
            if data is not None:
                self.samples.append(data['sh_coeffs'])
                self.targets.append(data['fw_fraction'])

    def _load_subject(self, subj_dir, b_values, b_remap, mask_key):
        dwi_path = subj_dir / 'dwi.nii.gz'
        bval_path = subj_dir / 'bvals'
        bvec_path = subj_dir / 'bvecs'
        mask_path = subj_dir / f'{mask_key}.nii.gz'
        fw_path = subj_dir / 'fw_fraction.nii.gz'

        if not all(p.exists() for p in [dwi_path, bval_path, bvec_path, fw_path]):
            return None

        dwi = nib.load(str(dwi_path)).get_fdata()
        bvals = np.loadtxt(str(bval_path))
        bvecs = np.loadtxt(str(bvec_path)).T if np.loadtxt(str(bvec_path)).shape[0] == 3 else np.loadtxt(str(bvec_path))
        fw = nib.load(str(fw_path)).get_fdata()

        if mask_path.exists():
            mask = nib.load(str(mask_path)).get_fdata().astype(bool)
        else:
            mask = np.ones(dwi.shape[:3], dtype=bool)

        b0_idx = bvals < 50
        s0 = dwi[..., b0_idx].mean(axis=-1, keepdims=True)

        sh_per_shell = {}
        for target_b in self.target_b_values:
            shell_idx = None
            orig_b = None
            for bv in np.unique(bvals):
                if bv < 50:
                    continue
                if b_remap and int(bv) in b_remap and b_remap[int(bv)] == target_b:
                    shell_idx = np.abs(bvals - bv) < 50
                    orig_b = bv
                    break
                elif np.abs(bv - target_b) < 50:
                    shell_idx = np.abs(bvals - bv) < 50
                    orig_b = bv
                    break

            if shell_idx is not None and shell_idx.sum() > 0:
                shell_signal = dwi[..., shell_idx]
                shell_bvecs = bvecs[shell_idx]
                if b_remap and orig_b != target_b:
                    shell_signal = bvalue_remap(shell_signal, s0, orig_b, target_b)
                shell_signal = normalize_signal(shell_signal, s0)
                sh_per_shell[target_b] = self._compute_sh_volume(shell_signal, shell_bvecs, mask)
            else:
                sh_per_shell[target_b] = None

        voxel_sh = self._assemble_voxels(sh_per_shell, mask)
        fw_voxels = fw[mask]

        return {'sh_coeffs': voxel_sh, 'fw_fraction': fw_voxels}

    def _compute_sh_volume(self, signal, bvecs, mask):
        shape = signal.shape[:3]
        n_coeffs = self.n_sh_coeffs
        sh_vol = np.zeros((*shape, n_coeffs))
        coords = np.argwhere(mask)
        for c in coords:
            voxel_signal = signal[c[0], c[1], c[2], :]
            sh_vol[c[0], c[1], c[2], :] = fit_sh_coefficients(voxel_signal, bvecs, self.sh_degree)
        return sh_vol[mask]

    def _assemble_voxels(self, sh_per_shell, mask):
        n_voxels = mask.sum()
        n_coeffs = self.n_sh_coeffs
        K = len(self.target_b_values)
        assembled = np.zeros((n_voxels, K, n_coeffs))
        for i, bv in enumerate(self.target_b_values):
            if sh_per_shell[bv] is not None:
                assembled[:, i, :] = sh_per_shell[bv]
        return assembled

    def __len__(self):
        return sum(s.shape[0] for s in self.samples)

    def _get_flat_index(self, idx):
        cumulative = 0
        for i, s in enumerate(self.samples):
            if idx < cumulative + s.shape[0]:
                return i, idx - cumulative
            cumulative += s.shape[0]
        raise IndexError

    def __getitem__(self, idx):
        subj_idx, voxel_idx = self._get_flat_index(idx)
        sh_coeffs = self.samples[subj_idx][voxel_idx].copy()  # (K, n_coeffs)
        fw = self.targets[subj_idx][voxel_idx]

        K = sh_coeffs.shape[0]
        shell_mask = np.ones(K, dtype=np.float32)

        if self.shell_dropout:
            config_idx = np.random.randint(0, 2**K)
            for k in range(K):
                if not (config_idx >> k) & 1:
                    sh_coeffs[k] = 0.0
                    shell_mask[k] = 0.0
            if shell_mask.sum() == 0:
                shell_mask[0] = 1.0
                sh_coeffs[0] = self.samples[subj_idx][voxel_idx][0]

        return {
            'sh_coeffs': torch.tensor(sh_coeffs, dtype=torch.float32),
            'shell_mask': torch.tensor(shell_mask, dtype=torch.float32),
            'fw_target': torch.tensor(fw, dtype=torch.float32),
        }


def build_dataloaders(cfg):
    from torch.utils.data import DataLoader
    root = Path(cfg['data']['root_dir'])
    all_subjects = sorted(root.glob('sub-*'))

    n_train = cfg['data']['train_subjects']
    n_val = cfg['data']['val_subjects']

    train_dirs = all_subjects[:n_train]
    val_dirs = all_subjects[n_train:n_train + n_val]
    test_dirs = all_subjects[n_train + n_val:n_train + n_val + cfg['data']['test_subjects']]

    b_remap = cfg['data'].get('b_remap', None)
    target_b = tuple(cfg['model'].get('target_b_values', [1000, 2000, 3000]))

    train_ds = FWEDataset(train_dirs, cfg['data']['b_values'], cfg['data']['sh_degree'],
                          cfg['model']['num_shells'], target_b, b_remap, mode='train')
    val_ds = FWEDataset(val_dirs, cfg['data']['b_values'], cfg['data']['sh_degree'],
                        cfg['model']['num_shells'], target_b, b_remap, mode='val')
    test_ds = FWEDataset(test_dirs, cfg['data']['b_values'], cfg['data']['sh_degree'],
                         cfg['model']['num_shells'], target_b, b_remap, mode='test')

    train_loader = DataLoader(train_ds, batch_size=cfg['training']['batch_size'],
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg['training']['batch_size'],
                            shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg['training']['batch_size'],
                             shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader, test_loader
