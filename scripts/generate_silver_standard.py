"""
Generate silver standard free water fractions using DIPY's multi-shell FWE implementation.
Based on Pasternak et al. model via DIPY library (v1.7.0).
"""
import sys
sys.path.insert(0, '.')

import argparse
import numpy as np
import nibabel as nib
from pathlib import Path


def generate_fw_silver_standard(dwi_path, bval_path, bvec_path, mask_path, output_path):
    from dipy.reconst.fwdti import FreeWaterTensorModel
    from dipy.core.gradients import gradient_table

    dwi_img = nib.load(dwi_path)
    dwi = dwi_img.get_fdata()
    bvals = np.loadtxt(bval_path)
    bvecs = np.loadtxt(bvec_path)
    if bvecs.shape[0] == 3:
        bvecs = bvecs.T

    gtab = gradient_table(bvals, bvecs)

    if mask_path:
        mask = nib.load(mask_path).get_fdata().astype(bool)
    else:
        mask = None

    fwdti_model = FreeWaterTensorModel(gtab)
    fwdti_fit = fwdti_model.fit(dwi, mask=mask)

    fw_fraction = fwdti_fit.f
    fa = fwdti_fit.fa
    md = fwdti_fit.md

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    nib.save(nib.Nifti1Image(fw_fraction, dwi_img.affine), output_path)
    nib.save(nib.Nifti1Image(fa, dwi_img.affine), str(output_dir / 'fa_silver.nii.gz'))
    nib.save(nib.Nifti1Image(md, dwi_img.affine), str(output_dir / 'md_silver.nii.gz'))

    print(f'Silver standard FW saved to {output_path}')
    print(f'FW fraction range: [{fw_fraction[mask].min():.4f}, {fw_fraction[mask].max():.4f}]')
    print(f'Mean FW: {fw_fraction[mask].mean():.4f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dwi', type=str, required=True)
    parser.add_argument('--bval', type=str, required=True)
    parser.add_argument('--bvec', type=str, required=True)
    parser.add_argument('--mask', type=str, default=None)
    parser.add_argument('--output', type=str, required=True)
    args = parser.parse_args()
    generate_fw_silver_standard(args.dwi, args.bval, args.bvec, args.mask, args.output)


if __name__ == '__main__':
    main()
