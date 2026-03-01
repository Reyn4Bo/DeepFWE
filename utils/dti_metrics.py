import numpy as np


def compute_dti_from_dwi(dwi_signal, bvals, bvecs):
    """Compute diffusion tensor from DWI using weighted least squares."""
    b0_idx = bvals < 50
    dwi_idx = ~b0_idx
    s0 = dwi_signal[b0_idx].mean()
    if s0 < 1e-10:
        return np.zeros((3, 3)), 0.0, 0.0

    S = dwi_signal[dwi_idx]
    b = bvals[dwi_idx]
    g = bvecs[dwi_idx]

    log_ratio = np.log(np.clip(S / s0, 1e-10, 1.0))

    n = len(b)
    B = np.zeros((n, 6))
    for i in range(n):
        gx, gy, gz = g[i]
        B[i] = [-b[i]*gx*gx, -2*b[i]*gx*gy, -2*b[i]*gx*gz,
                 -b[i]*gy*gy, -2*b[i]*gy*gz, -b[i]*gz*gz]

    D_vec, _, _, _ = np.linalg.lstsq(B, log_ratio, rcond=None)

    D = np.array([
        [D_vec[0], D_vec[1], D_vec[2]],
        [D_vec[1], D_vec[3], D_vec[4]],
        [D_vec[2], D_vec[4], D_vec[5]]
    ])

    eigvals = np.linalg.eigvalsh(D)
    eigvals = np.clip(eigvals, 0, None)
    eigvals = np.sort(eigvals)[::-1]

    md = eigvals.mean()
    fa = compute_fa_from_eigenvalues(eigvals)

    return D, fa, md


def compute_fa_from_eigenvalues(eigvals):
    l1, l2, l3 = eigvals
    md = (l1 + l2 + l3) / 3.0
    if md < 1e-10:
        return 0.0
    num = np.sqrt(0.5 * ((l1-l2)**2 + (l2-l3)**2 + (l3-l1)**2))
    den = np.sqrt(l1**2 + l2**2 + l3**2)
    if den < 1e-10:
        return 0.0
    return num / den


def compute_fa_volume(dwi, bvals, bvecs, mask=None):
    shape = dwi.shape[:3]
    fa_map = np.zeros(shape)
    md_map = np.zeros(shape)
    if mask is None:
        mask = np.ones(shape, dtype=bool)
    coords = np.argwhere(mask)
    for c in coords:
        signal = dwi[c[0], c[1], c[2], :]
        _, fa, md = compute_dti_from_dwi(signal, bvals, bvecs)
        fa_map[c[0], c[1], c[2]] = fa
        md_map[c[0], c[1], c[2]] = md
    return fa_map, md_map
