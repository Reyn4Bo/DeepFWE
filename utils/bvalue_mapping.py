import numpy as np


def bvalue_remap(signal, s0, b_original, b_new):
    """
    Remap diffusion signal from one b-value to another using linear decay model.
    Valid for 500 < b < 1500 s/mm^2.
    
    S_new = S0 * exp[(b_new/b_original) * log(S_original/S0)]
    """
    s0 = np.clip(s0, 1e-10, None)
    ratio = np.clip(signal / s0, 1e-10, 1.0)
    s_new = s0 * np.exp((b_new / b_original) * np.log(ratio))
    return s_new


def normalize_signal(signal, s0):
    s0 = np.clip(s0, 1e-10, None)
    return signal / s0


def compute_fw_signal(b, d_iso=3.0e-3):
    """Free water signal at given b-value. d_iso ~ 3.0e-3 mm^2/s at body temp."""
    return np.exp(-b * d_iso)


def eliminate_fw_from_signal(signal, s0, fw_fraction, b, d_iso=3.0e-3):
    """
    Compute FW-eliminated signal: S_hat = S - S0 * f_fw * exp(-b * D_iso)
    """
    fw_signal = s0 * fw_fraction * np.exp(-b * d_iso)
    s_hat = signal - fw_signal
    return np.clip(s_hat, 0, None)


def md_regularization(md_map, threshold=2.7e-3):
    """If MD exceeds threshold, assume voxel is entirely free water."""
    fw_mask = md_map > threshold
    return fw_mask
