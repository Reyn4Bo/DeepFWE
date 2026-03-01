import numpy as np
import torch
from scipy.special import sph_harm


def real_sh_basis(degree, theta, phi):
    """Compute real spherical harmonic basis up to given degree."""
    n_coeffs = (degree + 1) ** 2
    n_pts = len(theta)
    basis = np.zeros((n_pts, n_coeffs))
    idx = 0
    for l in range(degree + 1):
        for m in range(-l, l + 1):
            if m < 0:
                basis[:, idx] = np.sqrt(2) * (-1)**m * sph_harm(abs(m), l, phi, theta).imag
            elif m == 0:
                basis[:, idx] = sph_harm(0, l, phi, theta).real
            else:
                basis[:, idx] = np.sqrt(2) * (-1)**m * sph_harm(m, l, phi, theta).real
            idx += 1
    return basis


def cart2sphere(x, y, z):
    r = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.clip(z / (r + 1e-10), -1, 1))
    phi = np.arctan2(y, x)
    return theta, phi


def fit_sh_coefficients(signal, bvecs, degree=8):
    """Fit SH coefficients from DWI signal given gradient directions."""
    theta, phi = cart2sphere(bvecs[:, 0], bvecs[:, 1], bvecs[:, 2])
    B = real_sh_basis(degree, theta, phi)
    coeffs = np.linalg.lstsq(B, signal, rcond=None)[0]
    return coeffs


def sh_to_signal(coeffs, bvecs, degree=8):
    theta, phi = cart2sphere(bvecs[:, 0], bvecs[:, 1], bvecs[:, 2])
    B = real_sh_basis(degree, theta, phi)
    return B @ coeffs


def get_sh_grid(resolution=20, degree=8):
    """Generate uniform grid on sphere for SH evaluation."""
    from scipy.spatial import SphericalVoronoi
    n_pts = resolution ** 2
    phi = np.linspace(0, 2 * np.pi, resolution, endpoint=False)
    theta = np.linspace(0, np.pi, resolution)
    phi_grid, theta_grid = np.meshgrid(phi, theta)
    phi_flat = phi_grid.flatten()
    theta_flat = theta_grid.flatten()
    B = real_sh_basis(degree, theta_flat, phi_flat)
    return B, theta_flat, phi_flat
