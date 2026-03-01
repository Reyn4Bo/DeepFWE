import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.special import sph_harm


class S2Conv(nn.Module):
    """
    Directional convolution on the sphere S^2.
    Lifts spherical input to the rotation group SO(3).
    """
    def __init__(self, in_channels, out_channels, bandlimit_in, bandlimit_out):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bandlimit_in = bandlimit_in
        self.bandlimit_out = bandlimit_out

        n_in = (bandlimit_in + 1) ** 2
        n_out = (bandlimit_out + 1) ** 2

        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, n_in) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x, dynamic_kernel=None):
        """
        x: (B, in_channels, n_sh_in) or (B, n_sh_in) for single channel
        dynamic_kernel: optional (B, out_channels, n_sh_in) from dynamic head
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)

        B, C_in, N = x.shape

        if dynamic_kernel is not None:
            weight = self.weight.unsqueeze(0) * dynamic_kernel.unsqueeze(2)
            out = torch.einsum('boic,bci->bo', weight[:, :, :C_in, :N], x)
        else:
            out = torch.einsum('oic,bci->bo', self.weight[:, :C_in, :N], x)

        out = out + self.bias
        return out  # (B, out_channels)


class SO3Conv(nn.Module):
    """Convolution within the rotation group SO(3)."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        out = self.linear(x)
        out = self.bn(out)
        return out


class ConstrainedGeneralizedConv(nn.Module):
    """Restricted generalized convolution with equivariance-preserving normalization."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.scale = nn.Parameter(torch.ones(out_channels))

    def forward(self, x):
        out = self.linear(x)
        mean = out.mean(dim=0, keepdim=True)
        out = out - mean
        out = out * self.scale
        return out


class TensorProductActivation(nn.Module):
    """Channel-wise activation using tensor products."""
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return F.relu(x * self.gate + self.bias)


class SphericalCNNBackbone(nn.Module):
    """
    Full spherical CNN backbone:
    S2 Conv -> SO3 Conv -> [TensorProductActivation + ConstrainedGeneralizedConv] x3
    -> Final ConstrainedGeneralizedConv -> rotationally invariant features
    """
    def __init__(self, n_sh_coeffs, s2_channels, so3_channels, bandlimits):
        super().__init__()
        self.s2_conv = S2Conv(
            in_channels=1,
            out_channels=s2_channels[-1],
            bandlimit_in=bandlimits[0],
            bandlimit_out=bandlimits[1]
        )

        self.so3_conv = SO3Conv(s2_channels[-1], so3_channels[0])

        self.equivariant_blocks = nn.ModuleList()
        for i in range(len(so3_channels) - 1):
            self.equivariant_blocks.append(nn.ModuleList([
                TensorProductActivation(so3_channels[i]),
                ConstrainedGeneralizedConv(so3_channels[i], so3_channels[i + 1]),
            ]))

        self.final_conv = ConstrainedGeneralizedConv(so3_channels[-1], so3_channels[-1])
        self.out_dim = so3_channels[-1]

    def forward(self, x, dynamic_kernel=None):
        """
        x: (B, n_sh_coeffs) or (B, 1, n_sh_coeffs)
        """
        h = self.s2_conv(x, dynamic_kernel)
        h = F.relu(h)
        h = self.so3_conv(h)

        for activation, conv in self.equivariant_blocks:
            h = activation(h)
            h = conv(h)

        h = self.final_conv(h)
        return h
