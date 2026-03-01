import torch
import torch.nn as nn


class DynamicHead(nn.Module):
    """
    Generates parameters for the first S2 convolutional layer conditioned on
    shell availability. Uses binary coding m ∈ {0,1}^K to indicate presence/absence
    of each shell, then produces a feature scaling matrix for the S2 kernel.
    """
    def __init__(self, num_shells, n_sh_coeffs, out_channels):
        super().__init__()
        self.num_shells = num_shells
        self.n_sh_coeffs = n_sh_coeffs
        self.out_channels = out_channels
        self.in_features = num_shells * n_sh_coeffs

        self.code_encoder = nn.Sequential(
            nn.Linear(num_shells, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
        )

        self.scale_generator = nn.Sequential(
            nn.Linear(128, num_shells * n_sh_coeffs),
            nn.Sigmoid(),
        )

        self.kernel_generator = nn.Sequential(
            nn.Linear(128, out_channels * n_sh_coeffs),
        )

    def forward(self, sh_input, shell_mask):
        """
        Args:
            sh_input: (B, K, C) - SH coefficients per shell
            shell_mask: (B, K) - binary mask indicating shell availability
        Returns:
            scaled_input: (B, K*C) - scaled and concatenated input
            dynamic_kernel: (B, out_channels, C) - generated kernel weights
        """
        B, K, C = sh_input.shape

        masked_input = sh_input * shell_mask.unsqueeze(-1)  # (B, K, C)

        code_features = self.code_encoder(shell_mask)  # (B, 128)

        scale = self.scale_generator(code_features)  # (B, K*C)
        scale = scale.view(B, K, C)

        scaled_input = (masked_input * scale).view(B, -1)  # (B, K*C)

        kernel_weights = self.kernel_generator(code_features)  # (B, out_channels*C)
        dynamic_kernel = kernel_weights.view(B, self.out_channels, C)

        return scaled_input, dynamic_kernel
