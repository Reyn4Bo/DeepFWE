import torch
import torch.nn as nn
from models.dynamic_head import DynamicHead
from models.spherical_cnn import SphericalCNNBackbone


class FWENet(nn.Module):
    """
    Free Water Elimination Network.
    Combines Dynamic Head for multi-shell adaptability with Spherical CNN backbone.
    Outputs free water fraction f_fw ∈ [0, 1].
    """
    def __init__(self, num_shells=3, sh_degree=8, s2_channels=(1, 20, 22),
                 so3_channels=(22, 24, 26, 28), bandlimits=(20, 10, 10, 6, 3, 1),
                 fc_hidden=(256, 128), dropout=0.1):
        super().__init__()
        self.num_shells = num_shells
        self.n_sh_coeffs = (sh_degree + 1) ** 2

        self.dynamic_head = DynamicHead(
            num_shells=num_shells,
            n_sh_coeffs=self.n_sh_coeffs,
            out_channels=s2_channels[-1]
        )

        self.backbone = SphericalCNNBackbone(
            n_sh_coeffs=self.n_sh_coeffs,
            s2_channels=list(s2_channels),
            so3_channels=list(so3_channels),
            bandlimits=list(bandlimits)
        )

        fc_input_dim = self.backbone.out_dim + num_shells * self.n_sh_coeffs
        layers = []
        in_dim = fc_input_dim
        for h_dim in fc_hidden:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        layers.append(nn.Sigmoid())
        self.fc = nn.Sequential(*layers)

    def forward(self, sh_input, shell_mask):
        """
        Args:
            sh_input: (B, K, C) SH coefficients per shell
            shell_mask: (B, K) binary shell availability
        Returns:
            fw_fraction: (B,) predicted free water fraction
        """
        scaled_input, dynamic_kernel = self.dynamic_head(sh_input, shell_mask)

        combined_sh = (sh_input * shell_mask.unsqueeze(-1)).mean(dim=1)
        backbone_features = self.backbone(combined_sh, dynamic_kernel)

        combined = torch.cat([backbone_features, scaled_input], dim=-1)
        fw_fraction = self.fc(combined).squeeze(-1)
        return fw_fraction

    def freeze_backbone(self):
        for param in self.dynamic_head.parameters():
            param.requires_grad = False
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.dynamic_head.parameters():
            param.requires_grad = True
        for param in self.backbone.parameters():
            param.requires_grad = True
