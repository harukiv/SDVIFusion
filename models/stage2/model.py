import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils import *

class FusionBlock(nn.Module):
    def __init__(self, channels, block_name):
        super().__init__()

        self.block_name = block_name

        self.res1 = ResidualBlock(channels)
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()
        self.res2 = ResidualBlock(channels)

    def forward(self, x, adapter_residual=None):
        x = self.res1(x)
        x = self.ca(x)
        x = self.sa(x)

        if adapter_residual is not None:
            x = x + adapter_residual

        x = self.res2(x)
        return x


class BaseTCF(nn.Module):
    def __init__(self, feat_dim=128, hidden_dim=128):
        super().__init__()

        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim

        self.in_proj = ConvBNReLU(feat_dim * 2, hidden_dim)

        self.fusion_block1 = FusionBlock(hidden_dim, block_name="fusion_block1")
        self.fusion_block2 = FusionBlock(hidden_dim, block_name="fusion_block2")
        self.fusion_block3 = FusionBlock(hidden_dim, block_name="fusion_block3")

        self.up1 = nn.Sequential(
            ConvBNReLU(hidden_dim, hidden_dim // 2),
            ResidualBlock(hidden_dim // 2)
        )

        self.up2 = nn.Sequential(
            ConvBNReLU(hidden_dim // 2, hidden_dim // 4),
            ResidualBlock(hidden_dim // 4)
        )

        self.out_head = nn.Sequential(
            ConvBNReLU(hidden_dim // 4, hidden_dim // 4),
            ConvBNReLU(hidden_dim // 4, hidden_dim // 8),
            nn.Conv2d(hidden_dim // 8, 1, kernel_size=3, padding=1),
            nn.Tanh()
        )

        self.res_gate = nn.Sequential(
            nn.Conv2d(hidden_dim // 4, hidden_dim // 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 8, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        self.res_scale = nn.Parameter(torch.tensor(0.2))

    def get_adapter_channels(self):
        return {
            "fusion_block1": self.hidden_dim,
            "fusion_block2": self.hidden_dim,
            "fusion_block3": self.hidden_dim,
        }

    def freeze_base(self):
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, vis_feat, pseudo_ir_feat, vis_y, adapter_residuals=None, return_features=False):

        if adapter_residuals is None:
            adapter_residuals = {}

        x = torch.cat([vis_feat, pseudo_ir_feat], dim=1)
        x = self.in_proj(x)

        feat_dict = {}

        x = self.fusion_block1(x, adapter_residual=adapter_residuals.get("fusion_block1", None))
        feat_dict["fusion_block1"] = x

        x = self.fusion_block2(x, adapter_residual=adapter_residuals.get("fusion_block2", None))
        feat_dict["fusion_block2"] = x

        x = self.fusion_block3(x, adapter_residual=adapter_residuals.get("fusion_block3", None))
        feat_dict["fusion_block3"] = x

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up1(x)

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up2(x)

        if x.shape[-2:] != vis_y.shape[-2:]:
            x = F.interpolate(x, size=vis_y.shape[-2:], mode="bilinear", align_corners=False)

        gate = self.res_gate(x)
        residual = self.out_head(x)
        fused_img = torch.clamp(vis_y + gate * residual, 0, 1)

        if return_features:
            return {"fused_img": fused_img, "features": feat_dict}

        return {"fused_img": fused_img}