import torch
import torch.nn as nn
from models.utils import ConvBNReLU, ResidualBlock


class DynamicTaskLibrary(nn.Module):
    def __init__(self, task_dim=128):
        super().__init__()
        self.task_dim = task_dim
        self.task_offsets = nn.ParameterDict()

    def add_task(self, task_name: str):
        if task_name in self.task_offsets:
            print(f"[DTL] Task already exists: {task_name}")
            return

        self.task_offsets[task_name] = nn.Parameter(torch.zeros(self.task_dim))
        print(f"[DTL] Added new task: {task_name}")

    def forward(self, task_name: str, batch_size: int, device):
        if task_name not in self.task_offsets:
            raise ValueError(f"Task '{task_name}' has not been added to DTL.")

        offset = self.task_offsets[task_name]
        offset = offset.unsqueeze(0).expand(batch_size, -1).to(device)
        return offset


class SideNet(nn.Module):
    def __init__(self, feat_dim=128, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            ConvBNReLU(feat_dim * 2, hidden_dim),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            ConvBNReLU(hidden_dim, hidden_dim),
        )

    def forward(self, vis_feat, pseudo_ir_feat):
        x = torch.cat([vis_feat, pseudo_ir_feat], dim=1)
        return self.net(x)


class TaskResidualGenerator(nn.Module):
    def __init__(self, hidden_dim=128, task_dim=128, adapter_channels=None, residual_scale=0.1,):
        super().__init__()

        if adapter_channels is None:
            adapter_channels = {
                "fusion_block1": 128,
                "fusion_block2": 128,
                "fusion_block3": 128,
            }

        self.residual_scale = residual_scale
        self.adapter_channels = adapter_channels

        self.task_proj = nn.Sequential(
            nn.Linear(task_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.generators = nn.ModuleDict()

        for name, channels in adapter_channels.items():
            self.generators[name] = nn.Sequential(
                ConvBNReLU(hidden_dim, hidden_dim),
                ResidualBlock(hidden_dim),
                nn.Conv2d(hidden_dim, channels, kernel_size=3, padding=1),
            )

        for gen in self.generators.values():
            last = gen[-1]
            nn.init.zeros_(last.weight)
            if last.bias is not None:
                nn.init.zeros_(last.bias)

    def forward(self, shared_feat, task_offset):
        task_vec = self.task_proj(task_offset)
        task_map = task_vec[:, :, None, None]

        x = shared_feat + task_map

        adapter_residuals = {}
        for name, gen in self.generators.items():
            adapter_residuals[name] = gen(x) * self.residual_scale

        return adapter_residuals


class SharedAdapterForEWC(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.sidenet = adapter.sidenet
        self.residual_generator = adapter.residual_generator

class OpenTaskAdapter(nn.Module):
    def __init__(self, feat_dim=128, hidden_dim=128, task_dim=128, adapter_channels=None, residual_scale=0.1):
        super().__init__()

        self.sidenet = SideNet(feat_dim=feat_dim,  hidden_dim=hidden_dim)
        self.dtl = DynamicTaskLibrary(task_dim=task_dim)
        self.residual_generator = TaskResidualGenerator(
            hidden_dim=hidden_dim,
            task_dim=task_dim,
            adapter_channels=adapter_channels,
            residual_scale=residual_scale
        )

    def add_task(self, task_name: str):
        self.dtl.add_task(task_name)

    def forward(self, vis_feat, pseudo_ir_feat, task_name: str):
        b = vis_feat.shape[0]
        device = vis_feat.device

        shared_feat = self.sidenet(vis_feat, pseudo_ir_feat)

        task_offset = self.dtl(task_name=task_name, batch_size=b, device=device)

        adapter_residuals = self.residual_generator(shared_feat=shared_feat, task_offset=task_offset)

        return {
            "adapter_residuals": adapter_residuals,
            "shared_feat": shared_feat,
            "task_offset": task_offset
        }