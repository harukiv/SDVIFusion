import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
from models.utils import *
import os
from torchvision.utils import save_image

try:
    from torchvision.models.detection import (
        maskrcnn_resnet50_fpn,
        MaskRCNN_ResNet50_FPN_Weights,
    )
    _HAS_NEW_TV_API = True
except Exception:
    from torchvision.models.detection import maskrcnn_resnet50_fpn
    _HAS_NEW_TV_API = False


class VisibleYEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, base_dim: int = 32, out_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, base_dim),
            ConvBNReLU(base_dim, base_dim),
        )
        self.down1 = nn.Sequential(
            ConvBNReLU(base_dim, base_dim * 2, stride=2),
            ResidualBlock(base_dim * 2),
        )
        self.down2 = nn.Sequential(
            ConvBNReLU(base_dim * 2, base_dim * 4, stride=2),
            ResidualBlock(base_dim * 4),
        )
        self.proj = nn.Sequential(
            ConvBNReLU(base_dim * 4, out_dim),
            ResidualBlock(out_dim),
        )

    def forward(self, vis_y: torch.Tensor) -> Dict[str, torch.Tensor]:
        x0 = self.stem(vis_y)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        feat = self.proj(x2)

        return {"x0": x0, "x1": x1, "x2": x2, "feat": feat}

class InstanceSegBranch(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        freeze: bool = True,
        score_thresh: float = 0.5,
        max_instances: int = 32,
    ):
        super().__init__()

        if _HAS_NEW_TV_API:
            weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
            self.detector = maskrcnn_resnet50_fpn(weights=weights)
        else:
            self.detector = maskrcnn_resnet50_fpn(pretrained=pretrained)

        self.freeze = freeze
        self.score_thresh = score_thresh
        self.max_instances = max_instances

        if freeze:
            for p in self.detector.parameters():
                p.requires_grad = False

        self.detector.eval()

    @staticmethod
    def _compute_instance_boundary(masks: torch.Tensor) -> torch.Tensor:
        if masks.numel() == 0:
            return masks

        dx = torch.abs(masks[:, :, 1:] - masks[:, :, :-1])
        dy = torch.abs(masks[:, 1:, :] - masks[:, :-1, :])

        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))

        boundary = (dx + dy).clamp(0.0, 1.0)
        return boundary

    def forward(self, vis_rgb: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, _, h, w = vis_rgb.shape
        device = vis_rgb.device

        self.detector.eval()

        imgs = [img.clamp(0.0, 1.0) for img in vis_rgb]

        with torch.no_grad():
            preds = self.detector(imgs)

        masks_list = []
        labels_list = []
        scores_list = []
        boundary_strength_list = []
        boundary_map_list = []

        max_n = 1

        for pred in preds:
            scores = pred["scores"]
            labels = pred["labels"].long()
            masks = pred["masks"].squeeze(1)

            keep = scores >= self.score_thresh
            keep_idx = torch.nonzero(keep, as_tuple=False).squeeze(1)

            if self.max_instances is not None and keep_idx.numel() > self.max_instances:
                keep_idx = keep_idx[:self.max_instances]

            masks = masks[keep_idx]
            labels = labels[keep_idx]
            scores = scores[keep_idx]

            n_i = masks.shape[0]
            max_n = max(max_n, n_i)

            if n_i > 0:
                masks = F.interpolate(masks.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
                masks = masks.clamp(0.0, 1.0)

                inst_boundary = self._compute_instance_boundary(masks)

                boundary_strength = inst_boundary.flatten(1).sum(dim=-1) / (masks.flatten(1).sum(dim=-1) + 1e-6)

                boundary_map = inst_boundary.amax(dim=0, keepdim=True)
            else:
                masks = vis_rgb.new_zeros((0, h, w))
                labels = torch.zeros((0,), dtype=torch.long, device=device)
                scores = vis_rgb.new_zeros((0,))
                boundary_strength = vis_rgb.new_zeros((0,))
                boundary_map = vis_rgb.new_zeros((1, h, w))

            masks_list.append(masks)
            labels_list.append(labels)
            scores_list.append(scores)
            boundary_strength_list.append(boundary_strength)
            boundary_map_list.append(boundary_map)

        instance_masks = vis_rgb.new_zeros((b, max_n, h, w))
        instance_labels = torch.zeros((b, max_n), dtype=torch.long, device=device)
        instance_scores = vis_rgb.new_zeros((b, max_n))
        instance_boundary_strength = vis_rgb.new_zeros((b, max_n))
        node_valid_mask = torch.zeros((b, max_n), dtype=torch.bool, device=device)
        boundary_map = vis_rgb.new_zeros((b, 1, h, w))

        for i in range(b):
            n_i = masks_list[i].shape[0]
            if n_i == 0:
                continue

            instance_masks[i, :n_i] = masks_list[i]
            instance_labels[i, :n_i] = labels_list[i]
            instance_scores[i, :n_i] = scores_list[i]
            instance_boundary_strength[i, :n_i] = boundary_strength_list[i]
            node_valid_mask[i, :n_i] = True
            boundary_map[i] = boundary_map_list[i]

        confidence_map = (instance_masks * instance_scores[:, :, None, None]).amax(dim=1, keepdim=True)

        instance_count = node_valid_mask.sum(dim=1)

        return {
            "instance_masks": instance_masks,
            "instance_labels": instance_labels,
            "instance_scores": instance_scores,
            "instance_boundary_strength": instance_boundary_strength,
            "node_valid_mask": node_valid_mask,
            "confidence_map": confidence_map,
            "boundary_map": boundary_map,
            "instance_count": instance_count,
        }

class InstancePrototypeExtractor(nn.Module):
    def __init__(self, feat_dim: int, node_dim: int, num_instance_classes: int = 91):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, node_dim),
            nn.ReLU(inplace=True),
            nn.Linear(node_dim, node_dim),
        )
        self.label_embed = nn.Embedding(num_instance_classes + 1, node_dim)

    def forward(
        self,
        feat: torch.Tensor,
        instance_masks: torch.Tensor,
        node_valid_mask: torch.Tensor,
        instance_labels: torch.Tensor,
    ) -> torch.Tensor:
        b, c, h, w = feat.shape

        masks = F.interpolate(instance_masks, size=(h, w), mode="bilinear", align_corners=False)
        masks = masks * node_valid_mask[:, :, None, None].float()

        feat_flat = feat.view(b, c, -1)
        masks_flat = masks.view(b, masks.shape[1], -1)
        masks_norm = masks_flat / (masks_flat.sum(dim=-1, keepdim=True) + 1e-6)

        pooled = torch.einsum("bcn,bkn->bkc", feat_flat, masks_norm)
        nodes = self.proj(pooled)

        labels = instance_labels.clamp(min=0, max=self.label_embed.num_embeddings - 1)
        nodes = nodes + self.label_embed(labels)

        nodes = nodes * node_valid_mask[:, :, None].float()
        return nodes


class InstanceRelationGraphBuilder(nn.Module):
    def __init__(self, node_dim: int):
        super().__init__()
        self.q_proj = nn.Linear(node_dim, node_dim)
        self.k_proj = nn.Linear(node_dim, node_dim)

        self.edge_mlp = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    @staticmethod
    def _pair_valid(node_valid_mask: torch.Tensor) -> torch.Tensor:
        return node_valid_mask[:, :, None] & node_valid_mask[:, None, :]

    @staticmethod
    def _spatial_adjacency(
        instance_masks: torch.Tensor,
        node_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        masks = (instance_masks > 0.5).float()
        masks = masks * node_valid_mask[:, :, None, None].float()

        dilated = F.max_pool2d(masks, kernel_size=5, stride=1, padding=2)

        m1 = dilated.flatten(2)
        m2 = masks.flatten(2)

        inter = torch.einsum("bkn,bjn->bkj", m1, m2)
        area1 = m1.sum(dim=-1, keepdim=True)
        area2 = m2.sum(dim=-1).unsqueeze(1)
        union = area1 + area2 - inter

        spatial_adj = inter / (union + 1e-6)
        return spatial_adj

    def forward(
        self,
        nodes: torch.Tensor,
        instance_masks: torch.Tensor,
        node_valid_mask: torch.Tensor,
        instance_labels: torch.Tensor,
    ) -> torch.Tensor:
        pair_valid = self._pair_valid(node_valid_mask)

        q = self.q_proj(nodes)
        k = self.k_proj(nodes)

        sim_logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        sim_logits = sim_logits.masked_fill(~pair_valid, -1e4)

        sim = torch.softmax(sim_logits, dim=-1)
        sim = sim * pair_valid.float()
        sim = sim / (sim.sum(dim=-1, keepdim=True) + 1e-6)

        spatial_adj = self._spatial_adjacency(instance_masks, node_valid_mask)
        spatial_adj = spatial_adj * pair_valid.float()

        label_pair = (instance_labels[:, :, None] == instance_labels[:, None, :]).float()
        label_pair = label_pair * pair_valid.float()

        edge_feat = torch.stack([sim, spatial_adj, label_pair], dim=-1)

        adj = torch.sigmoid(self.edge_mlp(edge_feat).squeeze(-1))
        adj = adj * pair_valid.float()

        n = adj.shape[-1]
        eye = torch.eye(n, device=adj.device).unsqueeze(0)
        diag = eye * node_valid_mask[:, :, None].float()

        adj = adj * (1.0 - eye) + diag
        adj = adj / (adj.sum(dim=-1, keepdim=True) + 1e-6)
        adj = adj * node_valid_mask[:, :, None].float()

        return adj


class GraphReasoningLayer(nn.Module):
    def __init__(self, node_dim: int):
        super().__init__()
        self.msg = nn.Linear(node_dim, node_dim)
        self.upd = nn.GRUCell(node_dim, node_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, node_valid_mask: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape

        msg = torch.matmul(adj, self.msg(x))
        x_new = self.upd(msg.reshape(-1, d), x.reshape(-1, d)).view(b, n, d)
        x_new = x_new * node_valid_mask[:, :, None].float()
        return x_new


class ThermalGraphInference(nn.Module):
    def __init__(self, node_dim: int = 128, depth: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([GraphReasoningLayer(node_dim) for _ in range(depth)])

        self.act_head = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.ReLU(inplace=True),
            nn.Linear(node_dim, 1),
        )
        self.res_head = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.ReLU(inplace=True),
            nn.Linear(node_dim, node_dim),
        )
        self.conf_head = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.ReLU(inplace=True),
            nn.Linear(node_dim, 1),
        )

    def forward(self, nodes: torch.Tensor, adj: torch.Tensor, node_valid_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = nodes
        for layer in self.layers:
            x = layer(x, adj, node_valid_mask)

        node_activation = torch.sigmoid(self.act_head(x))
        node_residual = self.res_head(x)
        node_confidence = torch.sigmoid(self.conf_head(x))

        valid = node_valid_mask[:, :, None].float()

        return {
            "node_feat": x * valid,
            "node_activation": node_activation * valid,
            "node_residual": node_residual * valid,
            "node_confidence": node_confidence * valid,
        }


class GraphToSpatialProjector(nn.Module):
    def __init__(self, node_dim: int, feat_dim: int):
        super().__init__()

        self.node_to_feat = nn.Sequential(
            nn.Linear(node_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, feat_dim),
        )

        self.refine = nn.Sequential(
            nn.Conv2d(feat_dim, feat_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim, feat_dim, kernel_size=3, padding=1),
        )

    def forward(self, graph_out, instance_masks, node_valid_mask, target_size):
        h, w = target_size

        masks = F.interpolate(instance_masks, size=(h, w), mode="bilinear", align_corners=False)
        masks = masks * node_valid_mask[:, :, None, None].float()
        masks = masks / (masks.sum(dim=1, keepdim=True) + 1e-6)

        node_feat = graph_out["node_feat"]
        node_feat = self.node_to_feat(node_feat)
        node_feat = node_feat * node_valid_mask[:, :, None].float()

        heat_feature = torch.einsum("bnhw,bnc->bchw", masks, node_feat)
        heat_feature = self.refine(heat_feature)

        return {"heat_feature": heat_feature}


class DeepSPINBlock(nn.Module):
    def __init__(self, feat_dim: int, num_blocks: int = 3):
        super().__init__()
        hidden_dim = feat_dim * 2

        layers = [ConvBNReLU(feat_dim, hidden_dim)]
        for _ in range(num_blocks):
            layers.append(ResidualBlock(hidden_dim))
        layers.append(ConvBNReLU(hidden_dim, feat_dim))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SPIN(nn.Module):
    def __init__(
        self,
        encoder_dim: int = 128,
        node_dim: int = 128,
        num_instance_classes: int = 91,
        score_thresh: float = 0.5,
        max_instances: int = 32,
        num_blocks: int = 3,
    ):
        super().__init__()

        self.instance_branch = InstanceSegBranch(
            pretrained=True,
            freeze=True,
            score_thresh=score_thresh,
            max_instances=max_instances,
        )

        self.y_encoder = VisibleYEncoder(in_channels=1, out_dim=encoder_dim)

        self.region_extractor = InstancePrototypeExtractor(
            feat_dim=encoder_dim,
            node_dim=node_dim,
            num_instance_classes=num_instance_classes,
        )

        self.graph_builder = InstanceRelationGraphBuilder(node_dim=node_dim)
        self.graph_reasoner = ThermalGraphInference(node_dim=node_dim)
        self.graph_projector = GraphToSpatialProjector(node_dim=node_dim, feat_dim=encoder_dim)

        self.pre = DeepSPINBlock(feat_dim=encoder_dim, num_blocks=num_blocks)
        self.act_gate = nn.Sequential(nn.Conv2d(1, encoder_dim, kernel_size=1), nn.Sigmoid())
        self.conf_gate = nn.Sequential(nn.Conv2d(1, encoder_dim, kernel_size=1), nn.Sigmoid())
        self.heat_conv = nn.Sequential(
            nn.Conv2d(encoder_dim, encoder_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.out = DeepSPINBlock(feat_dim=encoder_dim, num_blocks=num_blocks)

    def norm(self, t):
        t = t.detach().cpu()
        t = t - t.min()
        t = t / (t.max() + 1e-8)
        return t

    def forward(self, vis_y: torch.Tensor, vis_rgb: torch.Tensor) -> Dict[str, torch.Tensor]:

        if vis_y.shape[1] != 1:
            raise ValueError(f"vis_y must be [B,1,H,W], got {tuple(vis_y.shape)}")

        if vis_rgb.shape[1] != 3:
            raise ValueError(f"vis_rgb must be [B,3,H,W], got {tuple(vis_rgb.shape)}")

        inst_out = self.instance_branch(vis_rgb)

        y_enc = self.y_encoder(vis_y)
        vis_feat = y_enc["feat"]

        nodes = self.region_extractor(
            feat=vis_feat,
            instance_masks=inst_out["instance_masks"],
            node_valid_mask=inst_out["node_valid_mask"],
            instance_labels=inst_out["instance_labels"],
        )

        adj = self.graph_builder(
            nodes=nodes,
            instance_masks=inst_out["instance_masks"],
            node_valid_mask=inst_out["node_valid_mask"],
            instance_labels=inst_out["instance_labels"],
        )

        graph_out = self.graph_reasoner(nodes=nodes, adj=adj, node_valid_mask=inst_out["node_valid_mask"])

        thermal_maps = self.graph_projector(
            graph_out=graph_out,
            instance_masks=inst_out["instance_masks"],
            node_valid_mask=inst_out["node_valid_mask"],
            target_size=vis_feat.shape[-2:],
        )

        heat_feature = thermal_maps["heat_feature"]
        x = self.pre(vis_feat)
        heat_feature_refined = self.heat_conv(heat_feature)
        spin_after_feat = x + heat_feature_refined
        pseudo_ir_feat = self.out(spin_after_feat)

        return {
            **inst_out,
            **y_enc,
            **graph_out,
            **thermal_maps,
            "adj": adj,
            "nodes": nodes,
            "vis_feat": vis_feat,
            "pseudo_ir_feat": pseudo_ir_feat,
        }


class PseudoIRDecoder(nn.Module):
    def __init__(self, feat_dim: int = 128):
        super().__init__()
        self.conv1 = ConvBNReLU(feat_dim, feat_dim // 2)
        self.conv2 = ConvBNReLU(feat_dim // 2, feat_dim // 4)
        self.out_head = nn.Conv2d(feat_dim // 4, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, out_size):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.conv1(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.conv2(x)
        x = self.out_head(x)
        x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return torch.sigmoid(x)


class SGPR(nn.Module):
    def __init__(
        self,
        encoder_dim: int = 128,
        node_dim: int = 128,
        num_instance_classes: int = 91,
        score_thresh: float = 0.5,
        max_instances: int = 32,
    ):
        super().__init__()

        self.spin = SPIN(
            encoder_dim=encoder_dim,
            node_dim=node_dim,
            num_instance_classes=num_instance_classes,
            score_thresh=score_thresh,
            max_instances=max_instances,
        )

        self.pseudo_ir_decoder = PseudoIRDecoder(feat_dim=encoder_dim)

    def forward(
        self,
        vis_y: torch.Tensor,
        vis_rgb: torch.Tensor,
        return_img: bool = True,
    ) -> Dict[str, torch.Tensor]:

        spin_out = self.spin(vis_y=vis_y, vis_rgb=vis_rgb)

        pseudo_ir_feat = spin_out["pseudo_ir_feat"]
        out = {**spin_out, "pseudo_ir_feat": pseudo_ir_feat}

        if return_img:
            pseudo_ir_img = self.pseudo_ir_decoder(pseudo_ir_feat, out_size=vis_y.shape[-2:])
            out["pseudo_ir_img"] = pseudo_ir_img

        return out