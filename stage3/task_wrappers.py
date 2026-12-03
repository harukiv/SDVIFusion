import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import ImageDraw, Image
from torchvision.utils import save_image
from torchvision.transforms.functional import to_pil_image
from SegFormer.tools.load_model import load_segformer_model, SegmentationMetric
from yolov5.load_model import load_yolov5_model, DetectionMetric
from CTDNet.src.load_model import load_ctdnet_model, SaliencyMetric


def dice_loss_with_logits(pred_logits, target, eps=1e-6):
    pred = torch.sigmoid(pred_logits)

    inter = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))

    dice = (2.0 * inter + eps) / (union + eps)

    return 1.0 - dice.mean()


def xyxy_to_yolo_targets(det_targets, image_h, image_w, device):
    targets_out = []

    for b, t in enumerate(det_targets):
        boxes = t["boxes"].to(device).float()
        labels = t["labels"].to(device).float()

        if boxes.numel() == 0:
            continue

        x1 = boxes[:, 0] / image_w
        y1 = boxes[:, 1] / image_h
        x2 = boxes[:, 2] / image_w
        y2 = boxes[:, 3] / image_h

        xc = (x1 + x2) / 2.0
        yc = (y1 + y2) / 2.0
        bw = (x2 - x1).clamp(min=1e-6)
        bh = (y2 - y1).clamp(min=1e-6)

        batch_idx = torch.full_like(labels, float(b))

        one = torch.stack([batch_idx, labels, xc, yc, bw, bh], dim=1)

        targets_out.append(one)

    if len(targets_out) == 0:
        return torch.zeros((0, 6), device=device)

    return torch.cat(targets_out, dim=0)


def unwrap_loss_output(loss_output):
    if isinstance(loss_output, torch.Tensor):
        return loss_output, {"task_loss": float(loss_output.detach().cpu())}

    if isinstance(loss_output, dict):
        total = 0.0
        logs = {}

        for k, v in loss_output.items():
            if isinstance(v, torch.Tensor):
                logs[k] = float(v.detach().mean().cpu())
                if "loss" in k:
                    total = total + v.mean()
            else:
                logs[k] = v

        logs["task_loss"] = float(total.detach().cpu())
        return total, logs

    if isinstance(loss_output, (list, tuple)):
        loss = loss_output[0]
        return loss, {"task_loss": float(loss.detach().cpu())}

    raise TypeError(f"{type(loss_output)}")


class TaskWrapper:
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.task_name = args.task_name

        self.model = self._build_model()
        self.loss_fn = self._build_loss()
        self.metric = self._build_metric()

    def eval(self):
        if hasattr(self.model, "eval"):
            self.model.eval()
        return self

    def train(self, mode=True):
        if hasattr(self.model, "train"):
            self.model.train(mode)
        return self

    def _build_model(self):
        if self.task_name == "segmentation":
            segformer_parent = self.args.segformer_root
            segformer_dir = os.path.join(self.args.segformer_root, "SegFormer")

            if segformer_parent not in sys.path:
                sys.path.insert(0, segformer_parent)

            if segformer_dir not in sys.path:
                sys.path.insert(0, segformer_dir)

            out = load_segformer_model(
                config_path=self.args.segformer_config,
                checkpoint_path=self.args.segformer_ckpt,
                device=self.device, normalize=True, freeze=True)

            if isinstance(out, tuple):
                model, cfg = out
                self.seg_cfg = cfg
            else:
                model = out
                self.seg_cfg = None

            return model

        elif self.task_name == "detection":
            if self.args.yolo_root not in sys.path:
                sys.path.insert(0, self.args.yolo_root)

            model = load_yolov5_model(
                yolo_root=self.args.yolo_root,
                cfg_path=self.args.yolo_cfg,
                checkpoint_path=self.args.yolo_ckpt,
                device=self.device,
                nc=self.args.det_num_classes,
                freeze=True,
                conf_thres=getattr(self.args, "yolo_metric_conf_thres", 0.001),
                iou_thres=getattr(self.args, "yolo_metric_iou_thres", 0.6),
            )

            return model


        elif self.task_name == "saliency":
            if self.args.ctdnet_root not in sys.path:
                sys.path.insert(0, self.args.ctdnet_root)

            model = load_ctdnet_model(
                ctdnet_root=self.args.ctdnet_root,
                checkpoint_path=self.args.ctdnet_ckpt,
                device=self.device,
                normalize=getattr(self.args, "ctdnet_normalize", False),
                freeze=True,
                mode="test",
            )
            return model

    def _build_loss(self):
        if self.task_name == "saliency":
            return nn.BCEWithLogitsLoss()

        elif self.task_name in ["segmentation", "detection"]:
            return None

        else:
            raise NotImplementedError(f"Unknown task_name: {self.task_name}")

    def _build_metric(self):
        if self.task_name == "segmentation":
            if hasattr(self, "seg_cfg") and self.seg_cfg is not None:
                num_classes = self.seg_cfg.model.decode_head.num_classes
            else:
                num_classes = getattr(self.args, "num_classes", 15)

            return SegmentationMetric(
                num_classes=num_classes,
                ignore_index=getattr(self.args, "seg_ignore_index", 255),
                reduce_zero_label=getattr(self.args, "seg_reduce_zero_label", False),
            )

        elif self.task_name == "detection":
            return DetectionMetric(
                num_classes=self.args.det_num_classes,
                iou_thres=getattr(self.args, "det_metric_iou", 0.5),
            )

        elif self.task_name == "saliency":
            return SaliencyMetric(
                beta2=getattr(self.args, "saliency_beta2", 0.3),
                num_thresholds=getattr(self.args, "saliency_num_thresholds", 256),
            )

        else:
            raise NotImplementedError(f"Unknown task_name: {self.task_name}")


    def compute_loss(self, fused_rgb, batch):
        if self.task_name == "segmentation":
            seg_label = batch["seg_label"].to(self.device)
            loss, log_vars = self.model.compute_loss(fused_rgb=fused_rgb, seg_label=seg_label)

            return loss, log_vars

        elif self.task_name == "detection":
            det_targets = batch["det_targets"]
            _, _, h, w = fused_rgb.shape
            yolo_targets = xyxy_to_yolo_targets(det_targets=det_targets, image_h=h, image_w=w, device=self.device)

            loss_output = self.model(fused_rgb=fused_rgb, targets=yolo_targets)

            return unwrap_loss_output(loss_output)


        elif self.task_name == "saliency":
            sal_label = batch["sal_label"].to(self.device).float()
            if sal_label.dim() == 3:
                sal_label = sal_label.unsqueeze(1)
            if sal_label.max() > 1.0:
                sal_label = sal_label / 255.0

            shape = sal_label.shape[-2:]
            pred_sal = self.model(fused_rgb, shape=shape)
            pred_sal = self._extract_saliency_output(pred_sal)

            if pred_sal.shape[-2:] != sal_label.shape[-2:]:
                pred_sal = F.interpolate(pred_sal, size=sal_label.shape[-2:], mode="bilinear", align_corners=False)

            bce = self.loss_fn(pred_sal, sal_label)
            dice = dice_loss_with_logits(pred_sal, sal_label)
            loss = bce + dice

            return loss, {
                "task_loss": float(loss.detach().cpu()),
                "bce_loss": float(bce.detach().cpu()),
                "dice_loss": float(dice.detach().cpu()),
            }

        else:
            raise NotImplementedError(f"Unknown task_name: {self.task_name}")

    @torch.no_grad()
    def update_metric(self, fused_rgb, batch):
        if self.task_name == "segmentation":
            seg_label = batch["seg_label"].to(self.device)
            pred = self.model.predict(fused_rgb)
            self.metric.update(pred, seg_label)


        elif self.task_name == "detection":
            det_targets = batch["det_targets"]

            dets = self.model.predict(
                fused_rgb=fused_rgb,
                conf_thres=getattr(self.args, "yolo_metric_conf_thres", 0.001),
                iou_thres=getattr(self.args, "yolo_metric_iou_thres", 0.6))

            self.metric.update(dets, det_targets)

        elif self.task_name == "saliency":
            sal_label = batch["sal_label"].to(self.device).float()

            pred_sal = self.model(fused_rgb)
            pred_sal = self._extract_saliency_output(pred_sal)

            pred_prob = torch.sigmoid(pred_sal).clamp(0, 1)

            self.metric.update(pred_prob, sal_label)

        else:
            raise NotImplementedError(f"Unknown task_name: {self.task_name}")

    @torch.no_grad()
    def update_metric_and_save(self, fused_rgb, batch, names, save_dir, save_fusion=True):
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)

        if save_fusion and save_dir is not None:
            fusion_dir = os.path.join(save_dir, "fusion_images")
            self._save_fusion_images(fused_rgb=fused_rgb, names=names, save_dir=fusion_dir)

        if self.task_name == "detection":
            self._update_and_save_detection(fused_rgb=fused_rgb, batch=batch, names=names, save_dir=save_dir)

        elif self.task_name == "segmentation":
            self._update_and_save_segmentation(fused_rgb=fused_rgb, batch=batch, names=names, save_dir=save_dir)

        elif self.task_name == "saliency":
            self._update_and_save_saliency(fused_rgb=fused_rgb, batch=batch, names=names, save_dir=save_dir)

        else:
            self.update_metric(fused_rgb=fused_rgb, batch=batch)


    def compute_metrics(self):
        return self.metric.compute()

    def reset_metrics(self):
        self.metric.reset()

    @staticmethod
    def _extract_saliency_output(pred_sal):
        if isinstance(pred_sal, dict):
            if "out" in pred_sal:
                pred_sal = pred_sal["out"]
            elif "saliency" in pred_sal:
                pred_sal = pred_sal["saliency"]
            elif "pred" in pred_sal:
                pred_sal = pred_sal["pred"]
            elif "logits" in pred_sal:
                pred_sal = pred_sal["logits"]
            else:
                raise KeyError(f"Unknown saliency output keys: {pred_sal.keys()}")

        if isinstance(pred_sal, (list, tuple)):
            pred_sal = pred_sal[0]

        if pred_sal.dim() == 3:
            pred_sal = pred_sal.unsqueeze(1)

        return pred_sal

    def _save_fusion_images(self, fused_rgb, names, save_dir):
        os.makedirs(save_dir, exist_ok=True)

        fused_rgb_cpu = fused_rgb.detach().cpu()

        for b in range(fused_rgb_cpu.shape[0]):
            name = os.path.basename(names[b])
            save_path = os.path.join(save_dir, name)
            save_image(fused_rgb_cpu[b], save_path)

    def _update_and_save_segmentation(self, fused_rgb, batch, names, save_dir=None):
        seg_label = batch["seg_label"].to(self.device)

        pred = self.model.predict(fused_rgb)

        self.metric.update(pred, seg_label)

        seg_img_dir = os.path.join(save_dir, "segmentation_images")
        os.makedirs(seg_img_dir, exist_ok=True)

        for b in range(pred.shape[0]):
            name = os.path.basename(names[b])
            stem = os.path.splitext(name)[0]
            self._save_segmentation_image(pred_mask=pred[b], save_path=os.path.join(seg_img_dir, stem + ".png"))

    def _save_segmentation_image(self, pred_mask, save_path):
        pred_mask = pred_mask.detach().cpu().long().numpy()

        palette = getattr(self.model, "PALETTE", None)
        if palette is None and hasattr(self.model, "model"):
            palette = getattr(self.model.model, "PALETTE", None)

        if palette is None:
            palette = [[0, 0, 0], [179, 228, 228], [181, 57, 133], [67, 162, 177],
                       [200, 178, 50], [132, 45, 199], [66, 172, 84], [179, 73, 79],
                       [76, 99, 166], [66, 121, 253], [137, 165, 91], [155, 97, 152],
                       [105, 153, 140], [222, 215, 158], [135, 113, 90]]

        palette = np.array(palette, dtype=np.uint8)
        h, w = pred_mask.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)

        num_colors = len(palette)
        for cls_id in range(num_colors):
            color_mask[pred_mask == cls_id] = palette[cls_id]

        Image.fromarray(color_mask).save(save_path)

    @torch.no_grad()
    def _update_and_save_detection(self, fused_rgb, batch, names, save_dir=None):
        det_targets = batch["det_targets"]

        dets_metric = self.model.predict(
            fused_rgb=fused_rgb,
            conf_thres=getattr(self.args, "yolo_metric_conf_thres", 0.001),
            iou_thres=getattr(self.args, "yolo_metric_iou_thres", 0.6),
        )
        self.metric.update(dets_metric, det_targets)

        dets_vis = self.model.predict(
            fused_rgb=fused_rgb,
            conf_thres=getattr(self.args, "yolo_vis_conf_thres", 0.25),
            iou_thres=getattr(self.args, "yolo_vis_iou_thres", 0.45),
        )

        det_img_dir = os.path.join(save_dir, "detection_images")
        os.makedirs(det_img_dir, exist_ok=True)

        for b in range(fused_rgb.shape[0]):
            name = os.path.basename(names[b])
            stem = os.path.splitext(name)[0]
            self._save_yolo_image(img_tensor=fused_rgb[b], det=dets_vis[b],
                                  save_path=os.path.join(det_img_dir, stem + ".png"))

    def _get_m3fd_yolo_color(self, cls_id):
        color_map = {
            0: (4, 42, 255),
            1: (11, 219, 235),
            2: (243, 243, 243),
            3: (17, 31, 104),
            4: (0, 223, 183),
            5: (255, 111, 221),
        }

        return color_map.get(int(cls_id), (255, 0, 0))

    def _get_text_color(self, box_color):
        r, g, b = box_color
        brightness = 0.299 * r + 0.587 * g + 0.114 * b

        if brightness > 150:
            return (17, 31, 104)
        else:
            return (255, 255, 255)

    def _save_yolo_image(self, img_tensor, det, save_path):
        img = to_pil_image(img_tensor.detach().cpu().clamp(0, 1))
        draw = ImageDraw.Draw(img)

        class_names = getattr(self.args, "det_class_names", None)

        if class_names is None:
            class_names = ["People", "Car", "Bus", "Motorcycle", "Lamp", "Truck"]

        if det is not None and det.shape[0] > 0:
            det = det.detach().cpu()

            for row in det:
                x1, y1, x2, y2, conf, cls = row.tolist()

                cls_id = int(cls)
                conf = float(conf)

                if 0 <= cls_id < len(class_names):
                    cls_name = class_names[cls_id]
                else:
                    cls_name = str(cls_id)

                label = f"{cls_name} {conf:.2f}"

                color = self._get_m3fd_yolo_color(cls_id)
                text_color = self._get_text_color(color)

                x1 = float(x1)
                y1 = float(y1)
                x2 = float(x2)
                y2 = float(y2)

                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

                try:
                    text_bbox = draw.textbbox((x1, y1), label)
                    tw = text_bbox[2] - text_bbox[0]
                    th = text_bbox[3] - text_bbox[1]
                except Exception:
                    tw, th = draw.textsize(label)

                label_y1 = max(0, y1 - th - 4)
                label_y2 = max(th + 4, y1)

                draw.rectangle([x1, label_y1, x1 + tw + 6, label_y2], fill=color)

                draw.text((x1 + 3, label_y1 + 2), label, fill=text_color)

        img.save(save_path)


    @torch.no_grad()
    def _update_and_save_saliency(self, fused_rgb, batch, names, save_dir=None):
        sal_label = batch["sal_label"].to(self.device).float()

        if sal_label.dim() == 3:
            sal_label = sal_label.unsqueeze(1)

        if sal_label.max() > 1.0:
            sal_label = sal_label / 255.0

        shape = sal_label.shape[-2:]

        pred_sal = self.model(fused_rgb, shape=shape)
        pred_sal = self._extract_saliency_output(pred_sal)

        if pred_sal.shape[-2:] != sal_label.shape[-2:]:
            pred_sal = F.interpolate(
                pred_sal,
                size=sal_label.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        pred_prob = torch.sigmoid(pred_sal).clamp(0, 1)

        self.metric.update(pred_prob, sal_label)

        sal_img_dir = os.path.join(save_dir, "saliency_images")
        sal_bin_dir = os.path.join(save_dir, "saliency_binary_images")

        os.makedirs(sal_img_dir, exist_ok=True)
        os.makedirs(sal_bin_dir, exist_ok=True)

        threshold = getattr(self.args, "saliency_threshold", 0.5)

        pred_prob_cpu = pred_prob.detach().cpu()

        for b in range(pred_prob_cpu.shape[0]):
            name = os.path.basename(names[b])
            stem = os.path.splitext(name)[0]

            pred_np = (pred_prob_cpu[b, 0].numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(pred_np).save(os.path.join(sal_img_dir, stem + ".png"))

            pred_bin_np = (pred_np >= int(threshold * 255)).astype(np.uint8) * 255
            Image.fromarray(pred_bin_np).save(os.path.join(sal_bin_dir, stem + ".png"))


def build_task_wrapper(args, device):
    return TaskWrapper(args=args, device=device)


def compute_task_loss(task_wrapper, fused_rgb, batch):
    return task_wrapper.compute_loss(fused_rgb=fused_rgb, batch=batch)


@torch.no_grad()
def update_task_metric(task_wrapper, fused_rgb, batch):
    task_wrapper.update_metric(fused_rgb=fused_rgb, batch=batch)


def compute_task_metrics(task_wrapper):
    return task_wrapper.compute_metrics()


def reset_task_metrics(task_wrapper):
    task_wrapper.reset_metrics()