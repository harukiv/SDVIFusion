import os
import random
from PIL import Image
import torch
import json
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import numpy as np


class TrainDataset_Stage1(Dataset):
    def __init__(self, img_path_ir, img_path_vis, img_path_processed, transform=None, crop_size=(128, 128)):
        self.img_path_ir = img_path_ir
        self.img_path_vis = img_path_vis
        self.img_path_processed = img_path_processed
        self.transform = transform
        self.crop_size = crop_size

        self.img_names = [
            img_name for img_name in os.listdir(img_path_ir)
            if img_name.endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tif', '.tiff'))
        ]
        self.img_names.sort()

    def __len__(self):
        return len(self.img_names)

    def names(self):
        return self.img_names

    def __getitem__(self, index):
        img_name = self.img_names[index]

        img_path_ir = os.path.join(self.img_path_ir, img_name)
        img_path_vis = os.path.join(self.img_path_vis, img_name)
        img_path_processed = os.path.join(self.img_path_processed, img_name)

        image_ir = Image.open(img_path_ir).convert('L')
        image_processed = Image.open(img_path_processed).convert('L')
        image_vis = Image.open(img_path_vis).convert('RGB')

        image_vis_ycbcr = image_vis.convert('YCbCr')
        image_vis_y, _, _ = image_vis_ycbcr.split()

        width, height = image_ir.size
        crop_w, crop_h = self.crop_size

        if width < crop_w or height < crop_h:
            raise ValueError(f"Image size {(width, height)} is smaller than crop size {self.crop_size}")

        crop_x = random.randint(0, width - crop_w)
        crop_y = random.randint(0, height - crop_h)
        crop_box = (crop_x, crop_y, crop_x + crop_w, crop_y + crop_h)

        image_ir = image_ir.crop(crop_box)
        image_processed = image_processed.crop(crop_box)
        image_vis = image_vis.crop(crop_box)
        image_vis_y = image_vis_y.crop(crop_box)

        if self.transform is not None:
            image_ir = self.transform(image_ir)
            image_processed = self.transform(image_processed)
            image_vis_rgb = self.transform(image_vis)
            image_vis_y = self.transform(image_vis_y)
        else:
            to_tensor = transforms.ToTensor()
            image_ir = to_tensor(image_ir)
            image_processed = to_tensor(image_processed)
            image_vis_rgb = to_tensor(image_vis)
            image_vis_y = to_tensor(image_vis_y)

        image_ir = image_ir[:1, :, :]
        image_processed = image_processed[:1, :, :]
        image_vis_y = image_vis_y[:1, :, :]

        return {
            "ir": image_ir,
            "processed": image_processed,
            "vis_rgb": image_vis_rgb,
            "vis_y": image_vis_y,
            "name": img_name
        }


class TrainDataset_Stage2(Dataset):
    def __init__(self, img_path_ir, img_path_vis, transform=None, crop_size=(128, 128)):
        self.img_path_ir = img_path_ir
        self.img_path_vis = img_path_vis
        self.transform = transform
        self.crop_size = crop_size

        self.img_names = [
            img_name for img_name in os.listdir(img_path_ir)
            if img_name.endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tif', '.tiff'))
        ]
        self.img_names.sort()

    def __len__(self):
        return len(self.img_names)

    def names(self):
        return self.img_names

    def __getitem__(self, index):
        img_name = self.img_names[index]

        img_path_ir = os.path.join(self.img_path_ir, img_name)
        img_path_vis = os.path.join(self.img_path_vis, img_name)

        image_ir = Image.open(img_path_ir).convert('L')
        image_vis = Image.open(img_path_vis).convert('RGB')

        image_vis_ycbcr = image_vis.convert('YCbCr')
        image_vis_y, _, _ = image_vis_ycbcr.split()

        width, height = image_ir.size
        crop_w, crop_h = self.crop_size

        if width < crop_w or height < crop_h:
            raise ValueError(f"Image size {(width, height)} is smaller than crop size {self.crop_size}")

        crop_x = random.randint(0, width - crop_w)
        crop_y = random.randint(0, height - crop_h)
        crop_box = (crop_x, crop_y, crop_x + crop_w, crop_y + crop_h)

        image_ir = image_ir.crop(crop_box)
        image_vis = image_vis.crop(crop_box)
        image_vis_y = image_vis_y.crop(crop_box)

        if self.transform is not None:
            image_ir = self.transform(image_ir)
            image_vis_rgb = self.transform(image_vis)
            image_vis_y = self.transform(image_vis_y)
        else:
            to_tensor = transforms.ToTensor()
            image_ir = to_tensor(image_ir)
            image_vis_rgb = to_tensor(image_vis)
            image_vis_y = to_tensor(image_vis_y)

        image_ir = image_ir[:1, :, :]
        image_vis_y = image_vis_y[:1, :, :]

        return {
            "ir": image_ir,
            "vis_rgb": image_vis_rgb,
            "vis_y": image_vis_y,
            "name": img_name
        }

class TestDataset_Stage2(Dataset):
    def __init__(self, img_path_vis, transform=None):
        self.img_path_vis = img_path_vis
        self.transform = transform

        self.img_names = [
            img_name for img_name in os.listdir(img_path_vis)
            if img_name.endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tif', '.tiff'))
        ]
        self.img_names.sort()

    def __len__(self):
        return len(self.img_names)

    def names(self):
        return self.img_names

    def __getitem__(self, index):
        img_name = self.img_names[index]
        img_path_vis = os.path.join(self.img_path_vis, img_name)
        image_vis = Image.open(img_path_vis).convert('RGB')

        image_vis_ycbcr = image_vis.convert('YCbCr')
        image_vis_y, y_cb, y_cr = image_vis_ycbcr.split()

        image_vis_rgb = self.transform(image_vis)
        image_vis_y = self.transform(image_vis_y)
        y_cb = self.transform(y_cb)
        y_cr = self.transform(y_cr)

        image_vis_y = image_vis_y[:1, :, :]

        return {
            "vis_rgb": image_vis_rgb,
            "vis_y": image_vis_y,
            "cb": y_cb,
            "cr": y_cr,
            "name": img_name
        }


class TrainDataset_Stage3(Dataset):
    def __init__(self, img_path_ir, img_path_vis, task_name, label_path=None):
        self.img_path_ir = img_path_ir
        self.img_path_vis = img_path_vis
        self.task_name = task_name
        self.label_path = label_path

        self.names = sorted([
            n for n in os.listdir(img_path_vis)
            if n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        ])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        base_name = os.path.splitext(name)[0]

        vis_path = os.path.join(self.img_path_vis, name)
        ir_path = os.path.join(self.img_path_ir, name)

        vis_img = Image.open(vis_path).convert("RGB")
        ir_img = Image.open(ir_path).convert("L")

        vis_rgb = TF.to_tensor(vis_img)
        ir = TF.to_tensor(ir_img)

        vis_ycbcr = vis_img.convert("YCbCr")
        y_pil, cb_pil, cr_pil = vis_ycbcr.split()

        vis_y = TF.to_tensor(y_pil)
        cb = TF.to_tensor(cb_pil)
        cr = TF.to_tensor(cr_pil)

        sample = {"ir": ir, "vis_rgb": vis_rgb, "vis_y": vis_y, "cb": cb, "cr": cr, "name": name}

        if self.task_name == "segmentation" and self.label_path is not None:
            sample["seg_label"] = self.load_seg_label(base_name)
        elif self.task_name == "detection" and self.label_path is not None:
            sample["det_targets"] = self.load_det_label(base_name)
        elif self.task_name == "saliency" and self.label_path is not None:
            sample["sal_label"] = self.load_saliency_label(base_name)
        else:
            raise NotImplementedError(f"Unknown task_name: {self.task_name}")

        return sample

    def load_seg_label(self, base_name):
        label_path = os.path.join(self.label_path, base_name + ".png")

        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Seg label not found: {label_path}")

        label = Image.open(label_path)
        label = np.array(label, dtype=np.int64)

        return torch.from_numpy(label).long()

    def load_saliency_label(self, base_name):
        npy_path = os.path.join(self.label_path, base_name + ".npy")
        png_path = os.path.join(self.label_path, base_name + ".png")

        if os.path.exists(npy_path):
            saliency = np.load(npy_path).astype(np.float32)
            saliency = torch.from_numpy(saliency).float()

            if saliency.dim() == 2:
                saliency = saliency.unsqueeze(0)

            return saliency

        if os.path.exists(png_path):
            saliency_img = Image.open(png_path).convert("L")
            saliency = TF.to_tensor(saliency_img).float()
            return saliency

        raise FileNotFoundError(
            f"saliency label not found: {npy_path} or {png_path}"
        )

    def load_det_label(self, base_name):
        label_path = os.path.join(self.label_path, base_name + ".json")

        if not os.path.exists(label_path):
            return {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.long),
            }

        with open(label_path, "r", encoding="utf-8") as f:
            ann = json.load(f)

        boxes = []
        labels = []

        for obj in ann.get("objects", []):
            boxes.append(obj["bbox"])
            labels.append(obj["label"])

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.long)

        return {"boxes": boxes, "labels": labels}

class ValDataset_Stage3(Dataset):
    def __init__(self, img_path_ir, img_path_vis, task_name, label_path=None):
        self.img_path_ir = img_path_ir
        self.img_path_vis = img_path_vis
        self.task_name = task_name
        self.label_path = label_path

        self.names = sorted([
            n for n in os.listdir(img_path_vis)
            if n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        ])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        base_name = os.path.splitext(name)[0]

        vis_path = os.path.join(self.img_path_vis, name)
        ir_path = os.path.join(self.img_path_ir, name)

        vis_img = Image.open(vis_path).convert("RGB")
        ir_img = Image.open(ir_path).convert("L")

        vis_rgb = TF.to_tensor(vis_img)
        ir = TF.to_tensor(ir_img)

        vis_ycbcr = vis_img.convert("YCbCr")
        y_pil, cb_pil, cr_pil = vis_ycbcr.split()

        vis_y = TF.to_tensor(y_pil)
        cb = TF.to_tensor(cb_pil)
        cr = TF.to_tensor(cr_pil)

        sample = {"ir": ir,
                  "vis_rgb": vis_rgb,
                  "vis_y": vis_y,
                  "cb": cb,
                  "cr": cr,
                  "name": name}

        if self.task_name == "segmentation" and self.label_path is not None:
            sample["seg_label"] = self.load_seg_label(base_name)

        elif self.task_name == "detection" and self.label_path is not None:
            _, h, w = vis_rgb.shape
            sample["det_targets"] = self.load_det_label(base_name=base_name, image_w=w, image_h=h, num_classes=6)

        elif self.task_name == "saliency" and self.label_path is not None:
            sample["sal_label"] = self.load_saliency_label(base_name)

        return sample

    def load_seg_label(self, base_name):
        label_path = os.path.join(self.label_path, base_name + ".png")

        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Val seg label not found: {label_path}")

        label = Image.open(label_path)
        label = np.array(label, dtype=np.int64)

        if label.ndim == 3:
            raise ValueError(
                f"Seg label should be class-index map [H,W], but got RGB label: {label_path}"
            )

        return torch.from_numpy(label).long()

    def load_saliency_label(self, base_name):
        npy_path = os.path.join(self.label_path, base_name + ".npy")
        png_path = os.path.join(self.label_path, base_name + ".png")

        if os.path.exists(npy_path):
            saliency = np.load(npy_path).astype(np.float32)
            saliency = torch.from_numpy(saliency).float()

            if saliency.dim() == 2:
                saliency = saliency.unsqueeze(0)

            return saliency

        if os.path.exists(png_path):
            saliency_img = Image.open(png_path).convert("L")
            saliency = TF.to_tensor(saliency_img).float()
            return saliency

        raise FileNotFoundError(
            f"Val saliency label not found: {npy_path} or {png_path}"
        )

    def load_det_label(self, base_name, image_w, image_h, num_classes=6):
        label_path = os.path.join(self.label_path, base_name + ".txt")

        if not os.path.exists(label_path):
            return {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.long),
            }

        boxes = []
        labels = []

        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                if len(parts) != 5:
                    continue

                cls, xc, yc, bw, bh = map(float, parts)
                cls = int(cls)

                if cls < 0 or cls >= num_classes:
                    continue

                x1 = (xc - bw / 2.0) * image_w
                y1 = (yc - bh / 2.0) * image_h
                x2 = (xc + bw / 2.0) * image_w
                y2 = (yc + bh / 2.0) * image_h

                x1 = max(0.0, min(x1, image_w - 1.0))
                y1 = max(0.0, min(y1, image_h - 1.0))
                x2 = max(0.0, min(x2, image_w - 1.0))
                y2 = max(0.0, min(y2, image_h - 1.0))

                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append([x1, y1, x2, y2])
                labels.append(cls)

        if len(boxes) == 0:
            return {"boxes": torch.zeros((0, 4), dtype=torch.float32),
                    "labels": torch.zeros((0,), dtype=torch.long)}

        return {"boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.long)}


def detection_collate_fn(batch):
    out = {}

    for key in batch[0].keys():
        if key in ["det_targets", "name"]:
            out[key] = [item[key] for item in batch]
        else:
            out[key] = torch.stack([item[key] for item in batch], dim=0)

    return out