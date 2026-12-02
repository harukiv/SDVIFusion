import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

class Sobelxy(nn.Module):
    def __init__(self):
        super(Sobelxy, self).__init__()
        kernelx = [[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]]
        kernely = [[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]]
        kernelx = torch.FloatTensor(kernelx).unsqueeze(0).unsqueeze(0)
        kernely = torch.FloatTensor(kernely).unsqueeze(0).unsqueeze(0)
        self.weightx = nn.Parameter(data=kernelx, requires_grad=False)
        self.weighty = nn.Parameter(data=kernely, requires_grad=False)

    def forward(self, x):
        sobelx = F.conv2d(x, self.weightx, padding=1)
        sobely = F.conv2d(x, self.weighty, padding=1)
        return torch.abs(sobelx) + torch.abs(sobely)

def gradient_loss(img1, img2):
    sobelconv = Sobelxy().requires_grad_(False)
    sobelconv.to(img1.device)
    img1_grad = sobelconv(img1)
    img2_grad = sobelconv(img2)
    loss_grad = F.l1_loss(img1_grad, img2_grad)
    return loss_grad

class TVLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        dh = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
        dw = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
        return dh + dw

class Total_Loss(nn.Module):
    def __init__(self):
        super(Total_Loss, self).__init__()
        self.l1_loss = nn.L1Loss()
        self.tvloss = TVLoss()

    def forward(self, p_ir, ir, vis):
        l1_loss = self.l1_loss(p_ir, ir)
        grad_loss = gradient_loss(p_ir, vis)
        tv_loss = self.tvloss(p_ir)
        total_loss = l1_loss + grad_loss + tv_loss
        return total_loss


class BaseFusionLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def fusion_gradient_loss(self, fusion_img, img1, img2):
        sobelconv = Sobelxy().requires_grad_(False)
        sobelconv.to(fusion_img.device)
        img1_grad = sobelconv(img1)
        img2_grad = sobelconv(img2)
        fusion_grad = sobelconv(fusion_img)
        loss_grad = F.l1_loss(fusion_grad, torch.maximum(img1_grad, img2_grad))
        return loss_grad

    def forward(self, fused_img, image_ir, image_y):
        grad_loss = self.fusion_gradient_loss(fused_img, image_ir, image_y)
        int_loss = F.l1_loss(fused_img, torch.max(image_ir, image_y))
        loss_total = int_loss + grad_loss

        return loss_total, {"int_loss": int_loss, "grad_loss": grad_loss, "total_loss": loss_total}


def save_stage1_checkpoints(model, optimizer, epoch, args):
    ckpt_dir = os.path.join(args.save_path, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    full_ckpt = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr": optimizer.param_groups[0]["lr"],
    }
    torch.save(full_ckpt, os.path.join(ckpt_dir, f"stage1_full_epoch_{epoch + 1}.pth"))
    torch.save(full_ckpt, os.path.join(ckpt_dir, "stage1_full_latest.pth"))

    spin_ckpt = {
        "epoch": epoch,
        "spin": model.spin.state_dict(),
        "lr": optimizer.param_groups[0]["lr"],
    }
    torch.save(spin_ckpt, os.path.join(ckpt_dir, f"stage1_spin_epoch_{epoch + 1}.pth"))
    torch.save(spin_ckpt, os.path.join(ckpt_dir, "stage1_spin_latest.pth"))

    print(f"Saved checkpoints to: {ckpt_dir}")

def load_stage2_full_for_stage3(spin, tcf, ckpt_path, device):
    if ckpt_path is None or ckpt_path == "":
        raise ValueError("[Stage3] base_full_ckpt is empty.")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"[Stage3] Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)

    if "spin" not in ckpt:
        raise KeyError("[Stage3] No SPIN weights found in checkpoint.")
    if "tcf" not in ckpt:
        raise KeyError("[Stage3] No TCF weights found in checkpoint.")

    spin.load_state_dict(ckpt["spin"], strict=True)
    tcf.load_state_dict(ckpt["tcf"], strict=True)

    print(f"[Stage3] Loaded SPIN and BaseTCF from: {ckpt_path}")


def load_stage1_spin(spin, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)

    if "spin" in ckpt:
        spin.load_state_dict(ckpt["spin"], strict=True)
        print(f"Loaded SPIN from spin checkpoint: {ckpt_path}")

    elif "model" in ckpt:
        spin_state = {}
        for k, v in ckpt["model"].items():
            if k.startswith("spin."):
                new_k = k.replace("spin.", "", 1)
                spin_state[new_k] = v

        spin.load_state_dict(spin_state, strict=True)
        print(f"Loaded SPIN from full SGPR checkpoint: {ckpt_path}")

    else:
        spin.load_state_dict(ckpt, strict=True)
        print(f"Loaded raw SPIN state dict: {ckpt_path}")

def load_stage2_tcf(tcf, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    tcf.load_state_dict(ckpt["tcf"], strict=True)
    print(f"Loaded BaseTCF from {ckpt_path}")

def ycbcr_to_rgb(y, cb, cr):
    cb_shift = cb - 0.5
    cr_shift = cr - 0.5

    r = y + 1.402 * cr_shift
    g = y - 0.344136 * cb_shift - 0.714136 * cr_shift
    b = y + 1.772 * cb_shift

    rgb = torch.cat([r, g, b], dim=1)
    rgb = rgb.clamp(0.0, 1.0)

    return rgb


def save_base_tcf_checkpoint(tcf, optimizer, epoch, args):
    ckpt_dir = os.path.join(args.save_path, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    ckpt = {
        "epoch": epoch,
        "tcf": tcf.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr": optimizer.param_groups[0]["lr"],
        "adapter_channels": tcf.get_adapter_channels(),
    }

    torch.save(ckpt, os.path.join(ckpt_dir, f"base_tcf_epoch_{epoch + 1}.pth"))
    torch.save(ckpt, os.path.join(ckpt_dir, "base_tcf_latest.pth"))

    print(f"Saved BaseTCF checkpoint to: {ckpt_dir}")

def save_full_model_checkpoint(spin, tcf, optimizer, epoch, args):
    ckpt_dir = os.path.join(args.save_path, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    ckpt = {
        "epoch": epoch,
        "spin": spin.state_dict(),
        "tcf": tcf.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr": optimizer.param_groups[0]["lr"],
        "adapter_channels": tcf.get_adapter_channels(),
        "args": vars(args),
    }

    save_path_epoch = os.path.join(ckpt_dir, f"full_model_epoch_{epoch + 1}.pth")
    save_path_latest = os.path.join(ckpt_dir, "full_model_latest.pth")

    torch.save(ckpt, save_path_epoch)
    torch.save(ckpt, save_path_latest)

    print(f"Saved full model checkpoint to: {save_path_epoch}")
    print(f"Saved latest full model checkpoint to: {save_path_latest}")


def load_full_model_checkpoint(spin, tcf, optimizer, ckpt_path, device):
    if ckpt_path is None or ckpt_path == "":
        print("[Resume] No checkpoint provided.")
        return 0

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"[Resume] Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)

    if "spin" in ckpt:
        spin.load_state_dict(ckpt["spin"], strict=True)
        print("[Resume] Loaded SPIN weights.")
    else:
        print("[Resume] No SPIN weights found in checkpoint.")

    if "tcf" in ckpt:
        tcf.load_state_dict(ckpt["tcf"], strict=True)
        print("[Resume] Loaded BaseTCF weights.")
    else:
        raise KeyError("[Resume] No TCF weights found in checkpoint.")

    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        print("[Resume] Loaded optimizer state.")

    start_epoch = ckpt["epoch"] + 1 if "epoch" in ckpt else 0

    print(f"[Resume] Loaded checkpoint from: {ckpt_path}")
    print(f"[Resume] Start epoch: {start_epoch}")

    return start_epoch


def save_adapter(adapter, fisher_ewc, optimizer, epoch, args):
    ckpt_dir = os.path.join(args.save_path, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    if hasattr(adapter, "ttl") and hasattr(adapter.ttl, "task_offsets"):
        trained_tasks = list(adapter.ttl.task_offsets.keys())
    else:
        trained_tasks = [args.task_name]

    ckpt = {
        "epoch": epoch,
        "adapter": adapter.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "task_name": args.task_name,
        "trained_tasks": trained_tasks,
        "fisher": fisher_ewc.fisher,
        "params_old": fisher_ewc.params_old,
    }

    latest_path = os.path.join(ckpt_dir, f"adapter_{args.task_name}_latest.pth")
    epoch_path = os.path.join(ckpt_dir, f"adapter_{args.task_name}_epoch_{epoch}.pth")

    torch.save(ckpt, latest_path)
    torch.save(ckpt, epoch_path)

    print(f"[Stage3] Saved latest adapter: {latest_path}")
    print(f"[Stage3] Saved epoch adapter: {epoch_path}")

def freeze_model(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False


def add_task_if_needed(adapter, task_name):
    if hasattr(adapter, "ttl") and hasattr(adapter.ttl, "task_offsets"):
        if task_name in adapter.ttl.task_offsets:
            print(f"[TTL] Task already exists: {task_name}")
        else:
            adapter.add_task(task_name)
    else:
        adapter.add_task(task_name)


def get_trainable_params_without_duplicate(model, extra_param):
    extra_id = id(extra_param)
    params = []

    for p in model.parameters():
        if p.requires_grad and id(p) != extra_id:
            params.append(p)

    return params

def infer_tasks_from_adapter_ckpt(ckpt):
    if isinstance(ckpt, dict) and "trained_tasks" in ckpt:
        return list(ckpt["trained_tasks"])

    if isinstance(ckpt, dict) and "adapter" in ckpt:
        state = ckpt["adapter"]
    else:
        state = ckpt

    tasks = []
    for k in state.keys():
        if "ttl.task_offsets." in k:
            task = k.split("ttl.task_offsets.", 1)[1].split(".", 1)[0]
            if task not in tasks:
                tasks.append(task)

    return tasks


def add_task_if_needed(adapter, task_name):
    if hasattr(adapter, "ttl") and hasattr(adapter.ttl, "task_offsets"):
        if task_name in adapter.ttl.task_offsets:
            print(f"[TTL] Task already exists: {task_name}")
        else:
            adapter.add_task(task_name)
    else:
        adapter.add_task(task_name)


def load_adapter_for_test(adapter, adapter_ckpt, task_name, device):
    ckpt = torch.load(adapter_ckpt, map_location=device)

    old_tasks = infer_tasks_from_adapter_ckpt(ckpt)
    print(f"[Adapter] Tasks found in checkpoint: {old_tasks}")

    for t in old_tasks:
        add_task_if_needed(adapter, t)

    add_task_if_needed(adapter, task_name)

    state = ckpt["adapter"] if isinstance(ckpt, dict) and "adapter" in ckpt else ckpt
    missing, unexpected = adapter.load_state_dict(state, strict=False)

    print(f"[Adapter] Loaded from: {adapter_ckpt}")
    print(f"[Adapter] Missing keys: {len(missing)}")
    print(f"[Adapter] Unexpected keys: {len(unexpected)}")
    print(f"[Adapter] Current tasks: {list(adapter.ttl.task_offsets.keys())}")

def save_fusion_images(fused_rgb, names, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    if isinstance(names, str):
        names = [names]

    for b in range(fused_rgb.size(0)):
        name = os.path.basename(names[b])
        name = os.path.splitext(name)[0] + ".png"
        save_path = os.path.join(save_dir, name)
        save_image(fused_rgb[b].detach().cpu(), save_path)