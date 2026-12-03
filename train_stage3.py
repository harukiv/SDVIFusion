import os
import torch
import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from models.stage1.model2 import SPIN
from models.stage2.model import BaseTCF
from models.stage3.open_task_adapter import OpenTaskAdapter, SharedAdapterForEWC
from models.stage3.fisher_ewc import FisherEWC
from data.dataprocess import TrainDataset_Stage3, detection_collate_fn
from models.stage3.task_wrappers import build_task_wrapper
from utils import *


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    spin = SPIN().to(device)
    tcf = BaseTCF().to(device)
    load_stage2_full_for_stage3(spin=spin, tcf=tcf, ckpt_path=args.base_full_ckpt, device=device)

    freeze_model(spin)
    freeze_model(tcf)

    adapter_channels = tcf.get_adapter_channels()
    adapter = OpenTaskAdapter(adapter_channels=adapter_channels).to(device)

    ewc_model = SharedAdapterForEWC(adapter).to(device)
    fisher_ewc = FisherEWC(ewc_model)

    if args.adapter_ckpt is not None:
        ckpt = torch.load(args.adapter_ckpt, map_location=device)
        old_tasks = infer_tasks_from_adapter_ckpt(ckpt)
        print(f"[Adapter] Tasks found in checkpoint: {old_tasks}")

        for t in old_tasks:
            add_task_if_needed(adapter, t)

        state = ckpt["adapter"] if isinstance(ckpt, dict) and "adapter" in ckpt else ckpt
        missing, unexpected = adapter.load_state_dict(state, strict=False)

        print(f"[Adapter] Loaded previous adapter from {args.adapter_ckpt}")
        print(f"[Adapter] Missing keys: {len(missing)}")
        print(f"[Adapter] Unexpected keys: {len(unexpected)}")

        if "fisher" in ckpt:
            fisher_ewc.fisher = ckpt["fisher"]
        if "params_old" in ckpt:
            fisher_ewc.params_old = ckpt["params_old"]

    add_task_if_needed(adapter, args.task_name)
    print(f"[DTL] Current tasks: {list(adapter.ttl.task_offsets.keys())}")

    current_offset = adapter.ttl.task_offsets[args.task_name]
    current_offset.requires_grad_(True)

    ewc_params = get_trainable_params_without_duplicate(model=ewc_model, extra_param=current_offset)

    optimizer = torch.optim.Adam([
        {"params": ewc_params,"lr": args.lr,"weight_decay": args.weight_decay,},
        {"params": [current_offset], "lr": args.lr, "weight_decay": 0.0,}])

    fusion_loss_fn = BaseFusionLoss().to(device)

    task_wrapper = build_task_wrapper(args, device)
    task_model = task_wrapper.model

    train_dataset = TrainDataset_Stage3(img_path_ir=os.path.join(args.train_path, "ir"),
                                        img_path_vis=os.path.join(args.train_path, "vis"),
                                        task_name=args.task_name,
                                        label_path=args.label_path)

    collate_fn = detection_collate_fn if args.task_name == "detection" else None

    trainloader = DataLoader(train_dataset, batch_size=args.batch_size_train, shuffle=True,
                             num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)

    for epoch in range(args.start_epoch, args.epochs):
        cur_epoch = epoch + 1

        adapter.train()
        spin.eval()
        tcf.eval()
        task_model.eval()

        total_loss_sum = 0.0
        task_loss_sum = 0.0
        fusion_loss_sum = 0.0
        ewc_loss_sum = 0.0
        num_batches = 0

        train_iterator = tqdm(trainloader, desc=f"Train OpenTask [{args.task_name}] Epoch {cur_epoch}/{args.epochs}", dynamic_ncols=True)
        for i, batch in enumerate(train_iterator):
            image_ir = batch["ir"].to(device)
            image_vis = batch["vis_rgb"].to(device)
            image_y = batch["vis_y"].to(device)
            cb = batch["cb"].to(device)
            cr = batch["cr"].to(device)

            with torch.no_grad():
                spin_out = spin(image_y, image_vis)
                vis_feat = spin_out["vis_feat"]
                pseudo_ir_feat = spin_out["pseudo_ir_feat"]

            adapter_out = adapter(vis_feat=vis_feat, pseudo_ir_feat=pseudo_ir_feat, task_name=args.task_name)

            tcf_out = tcf(vis_feat=vis_feat, pseudo_ir_feat=pseudo_ir_feat, vis_y=image_y,
                          adapter_residuals=adapter_out["adapter_residuals"])
            fused_y = tcf_out["fused_img"]
            fused_rgb = ycbcr_to_rgb(fused_y, cb, cr).clamp(0, 1)

            task_loss, task_log_vars = task_wrapper.compute_loss(fused_rgb=fused_rgb, batch=batch)
            fusion_loss, fusion_loss_dict = fusion_loss_fn(fused_img=fused_y, image_ir=image_ir, image_y=image_y)
            ewc_loss = fisher_ewc.ewc_loss()
            if ewc_loss is None:
                ewc_loss = fused_y.new_tensor(0.0)

            loss = task_loss + 3 * fusion_loss + ewc_loss
            optimizer.zero_grad()
            loss.backward()

            optimizer.step()

            total_loss_sum += loss.item()
            task_loss_sum += task_loss.item()
            fusion_loss_sum += fusion_loss.item()
            ewc_loss_sum += ewc_loss.item()
            num_batches += 1

            avg_total_loss = total_loss_sum / num_batches
            avg_task_loss = task_loss_sum / num_batches
            avg_fusion_loss = fusion_loss_sum / num_batches
            avg_ewc_loss = ewc_loss_sum / num_batches

            train_iterator.set_postfix(
                avg_loss=f"{avg_total_loss:.6f}",
                avg_task=f"{avg_task_loss:.6f}",
                avg_fusion=f"{avg_fusion_loss:.6f}",
                avg_ewc=f"{avg_ewc_loss:.3e}",
            )

    fisher_ewc.estimate_fisher(dataloader=trainloader, spin=spin, tcf=tcf, adapter=adapter, task_model=task_wrapper,
                               task_loss_fn=lambda wrapper, img, batch, device: wrapper.compute_loss(
                                   fused_rgb=img, batch=batch)[0], fusion_loss_fn=fusion_loss_fn,
                               task_name=args.task_name, device=device, max_batches=args.fisher_batches,
                               use_task_loss=True)

    save_adapter(adapter=adapter, fisher_ewc=fisher_ewc, optimizer=optimizer, epoch=args.epochs, args=args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--task_name", type=str, default="...", help="segmentation, detection, saliency")
    parser.add_argument("--adapter_ckpt", type=str, default="...")

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--start_epoch", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size_train", type=int, default=2)
    parser.add_argument("--batch_size_val", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument("--low_fisher_ratio", type=float, default=0.3)
    parser.add_argument("--fisher_batches", type=int, default=50)

    parser.add_argument("--label_path", type=str, default="...")
    parser.add_argument("--val_label_path", type=str, default="...")

    parser.add_argument("--seg_num_classes", type=int, default=15)
    parser.add_argument("--segformer_root", type=str, default='...')
    parser.add_argument("--segformer_config", type=str, default='...')
    parser.add_argument("--segformer_ckpt", type=str, default='...')

    parser.add_argument("--det_num_classes", type=int, default=6)
    parser.add_argument("--yolo_metric_conf_thres", type=float, default=0.001)
    parser.add_argument("--yolo_metric_iou_thres", type=float, default=0.6)
    parser.add_argument("--yolo_vis_conf_thres", type=float, default=0.25)
    parser.add_argument("--yolo_vis_iou_thres", type=float, default=0.45)
    parser.add_argument("--yolo_root", type=str, default="...")
    parser.add_argument("--yolo_cfg", type=str, default="...")
    parser.add_argument("--yolo_ckpt", type=str, default="...")

    parser.add_argument("--det_metric_iou", type=float, default=0.5)
    parser.add_argument("--saliency_threshold", type=float, default=0.5)
    parser.add_argument("--ctdnet_root", type=str, default="...")
    parser.add_argument("--ctdnet_ckpt", type=str, default="...")

    parser.add_argument("--base_full_ckpt", type=str,default="...")
    parser.add_argument("--train_path", type=str, default="...")
    parser.add_argument("--val_path", type=str, default="...")
    parser.add_argument("--save_path", type=str, default="...")

    args = parser.parse_args()
    main(args)