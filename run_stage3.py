import os
import argparse
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from models.stage1.model2 import SPIN
from models.stage2.model import BaseTCF
from models.stage3.open_task_adapter import OpenTaskAdapter
from data.dataprocess import ValDataset_Stage3, detection_collate_fn
from models.stage3.task_wrappers import build_task_wrapper
from utils import *


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Device] {device}")

    spin = SPIN().to(device)
    tcf = BaseTCF().to(device)

    load_stage2_full_for_stage3(spin=spin, tcf=tcf, ckpt_path=args.base_full_ckpt, device=device)

    freeze_model(spin)
    freeze_model(tcf)
    spin.eval()
    tcf.eval()

    adapter_channels = tcf.get_adapter_channels()
    adapter = OpenTaskAdapter(adapter_channels=adapter_channels).to(device)

    load_adapter_for_test(adapter=adapter, adapter_ckpt=args.adapter_ckpt, task_name=args.task_name, device=device)
    freeze_model(adapter)

    task_wrapper = None
    if not args.only_save_fusion:
        task_wrapper = build_task_wrapper(args, device)
        task_wrapper.model.eval()
        task_wrapper.reset_metrics()

    test_dataset = ValDataset_Stage3(
        img_path_ir=os.path.join(args.test_path, "ir"),
        img_path_vis=os.path.join(args.test_path, "vis"),
        task_name=args.task_name,
        label_path=args.test_label_path
    )

    collate_fn = detection_collate_fn if args.task_name == "detection" else None
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)

    save_dir = os.path.join(args.save_path, f"{args.task_name}_test")
    os.makedirs(save_dir, exist_ok=True)

    test_iterator = tqdm(test_loader, desc=f"Test OpenTask [{args.task_name}]", dynamic_ncols=True)
    with torch.no_grad():
        for batch in test_iterator:
            image_vis = batch["vis_rgb"].to(device)
            image_y = batch["vis_y"].to(device)
            cb = batch["cb"].to(device)
            cr = batch["cr"].to(device)
            names = batch["name"]

            spin_out = spin(image_y, image_vis)
            vis_feat = spin_out["vis_feat"]
            pseudo_ir_feat = spin_out["pseudo_ir_feat"]

            adapter_out = adapter(vis_feat=vis_feat, pseudo_ir_feat=pseudo_ir_feat, task_name=args.task_name)
            tcf_out = tcf(vis_feat=vis_feat, pseudo_ir_feat=pseudo_ir_feat, vis_y=image_y,
                          adapter_residuals=adapter_out["adapter_residuals"])

            fused_y = tcf_out["fused_img"]
            fused_rgb = ycbcr_to_rgb(fused_y, cb, cr).clamp(0, 1)

            if args.only_save_fusion:
                save_fusion_images(fused_rgb=fused_rgb, names=names, save_dir=save_dir)
            else:
                task_wrapper.update_metric_and_save(
                    fused_rgb=fused_rgb,
                    batch=batch,
                    names=names,
                    save_dir=save_dir,
                    save_fusion=True
                )

    if args.compute_metrics and task_wrapper is not None:
        metrics = task_wrapper.compute_metrics()
        print(f"[Test][{args.task_name}] {metrics}")

    print(f"[Done] Results saved to: {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--task_name", type=str, default="...",
                        choices=["segmentation", "detection", "saliency"])

    parser.add_argument("--base_full_ckpt", type=str, default="...")
    parser.add_argument("--adapter_ckpt", type=str, default="...")

    parser.add_argument("--test_path", type=str, default="...")
    parser.add_argument("--test_label_path", type=str, default="...")
    parser.add_argument("--save_path", type=str, default="...")
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument("--only_save_fusion", action="store_true")
    parser.add_argument( "--compute_metrics", action="store_true")

    parser.add_argument("--seg_num_classes", type=int, default=15)
    parser.add_argument("--segformer_root", type=str, default="...")
    parser.add_argument("--segformer_config", type=str, default="...")
    parser.add_argument("--segformer_ckpt", type=str, default="...")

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

    args = parser.parse_args()
    main(args)