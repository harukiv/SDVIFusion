import os
import argparse
from PIL import Image
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

from data.dataprocess import TestDataset_Stage2
from models.stage1.model2 import SPIN
from models.stage2.model import BaseTCF
from utils import *


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(args.save_path, exist_ok=True)

    spin = SPIN().to(device)
    tcf = BaseTCF().to(device)

    ckpt = torch.load(args.fusion_ckpt, map_location=device)

    spin.load_state_dict(ckpt["spin"], strict=True)
    tcf.load_state_dict(ckpt["tcf"], strict=True)

    spin.eval()
    tcf.eval()

    for p in spin.parameters():
        p.requires_grad = False
    for p in tcf.parameters():
        p.requires_grad = False

    print(f"[OK] Loaded merged checkpoint from: {args.merged_ckpt}")

    transform_test = transforms.Compose([transforms.ToTensor()])
    test_dataset = TestDataset_Stage2(args.test_path, transform=transform_test)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size_test, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    print(f"[OK] Test images: {len(test_dataset)}")
    print(f"[OK] Save path: {args.save_path}")

    test_iterator = tqdm(test_loader, desc="Testing BaseTCF", dynamic_ncols=True)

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

            out = tcf(vis_feat=vis_feat, pseudo_ir_feat=pseudo_ir_feat, vis_y=image_y,
                      adapter_residuals=None, return_features=False)

            fused_img = out["fused_img"]

            rgb_fused_img = ycbcr_to_rgb(fused_img, cb, cr)
            rgb_fused_img = rgb_fused_img.clamp(0, 1).cpu()

            for b in range(rgb_fused_img.shape[0]):
                save_name = names[b]
                save_path = os.path.join(args.save_path, save_name)
                save_image(rgb_fused_img[b], save_path)

    print("[Done] Testing finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument( "--test_path", type=str, default="...")
    parser.add_argument("--fusion_ckpt", type=str, default="...")
    parser.add_argument("--save_path", type=str, default="...")
    parser.add_argument("--batch_size_test", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)

    args = parser.parse_args()
    main(args)