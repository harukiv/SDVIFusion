import os
import torch
import argparse
from tqdm import tqdm
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from models.stage1.model2 import SPIN
from models.stage2.model import BaseTCF
from data.dataprocess import TrainDataset_Stage2, save_full_model_checkpoint
from utils import *

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spin = SPIN().to(device)
    tcf = BaseTCF().to(device)

    loss_fn = BaseFusionLoss().to(device)
    optimizer = torch.optim.Adam(tcf.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.ckpt is not None and args.ckpt != "":
        args.start_epoch = load_full_model_checkpoint(
            spin=spin,
            tcf=tcf,
            optimizer=optimizer,
            ckpt_path=args.ckpt,
            device=device
        )
    else:
        load_stage1_spin(spin=spin, ckpt_path=args.stage1_spin_ckpt, device=device)
    spin.eval()
    for p in spin.parameters():
        p.requires_grad = False

    transform_train = transforms.Compose([transforms.ToTensor()])
    train_dataset = TrainDataset_Stage2(img_path_ir=os.path.join(args.train_path, "ir"),
                                        img_path_vis=os.path.join(args.train_path, "vis"),
                                        transform=transform_train)
    trainloader = DataLoader(train_dataset, batch_size=args.batch_size_train, shuffle=True,
                             num_workers=args.num_workers, pin_memory=True)

    for epoch in range(args.start_epoch, args.epochs):
        tcf.train()
        total_loss = 0.0
        total_int = 0.0
        total_grad = 0.0

        train_iterator = tqdm(trainloader, desc=f"Train BaseTCF Epoch {epoch + 1}/{args.epochs}", dynamic_ncols=True)
        for i, batch in enumerate(train_iterator):
            image_ir = batch["ir"].to(device)
            image_vis = batch["vis_rgb"].to(device)
            image_y = batch["vis_y"].to(device)

            with torch.no_grad():
                spin_out = spin(image_y, image_vis)
                vis_feat = spin_out["vis_feat"]
                pseudo_ir_feat = spin_out["pseudo_ir_feat"]

            out = tcf(vis_feat=vis_feat, pseudo_ir_feat=pseudo_ir_feat, vis_y=image_y,
                      adapter_residuals=None, return_features=False)
            fused_img = out["fused_img"]

            loss, loss_dict = loss_fn(fused_img=fused_img, image_ir=image_ir, image_y=image_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss_dict["total_loss"].item()
            total_int += loss_dict["int_loss"].item()
            total_grad += loss_dict["grad_loss"].item()

            avg_loss = total_loss / (i + 1)
            avg_int = total_int / (i + 1)
            avg_grad = total_grad / (i + 1)

            train_iterator.set_postfix(loss=f"{avg_loss:.6f}", int=f"{avg_int:.6f}", grad=f"{avg_grad:.6f}")

        save_full_model_checkpoint(spin=spin, tcf=tcf, optimizer=optimizer, epoch=epoch, args=args)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--start_epoch", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size_train", type=int, default=40)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--train_path",type=str,default="...")
    parser.add_argument("--stage1_spin_ckpt",type=str,default="...")
    parser.add_argument("--save_path",type=str,default="...")

    args = parser.parse_args()
    main(args)