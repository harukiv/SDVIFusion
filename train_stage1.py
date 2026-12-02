import os
import torch
import argparse
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from models.stage1.model2 import SGPR
from data.dataprocess import TrainDataset_Stage1
from utils import Total_Loss, save_stage1_checkpoints

def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SGPR().to(device)
    loss_fn = Total_Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    transform_train = transforms.Compose([transforms.ToTensor()])
    train_dataset = TrainDataset_Stage1(img_path_ir=os.path.join(args.train_path, 'ir'),
                                       img_path_vis=os.path.join(args.train_path, 'vis'),
                                       transform=transform_train)
    trainloader = DataLoader(train_dataset, batch_size=args.batch_size_train, shuffle=True, num_workers=0)
    start_epoch = args.start_epoch

    if args.checkpoint_path is not None:
        ckpt = torch.load(args.checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_train_loss = 0
        epoch_iterator = tqdm(trainloader, desc=f'Train Epoch {epoch + 1}/{args.epochs}', dynamic_ncols=True)

        for i, batch in enumerate(epoch_iterator):
            image_ir = batch['ir'].to(device)
            image_vis = batch['vis_rgb'].to(device)
            image_y = batch['vis_y'].to(device)
            optimizer.zero_grad()
            outputs = model(image_y, image_vis)
            p_ir = outputs['pseudo_ir_img']
            loss = loss_fn(p_ir, image_ir, image_y)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            avg_train_loss = total_train_loss / (i+1)
            epoch_iterator.set_postfix(
                loss=f"{avg_train_loss:.6f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}"
            )

        save_stage1_checkpoints(model, optimizer, epoch, args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--start_epoch', type=int, default=0)
    parser.add_argument('--checkpoint_path', type=str, default=None)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--gamma', type=float, default=0.5)
    parser.add_argument('--milestones', type=int, nargs='+', default=[30, 80])
    parser.add_argument('--batch_size_train', type=int, default=40)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--train_path', type=str, default='...')
    parser.add_argument('--save_path', type=str, default='...')
    args = parser.parse_args()

    main(args)