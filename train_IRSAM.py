# Copyright by HQ-SAM team, modified for IRSAM
# All rights reserved.

import os
import argparse
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm

from segment_anything_training.build_IRSAM import build_sam_IRSAM
from utils.dataloader import get_im_gt_name_dict, create_dataloaders, RandomHFlip, Resize, LargeScaleJitter, RandomCrop
from utils.loss_mask import DICE_loss

def get_args_parser():
    parser = argparse.ArgumentParser('IRSAM Training', add_help=False)

    parser.add_argument("--output", type=str, required=True,
                        help="Path to the directory where masks and checkpoints will be output")
    parser.add_argument("--model_type", type=str, default="vit_l",
                        help="The type of model to load, in ['vit_h', 'vit_l', 'vit_b']")
    parser.add_argument("--checkpoint", type=str, required=False, default="",
                        help="The path to the SAM checkpoint to use for mask generation.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
                        help="The device to run generation on.")

    parser.add_argument('--learning_rate', default=1e-4, type=float)
    parser.add_argument('--start_epoch', default=0, type=int)
    parser.add_argument('--lr_drop_epoch', default=10, type=int)
    parser.add_argument('--max_epoch_num', default=100.0, type=float)
    parser.add_argument('--dataloader_size', default=[512, 512], type=list)
    parser.add_argument('--batch_size_train', default=4, type=int)
    parser.add_argument('--model_save_fre', default=10, type=int)

    return parser.parse_args()


def train(train_datasets, args):
    if not os.path.exists(args.output):
        os.makedirs(args.output, exist_ok=True)
        
    log_file_path = os.path.join(args.output, "train_log.txt")
    with open(log_file_path, "w") as f:
        f.write("IRSAM Training Log\n")
        f.write("==================\n")
    
    def log_print(msg):
        print(msg)
        with open(log_file_path, "a") as f:
            f.write(msg + "\n")
    
    # --- Step 1: Train dataset ---
    log_print("--- create training dataloader ---")
    train_im_gt_list = get_im_gt_name_dict(train_datasets, flag="train")
    train_dataloaders, train_datasets_obj = create_dataloaders(train_im_gt_list,
                                                            my_transforms=[
                                                                RandomHFlip(),
                                                                LargeScaleJitter()
                                                            ],
                                                            batch_size=args.batch_size_train,
                                                            training=True)
    log_print("Training dataloader created")

    # --- Step 2: Load Network---
    net = build_sam_IRSAM(checkpoint=args.checkpoint if args.checkpoint else None)
    
    device = torch.device(args.device)
    net.to(device)

    # Freeze encoder and prompt encoder (as done initially in HQ-SAM and SAM adaptions)
    for param in net.image_encoder.parameters():
        param.requires_grad = False
    for param in net.prompt_encoder.parameters():
        param.requires_grad = False
    for param in net.mask_decoder.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, net.parameters()), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_drop_epoch, gamma=0.1)

    # --- Step 3: Train Loop ---
    bce_loss_fn = torch.nn.BCEWithLogitsLoss()

    for epoch in range(args.start_epoch, int(args.max_epoch_num)):
        net.train()
        train_loss = 0.0
        train_loss_mask = 0.0
        train_loss_edge = 0.0
        
        tbar = tqdm(train_dataloaders, desc=f"Epoch {epoch}/{args.max_epoch_num}")
        for i, data in enumerate(tbar):
            inputs, labels, edges = data['image'], data['label'], data['edge']
            inputs = inputs.to(device)
            labels = labels.to(device)
            edges = edges.to(device)

            imgs = inputs.permute(0, 2, 3, 1).cpu().numpy()

            batched_input = []
            for b_i in range(len(imgs)):
                dict_input = dict()
                input_image = (torch.as_tensor((imgs[b_i]).astype(dtype=np.uint8), device=device)
                               .permute(2, 0, 1).contiguous())
                dict_input['image'] = input_image
                dict_input['original_size'] = imgs[b_i].shape[:2]
                batched_input.append(dict_input)
                
            optimizer.zero_grad()

            try:
                # Forward pass (simulating demo.py logic)
                masks, pred_edges = net(batched_input)
                
                loss_dice_batch = 0
                loss_bce_batch = 0
                
                # loss computation
                for b_i in range(len(masks)):
                    pred_mask = masks[b_i].unsqueeze(0)
                    pred_edge = pred_edges[b_i].unsqueeze(0) if pred_edges is not None else None
                    
                    gt_mask = labels[b_i].unsqueeze(0)
                    gt_edge = edges[b_i].unsqueeze(0) / 255.0 # normalize edge

                    # resize truth to mask size
                    gt_mask = F.interpolate(gt_mask, size=pred_mask.shape[-2:], mode="bilinear", align_corners=False)
                    gt_edge = F.interpolate(gt_edge, size=pred_mask.shape[-2:], mode="bilinear", align_corners=False)
                    
                    l_dice, _ = DICE_loss(pred_mask, gt_mask)
                    loss_dice_batch += l_dice
                    
                    if pred_edge is not None:
                        l_bce = bce_loss_fn(pred_edge, gt_edge)
                        loss_bce_batch += l_bce
                
                loss_dice_batch = loss_dice_batch / len(masks)
                loss_bce_batch = loss_bce_batch / len(masks)
                
                # Equation 12: L = L_dice + lambda * L_BCE (lambda = 10 empirically)
                loss = loss_dice_batch + 10 * loss_bce_batch
                
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                train_loss_mask += loss_dice_batch.item()
                train_loss_edge += loss_bce_batch.item()

                tbar.set_postfix({'Loss': '{:.4f}'.format(loss.item()), 
                                  'Dice': '{:.4f}'.format(loss_dice_batch.item()),
                                  'BCE': '{:.4f}'.format(loss_bce_batch.item())})

            except Exception as e:
                log_print(f"Error during training step: {e}")
                
        scheduler.step()
        
        epoch_loss = train_loss / len(train_dataloaders)
        log_print(f"Epoch {epoch} finished. Average Loss: {epoch_loss:.4f}")

        if (epoch + 1) % args.model_save_fre == 0 or epoch == int(args.max_epoch_num) - 1:
            save_path = os.path.join(args.output, f"irsam_epoch_{epoch}.pth")
            torch.save(net.state_dict(), save_path)
            log_print(f"Model saved to {save_path}")

if __name__ == "__main__":
    dataset_train_nuaa = {"name": "Sirstv2_512",
                        "im_dir": "datasets/Sirstv2_512/train_images",
                        "gt_dir": "datasets/Sirstv2_512/train_masks",
                        "im_ext": ".png",
                        "gt_ext": ".png"}
    
    dataset_train_NUDT = {"name": "NUDT",
                        "im_dir": "datasets/NUDT-SIRST00/train_images",
                        "gt_dir": "datasets/NUDT-SIRST00/train_masks",
                        "im_ext": ".png",
                        "gt_ext": ".png"}

    dataset_train_IRSTD = {"name": "IRSTD",
                         "im_dir": "datasets/IRSTD-1k/train_images",
                         "gt_dir": "datasets/IRSTD-1k/train_masks",
                         "im_ext": ".png",
                         "gt_ext": ".png"}

    train_datasets = [dataset_train_nuaa, dataset_train_NUDT, dataset_train_IRSTD]

    args = get_args_parser()
    train(train_datasets, args)
