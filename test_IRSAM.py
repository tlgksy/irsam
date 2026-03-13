# Copyright by HQ-SAM team, modified for IRSAM
# All rights reserved.

import os
import argparse
import numpy as np
import torch
from tqdm import tqdm

from segment_anything_training.build_IRSAM import build_sam_IRSAM
from utils.dataloader import get_im_gt_name_dict, create_dataloaders, Resize
from utils.metrics import SigmoidMetric, SamplewiseSigmoidMetric
from utils.metric import PD_FA, ROCMetric

def get_args_parser():
    parser = argparse.ArgumentParser('IRSAM Testing', add_help=False)

    parser.add_argument("--output", type=str, required=False, default="workdirs/test_output",
                        help="Path to the directory where results will be output")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="The path to the SAM checkpoint to use for evaluation.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
                        help="The device to run evaluation on.")
    parser.add_argument('--dataloader_size', default=[512, 512], type=list)
    parser.add_argument('--batch_size_valid', default=1, type=int)

    return parser.parse_args()


def test(test_datasets, args):
    if not os.path.exists(args.output):
        os.makedirs(args.output, exist_ok=True)
    
    # --- Step 1: Valid dataset ---
    print("--- create test dataloader ---")
    valid_im_gt_list = get_im_gt_name_dict(test_datasets, flag="valid")
    valid_dataloaders, valid_datasets = create_dataloaders(valid_im_gt_list,
                                                            my_transforms=[
                                                                Resize(args.dataloader_size)
                                                            ],
                                                            batch_size=args.batch_size_valid,
                                                            training=False)
    print(len(valid_dataloaders), " test dataloaders created")

    # --- Step 2: Load Network---
    net = build_sam_IRSAM()
    device = torch.device(args.device)
    
    print(f"Loading checkpoint from: {args.checkpoint}")
    state_dict = torch.load(args.checkpoint, map_location=device)
    net.load_state_dict(state_dict, strict=False)
    net.to(device)

    # --- Step 3: Evaluate ---
    evaluate(net, valid_dataloaders, device)

def evaluate(net, valid_dataloaders, device):
    net.eval()
    metric = dict()

    IoU_metric = SigmoidMetric()
    nIoU_metric = SamplewiseSigmoidMetric(1, score_thresh=0.5)
    Pd_Fa = PD_FA(1, 10)

    for k in range(len(valid_dataloaders)):
        IoU_metric.reset()
        nIoU_metric.reset()
        Pd_Fa.reset()
        
        valid_dataloader = valid_dataloaders[k]
        print(f"--- Evaluating Dataset {k} ---")
        
        tbar = tqdm(valid_dataloader)
        
        with torch.no_grad():
            for data_val in tbar:
                imidx_val, inputs_val, labels_val, shapes_val, labels_ori = data_val['imidx'], data_val['image'], data_val['label'], data_val['shape'], data_val['ori_label']

                inputs_val = inputs_val.to(device)
                labels_ori = labels_ori.to(device)

                imgs = inputs_val.permute(0, 2, 3, 1).cpu().numpy()

                batched_input = []
                for b_i in range(len(imgs)):
                    dict_input = dict()
                    input_image = (torch.as_tensor((imgs[b_i]).astype(dtype=np.uint8), device=device)
                                   .permute(2, 0, 1).contiguous())
                    dict_input['image'] = input_image
                    dict_input['original_size'] = imgs[b_i].shape[:2]
                    batched_input.append(dict_input)

                try:
                    masks, edges = net(batched_input)
                except Exception as e:
                    print(f"Error during eval inference: {e}")
                    continue

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                # masks are Bx1xHxW, labels_ori are BxHxW or Bx1xHxW depending on dataloader
                # The dataloader gives ori_label in its Bx1xHxW format
                pred_mask = masks.cpu()
                gt_mask = (labels_ori / 255.).cpu().detach()
                
                # Match shapes robustly
                # masks shape is [1, 1, H, W] usually from SAM, labels_ori is [1, H, W] from dataloader, sometimes [1, 1, H, W]
                if pred_mask.dim() == 4 and pred_mask.shape[1] == 1:
                    pred_mask = pred_mask.squeeze(1)
                if gt_mask.dim() == 4 and gt_mask.shape[1] == 1:
                    gt_mask = gt_mask.squeeze(1)

                if pred_mask.shape != gt_mask.shape:
                    # try to interpolate if there's still a shape mismatch
                    pred_mask = torch.nn.functional.interpolate(pred_mask.unsqueeze(1), size=gt_mask.shape[-2:], mode='bilinear', align_corners=False).squeeze(1)
                
                IoU_metric.update(pred_mask, gt_mask)
                nIoU_metric.update(pred_mask, gt_mask)
                Pd_Fa.update(pred_mask, gt_mask)

                FA, PD = Pd_Fa.get(len(valid_dataloader))
                _, IoU = IoU_metric.get()
                _, nIoU = nIoU_metric.get()

                tbar.set_description('IoU:%.4f, nIoU:%.4f, PD:%.6lf, FA:%.6lf'
                                     % (IoU, nIoU, PD[0], FA[0]))
                
        metric['iou'] = IoU
        metric['niou'] = nIoU
        metric['pd'] = PD[0]
        metric['fa'] = FA[0]
        
        print(f"Dataset {k} Results -> IoU: {IoU:.4f}, nIoU: {nIoU:.4f}, Pd: {PD[0]:.6f}, Fa: {FA[0]:.6f}")

    return metric


if __name__ == "__main__":
    dataset_val_nuaa = {"name": "Sirstv2_512",
                        "im_dir": "datasets/Sirstv2_512/test_images",
                        "gt_dir": "datasets/Sirstv2_512/test_masks",
                        "im_ext": ".png",
                        "gt_ext": ".png"}
    
    dataset_val_NUDT = {"name": "NUDT",
                        "im_dir": "datasets/NUDT-SIRST00/test_images",
                        "gt_dir": "datasets/NUDT-SIRST00/test_masks",
                        "im_ext": ".png",
                        "gt_ext": ".png"}

    dataset_val_IRSTD = {"name": "IRSTD",
                         "im_dir": "datasets/IRSTD-1k/test_images",
                         "gt_dir": "datasets/IRSTD-1k/test_masks",
                         "im_ext": ".png",
                         "gt_ext": ".png"}

    test_datasets = [dataset_val_nuaa, dataset_val_NUDT, dataset_val_IRSTD]

    args = get_args_parser()
    test(test_datasets, args)
