import os
import argparse
import numpy as np
import torch
import cv2
from glob import glob
from tqdm import tqdm

from segment_anything_training.build_IRSAM import build_sam_IRSAM

def get_args_parser():
    parser = argparse.ArgumentParser('IRSAM Inference', add_help=False)

    parser.add_argument("--input", type=str, required=True,
                        help="Path to the directory containing input images, or path to a single image")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to the directory where masks and edges will be output")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="The path to the SAM checkpoint to use for mask generation.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
                        help="The device to run generation on.")

    return parser.parse_args()


def inference(args):
    if not os.path.exists(args.output):
        os.makedirs(args.output, exist_ok=True)
    
    # --- Step 1: Collect input images ---
    image_paths = []
    if os.path.isdir(args.input):
        valid_extensions = {".png", ".jpg", ".jpeg"}
        for f in glob(os.path.join(args.input, "*")):
            if os.path.splitext(f)[1].lower() in valid_extensions:
                image_paths.append(f)
    elif os.path.isfile(args.input):
        image_paths.append(args.input)
    else:
        print(f"Error: Invalid input path {args.input}")
        return

    if len(image_paths) == 0:
        print("No images found to process.")
        return

    # --- Step 2: Load Network---
    print("Loading network...")
    net = build_sam_IRSAM()
    device = torch.device(args.device)
    
    print(f"Loading checkpoint from: {args.checkpoint}")
    state_dict = torch.load(args.checkpoint, map_location=device)
    net.load_state_dict(state_dict, strict=False)
    net.to(device)
    net.eval()

    # --- Step 3: Inference Loop ---
    print(f"Starting inference on {len(image_paths)} images...")
    tbar = tqdm(image_paths)
    
    with torch.no_grad():
        for image_path in tbar:
            image_name = os.path.basename(image_path)
            
            # Read image
            im = cv2.imread(image_path)
            if im is None:
                print(f"Could not read {image_name}, skipping.")
                continue
            
            original_size = im.shape[:2]
            
            # Resize image to match model input requirements (approx 1024x1024 or similar, we'll try to just feed it 512x512 as training uses)
            # Resize to [512, 512] for consistent input sizing from dataloader, although SAM handles padded inputs. We'll follow dataloader approach
            im_resized = cv2.resize(im, (512, 512))
            
            # Prepare batched input format
            dict_input = dict()
            # SAM encoder expects RGB (if originally trained to), demo.py seems to just process as read but cv2 is BGR. 
            # We'll stick to demo.py format which passes np array to tensor.
            input_image = (torch.as_tensor((im_resized).astype(dtype=np.uint8), device=device)
                           .permute(2, 0, 1).contiguous())
            dict_input['image'] = input_image
            dict_input['original_size'] = original_size
            batched_input = [dict_input]

            try:
                masks, edges = net(batched_input)
                
                # Masks shape: [B, 1, H, W]
                # Edges shape: [B, 1, H, W]
                
                pred_mask = masks[0].squeeze().cpu().numpy()
                pred_edge = edges[0].squeeze().cpu().numpy() if edges is not None else None
                
                # Apply sigmoid & threshold to mask
                pred_mask = 1 / (1 + np.exp(-pred_mask)) # sigmoid
                mask_thresh = (pred_mask > 0.5).astype(np.uint8) * 255
                
                # Resize back to original size
                mask_thresh = cv2.resize(mask_thresh, (original_size[1], original_size[0]), interpolation=cv2.INTER_NEAREST)
                
                # Save mask
                mask_save_path = os.path.join(args.output, f"mask_{image_name}")
                cv2.imwrite(mask_save_path, mask_thresh)
                
                if pred_edge is not None:
                    # Apply sigmoid & threshold to edge
                    pred_edge = 1 / (1 + np.exp(-pred_edge))
                    edge_thresh = (pred_edge > 0.5).astype(np.uint8) * 255
                    edge_thresh = cv2.resize(edge_thresh, (original_size[1], original_size[0]), interpolation=cv2.INTER_NEAREST)
                    
                    edge_save_path = os.path.join(args.output, f"edge_{image_name}")
                    cv2.imwrite(edge_save_path, edge_thresh)
                
            except Exception as e:
                print(f"Error processing {image_name}: {e}")

if __name__ == "__main__":
    args = get_args_parser()
    inference(args)
