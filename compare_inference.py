import matplotlib.pyplot as plt
import cv2
import sys

img_path = "datasets/Sirstv2_512/test_images/Misc_1.png"
gt_path = "datasets/Sirstv2_512/test_masks/Misc_1.png"
pred_path = "workdirs/real_inference/mask_Misc_1.png"
out_path = "workdirs/real_inference/comparison_Misc_1.png"

img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(img)
axes[0].set_title('Original Input')
axes[0].axis('off')

axes[1].imshow(gt, cmap='gray')
axes[1].set_title('Ground Truth')
axes[1].axis('off')

axes[2].imshow(pred, cmap='gray')
axes[2].set_title('Predicted Mask (1 Epoch)')
axes[2].axis('off')

plt.tight_layout()
plt.savefig(out_path)
print(f"Comparison saved to {out_path}")
