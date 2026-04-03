
import numpy as np
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from gradcam_scratch import run_gradcam, preprocess_image
from gradcam_official import run_official_gradcam
import cv2

def compare(image_path):
    print("=== Running YOUR implementation ===")
    cam_yours, _, pred_class = run_gradcam(
        image_path,
        save_path=f'yours_{image_path}.png'
    )

    print("\n=== Running OFFICIAL implementation ===")
    cam_official = run_official_gradcam(
        image_path,
        class_idx=pred_class,
        save_path=f'official_{image_path}.png'
    )

    # Resize both to same size for comparison
    cam_yours_r   = cv2.resize(cam_yours,   (14, 14))
    cam_official_r = cv2.resize(cam_official, (14, 14))

    # Flatten
    y = cam_yours_r.flatten()
    o = cam_official_r.flatten()

    # Normalize
    y = (y - y.min()) / (y.max() - y.min() + 1e-8)
    o = (o - o.min()) / (o.max() - o.min() + 1e-8)

    corr, _ = spearmanr(y, o)
    mse = np.mean((y - o) ** 2)

    print(f"\n=== Comparison Metrics ===")
    print(f"Spearman rank correlation: {corr:.4f}  (paper uses this metric, target >0.9)")
    print(f"MSE between heatmaps:      {mse:.4f}  (lower is better)")

    # Side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(cam_yours_r, cmap='jet'); axes[0].set_title(f'Your GradCAM\nCorr={corr:.3f}')
    axes[1].imshow(cam_official_r, cmap='jet'); axes[1].set_title('Official GradCAM')
    plt.tight_layout()
    plt.savefig(f'comparison_{image_path}.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    image_list = [f"image_{i}.jpg" for i in range(5)]

    for img in image_list:
        print(f"\n===== Comparing {img} =====")
        compare(img)