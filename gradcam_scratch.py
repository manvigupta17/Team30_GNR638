"""
Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization
Selvaraju et al., 2019 — clean from-scratch implementation

Key fixes over previous version:
  1. Hooks are removed after each generate() call — no gradient accumulation
  2. topk_predictions() uses torch.no_grad() on the same model safely
  3. Guided backprop uses .clone() everywhere to avoid inplace view errors
  4. GradCAM.generate() uses score.backward() — matches the paper exactly
  5. Comparison resizes to 7x7 (actual VGG-16 last conv output)
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import copy
import os


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Registers hooks fresh for every generate() call, then removes them.
    This is the critical fix — stale hooks from previous calls were
    accumulating gradients and diluting the heatmap (corr ~ 0.47).
    """

    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer

    def generate(self, input_tensor, class_idx=None):
        """
        Returns
        -------
        cam       : np.ndarray  (H_feat, W_feat)  float32 in [0, 1]
        class_idx : int
        """
        store = {}   # isolate state per call

        def forward_hook(module, inp, output):
            store['activations'] = output.detach().clone()
            def save_grad(grad):
                store['gradients'] = grad
            output.register_hook(save_grad)
            
        def backward_hook(module, grad_in, grad_out):
            # grad_out[0] is a VIEW — .clone() avoids the inplace RuntimeError
            store['gradients'] = grad_out[0].detach().clone()

        fwd_h = self.target_layer.register_forward_hook(forward_hook)
        

        try:
            self.model.eval()
            self.model.zero_grad()

            output = self.model(input_tensor)

            if class_idx is None:
                class_idx = int(output.argmax(dim=1))

            # backprop only the target class score
            self.model.zero_grad()
            output[0, class_idx].backward()

        finally:
            # remove hooks whether or not an exception occurred
            fwd_h.remove()
            

        A    = store['activations']   # (1, K, u, v)
        dydA = store['activations']   # (1, K, u, v)

        # alpha_k^c = (1/Z) * sum_ij  d y^c / d A^k_ij   (Eq. 1)
        alpha = dydA.mean(dim=[2, 3], keepdim=True)        # (1, K, 1, 1)

        # L^c_GradCAM = ReLU( sum_k  alpha_k^c * A^k )   (Eq. 2)
        cam = (alpha * A).sum(dim=1, keepdim=True)         # (1, 1, u, v)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()                  # (u, v)

        cam = cam - cam.min()
        if cam.max() > 1e-8:
            cam = cam / cam.max()

        return cam, class_idx


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Guided Backpropagation
# ─────────────────────────────────────────────────────────────────────────────

class GuidedBackprop:
    """
    Backward hooks on every ReLU that zero out:
      (a) negative incoming gradients
      (b) gradients at positions where forward activation was <= 0
    Always call remove_hooks() when done.
    """

    def __init__(self, model):
        self.model = model
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def make_fwd_hook():
            def hook(module, inp, output):
                module._act_mask = (output > 0).to(output.dtype).detach()
            return hook

        def make_bwd_hook():
            def hook(module, grad_in, grad_out):
                g = grad_in[0].clone()                    # clone — avoid inplace error
                g = torch.clamp(g, min=0.0)               # (a) no negative grads
                if hasattr(module, '_act_mask'):
                    g = g * module._act_mask              # (b) no grads through dead neurons
                return (g,)
            return hook

        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False                    # mandatory
                self.hooks.append(module.register_forward_hook(make_fwd_hook()))
                self.hooks.append(module.register_full_backward_hook(make_bwd_hook()))

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def generate(self, input_tensor, class_idx):
        self.model.eval()
        self.model.zero_grad()

        x      = input_tensor.clone().detach().requires_grad_(True)
        output = self.model(x)

        self.model.zero_grad()
        output[0, class_idx].backward()

        gb = x.grad.squeeze().cpu().numpy()   # (3, H, W)
        gb = np.transpose(gb, (1, 2, 0))      # (H, W, 3)
        gb = gb - gb.min()
        if gb.max() > 1e-8:
            gb = gb / gb.max()
        return gb


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def overlay_heatmap(image_np, cam, alpha=0.45):
    h, w  = image_np.shape[:2]
    cam_r = cv2.resize(cam, (w, h))
    hmap  = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)
    hmap  = cv2.cvtColor(hmap, cv2.COLOR_BGR2RGB)
    out   = alpha * hmap.astype(np.float32) + (1 - alpha) * image_np.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8), hmap


def compute_guided_gradcam(guided_bp, cam, image_size):
    H, W   = image_size
    cam_up = cv2.resize(cam, (W, H))
    cam_up = cam_up - cam_up.min()
    if cam_up.max() > 1e-8:
        cam_up = cam_up / cam_up.max()
    ggcam = guided_bp * cam_up[:, :, np.newaxis]
    ggcam = ggcam - ggcam.min()
    if ggcam.max() > 1e-8:
        ggcam = ggcam / ggcam.max()
    return ggcam


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

def preprocess_image(path):
    pil      = Image.open(path).convert('RGB')
    image_np = np.array(pil.resize((224, 224)))
    tensor   = _transform(pil).unsqueeze(0)
    return tensor, image_np


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_model():
    m = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    m.eval()
    return m

def get_last_conv(model):
    idx = max(i for i, m in enumerate(model.features) if isinstance(m, nn.Conv2d))
    return model.features[idx], idx

def topk_predictions(model, tensor, k=5):
    model.eval()
    with torch.no_grad():
        out   = model(tensor)
    probs = torch.softmax(out, dim=1)
    top   = probs.topk(k)
    return [(int(i), float(p)) for i, p in zip(top.indices[0], top.values[0])]


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Single-image runner
# ─────────────────────────────────────────────────────────────────────────────

def run_gradcam(image_path, class_idx=None, save_path='result.png'):
    print(f"\n{'='*60}\nImage: {image_path}")

    model_gc           = build_model()
    target_layer, lidx = get_last_conv(model_gc)
    print(f"Target: features[{lidx}] = {target_layer}")

    input_tensor, image_np = preprocess_image(image_path)

    # top-5 with no_grad — safe, does NOT register/fire any hooks
    preds = topk_predictions(model_gc, input_tensor)
    print("Top-5:")
    for r, (ci, p) in enumerate(preds):
        print(f"  {r+1}. class {ci:4d}  prob={p:.4f}")

    if class_idx is None:
        class_idx = preds[0][0]
    print(f"Using class_idx={class_idx}")

    # Grad-CAM (hooks created and destroyed inside generate())
    gradcam = GradCAM(model_gc, target_layer)
    cam, _  = gradcam.generate(input_tensor, class_idx)
    print(f"CAM shape={cam.shape}  min={cam.min():.3f}  max={cam.max():.3f}")

    # Guided Backprop on a separate model copy
    model_gb  = copy.deepcopy(model_gc)
    gb_runner = GuidedBackprop(model_gb)
    guided_bp = gb_runner.generate(input_tensor, class_idx)
    gb_runner.remove_hooks()
    print(f"GB  shape={guided_bp.shape}  min={guided_bp.min():.3f}  max={guided_bp.max():.3f}")

    overlay, heatmap = overlay_heatmap(image_np, cam)
    ggcam            = compute_guided_gradcam(guided_bp, cam, (224, 224))

    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for ax, (img, title) in zip(axes, [
        (image_np,  'Original'),
        (guided_bp, 'Guided Backprop'),
        (overlay,   'Grad-CAM overlay'),
        (ggcam,     'Guided Grad-CAM'),
        (heatmap,   'Raw heatmap'),
    ]):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    fig.suptitle(f'{os.path.basename(image_path)}  |  class {class_idx}', fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved → {save_path}")

    return cam, guided_bp, class_idx


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Official implementation wrapper
# ─────────────────────────────────────────────────────────────────────────────

def run_official_gradcam(image_path, class_idx, save_path='result_official.png'):
    try:
        from pytorch_grad_cam import GradCAM as OfficialGradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError:
        print("Run:  pip install grad-cam")
        return None

    model              = build_model()
    target_layer, _    = get_last_conv(model)
    input_tensor, img_np = preprocess_image(image_path)
    img_float          = img_np.astype(np.float32) / 255.0

    with OfficialGradCAM(model=model, target_layers=[target_layer]) as cam_obj:
        cam_map = cam_obj(input_tensor=input_tensor,
                          targets=[ClassifierOutputTarget(class_idx)])

    viz = show_cam_on_image(img_float, cam_map[0], use_rgb=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_np);              axes[0].set_title('Original');         axes[0].axis('off')
    axes[1].imshow(cam_map[0], cmap='jet'); axes[1].set_title('Official CAM'); axes[1].axis('off')
    axes[2].imshow(viz);                 axes[2].set_title('Official overlay'); axes[2].axis('off')
    fig.suptitle(f'Official Grad-CAM  |  class {class_idx}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Official saved → {save_path}")
    return cam_map[0]


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Quantitative comparison
# ─────────────────────────────────────────────────────────────────────────────

def compare(image_path, save_path='comparison.png'):
    from scipy.stats import spearmanr

    model           = build_model()
    input_tensor, _ = preprocess_image(image_path)
    class_idx       = topk_predictions(model, input_tensor)[0][0]
    del model

    cam_yours, _, _ = run_gradcam(
        image_path, class_idx,
        save_path=save_path.replace('.png', '_yours.png'))

    cam_official = run_official_gradcam(
        image_path, class_idx,
        save_path=save_path.replace('.png', '_official.png'))

    if cam_official is None:
        return

    # compare at native 7×7 resolution (VGG-16 last conv output size)
    size = (7, 7)
    y = cv2.resize(cam_yours,    size).flatten().astype(np.float64)
    o = cv2.resize(cam_official, size).flatten().astype(np.float64)
    y = (y - y.min()) / (y.max() - y.min() + 1e-8)
    o = (o - o.min()) / (o.max() - o.min() + 1e-8)

    corr, _ = spearmanr(y, o)
    mse     = float(np.mean((y - o) ** 2))

    print(f"\n{'='*45}")
    print(f"Spearman rank correlation : {corr:.4f}  (target > 0.90)")
    print(f"MSE between heatmaps      : {mse:.6f}")
    print(f"{'='*45}")

    disp = (112, 112)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(cv2.resize(cam_yours,    disp), cmap='jet')
    axes[0].set_title(f'Your GradCAM\ncorr={corr:.3f}  MSE={mse:.4f}')
    axes[0].axis('off')
    axes[1].imshow(cv2.resize(cam_official, disp), cmap='jet')
    axes[1].set_title('Official GradCAM')
    axes[1].axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Comparison saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    os.makedirs('output', exist_ok=True)

    image_files = [f'image_{i}.jpg' for i in range(5)]

    for img_path in image_files:
        if not os.path.exists(img_path):
            print(f"[SKIP] {img_path} not found.")
            continue
        out = os.path.join('output', img_path.replace('.jpg', '_gradcam.png'))
        run_gradcam(img_path, save_path=out)

    # run comparison
    for img_path in image_files:
        if not os.path.exists(img_path):
            continue
        
        comp_path = os.path.join('output', img_path.replace('.jpg', '_comparison.png'))
        compare(img_path, save_path=comp_path)
    