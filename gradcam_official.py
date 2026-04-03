from pytorch_grad_cam import GradCAM as OfficialGradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torchvision.models as models
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

def run_official_gradcam(image_path, class_idx=None, save_path='results_official.png'):
    model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    model.eval()

    target_layers = [model.features[28]]

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB').resize((224, 224))
    image_np = np.array(image) / 255.0
    input_tensor = transform(Image.open(image_path).convert('RGB')).unsqueeze(0)

    targets = [ClassifierOutputTarget(class_idx)] if class_idx else None

    with OfficialGradCAM(model=model, target_layers=target_layers) as cam:
        cam_map = cam(input_tensor=input_tensor, targets=targets)
        visualization = show_cam_on_image(image_np.astype(np.float32), cam_map[0], use_rgb=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(np.array(image)); axes[0].set_title('Original'); axes[0].axis('off')
    axes[1].imshow(cam_map[0], cmap='jet'); axes[1].set_title('Official CAM'); axes[1].axis('off')
    axes[2].imshow(visualization); axes[2].set_title('Overlay'); axes[2].axis('off')
    plt.suptitle('Official Grad-CAM (pytorch-grad-cam)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return cam_map[0]