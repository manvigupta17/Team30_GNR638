# Grad-CAM: Visual Explanations from Deep Networks

A from-scratch PyTorch implementation of **Gradient-weighted Class Activation Mapping (Grad-CAM)** and **Guided Grad-CAM**, based on the paper:

> Selvaraju et al., *"Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"*, IJCV 2019. [[Paper]](https://arxiv.org/abs/1610.02391)

Results are benchmarked against the official [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam) library.

---

## Demo Output

| Image | Description | Corr (ρ) | MSE |
|-------|------------|----------|-----|
| Image 1 | Shiba Inu (class 227) | 0.599 | 0.0355 |
| Image 2 | Kitten (class 259) | 0.342 | 0.0709 |
| Image 3 | Cat + Golden Retriever (class 207) | 0.288 | 0.0829 |
| Image 4 | Cat + Aussie Shepherd (class 232) | 0.078 | 0.0585 |

![Grad-CAM pipeline on image 1: original, guided backprop, Grad-CAM overlay, Guided Grad-CAM, raw heatmap](output/image_1_gradcam.png)

> All visual outputs, including side-by-side comparisons with the official library, are in the [`output/`](output/) folder.

---

## Project Structure

```
├── gradcam_scratch.py        # From-scratch implementation (Grad-CAM + Guided Grad-CAM)
├── gradcam_official.py       # Wrapper for pytorch-grad-cam official library
├── image_1.jpg               # Test image 1 — Shiba Inu
├── image_2.jpg               # Test image 2 — Kitten
├── image_3.jpg               # Test image 3 — Cat + Golden Retriever
├── image_4.jpg               # Test image 4 — Cat + Aussie Shepherd
├── gradcam_report.tex        # Full LaTeX report
├── gradcam_report.pdf        # Compiled report PDF
└── README.md
```

---

## What's Implemented

### 1. Grad-CAM
Computes a coarse class-discriminative heatmap using gradients flowing into the last convolutional layer.

**Algorithm:**
1. Forward pass → capture feature maps $A^k$ at the target layer
2. Backpropagate target class score $y^c$ → capture gradients $\partial y^c / \partial A^k$
3. Compute neuron importance weights via global average pooling:
$$\alpha^c_k = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A^k_{ij}}$$
4. Weighted combination + ReLU:
$$L^c_{\text{Grad-CAM}} = \text{ReLU}\left(\sum_k \alpha^c_k A^k\right)$$

### 2. Guided Backpropagation
Modifies the ReLU backward pass to pass gradients only where both the input activation and incoming gradient are positive, producing high-resolution fine-grained visualisations.

### 3. Guided Grad-CAM
Fuses Grad-CAM (class-discriminative) with Guided Backpropagation (high-resolution) via element-wise multiplication after upsampling.

---

## Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/gradcam-scratch.git
cd gradcam-scratch

# Install dependencies
pip install torch torchvision
pip install numpy opencv-python matplotlib Pillow scipy

# For comparison with official library (optional)
pip install grad-cam
```

**Requirements:**
- Python >= 3.8
- PyTorch >= 1.10
- torchvision >= 0.11
- numpy
- opencv-python
- matplotlib
- Pillow
- scipy
- grad-cam *(optional, for comparison only)*

---

## Usage

### Run Grad-CAM on a single image
```python
from gradcam_scratch import run_gradcam

# Uses top-1 predicted class automatically
run_gradcam('image_1.jpg', save_path='output.png')

# Or specify a class index manually
run_gradcam('image_1.jpg', class_idx=227, save_path='output.png')
```

### Compare scratch vs official implementation
```python
from gradcam_scratch import compare

compare('image_1.jpg', save_path='comparison.png')
# Prints Spearman correlation and MSE, saves side-by-side comparison
```

### Run on all images in a folder
```python
import os
from gradcam_scratch import compare

for fname in os.listdir('my_images'):
    if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
        compare(os.path.join('my_images', fname),
                save_path=fname.replace('.jpg', '_comparison.png'))
```

### Run the official implementation standalone
```python
from gradcam_official import run_official_gradcam

run_official_gradcam('image_1.jpg', class_idx=227, save_path='official_output.png')
```

---

## Output Files

Each run produces the following outputs:

| File | Description |
|------|-------------|
| `*_gradcam.png` | 5-panel: Original, Guided Backprop, Grad-CAM overlay, Guided Grad-CAM, Raw heatmap |
| `*_comparison.png` | Side-by-side: Scratch heatmap vs Official heatmap with metrics |
| `*_comparison_yours.png` | Full scratch pipeline output |
| `*_comparison_official.png` | Full official pipeline output |

---

## Model

All experiments use **VGG-16** pretrained on ImageNet-1K.

- **Target layer:** `features[28]` — last convolutional layer (Conv5-3)
- **Feature map size:** `(1, 512, 14, 14)`
- **Weights:** `VGG16_Weights.IMAGENET1K_V1` (automatically downloaded by torchvision)

---

## Results

Quantitative comparison at 7×7 resolution using Spearman rank correlation (ρ) and MSE:

| Image | Subject | Class | ρ | MSE |
|-------|---------|-------|---|-----|
| 1 | Shiba Inu (outdoor) | 227 | 0.599 | 0.0355 |
| 2 | Orange tabby kitten | 259 | 0.342 | 0.0709 |
| 3 | Cat + Golden Retriever | 207 | 0.288 | 0.0829 |
| 4 | Cat + Aussie Shepherd | 232 | 0.078 | 0.0585 |
| | **Mean** | | **0.327** | **0.0620** |

The moderate correlation is primarily due to a known bug in the scratch implementation (see [Known Issues](#known-issues)).

---

## Known Issues

### Critical Bug — Activations Used Instead of Gradients

In `gradcam_scratch.py`, line 83, `dydA` is incorrectly assigned the activations instead of the gradients:

```python
# Current (WRONG)
dydA = store['activations']

# Correct fix
dydA = store['gradients']
```

This causes the implementation to compute activation-weighted CAM (similar to vanilla CAM) instead of gradient-weighted CAM. Fixing this single line is expected to raise the mean correlation above 0.85.

---

## Report

A full analysis report is available in [`gradcam_report.pdf`](gradcam_report.pdf), covering:
- Mathematical derivation of all three algorithms
- Annotated code walkthrough
- Quantitative and qualitative comparison with the official library
- Root cause analysis of all discrepancies
- Compilation instructions for the LaTeX source

---

## References

- Selvaraju et al., [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391), IJCV 2019
- Springenberg et al., [Striving for Simplicity: The All Convolutional Net](https://arxiv.org/abs/1412.6806), 2014
- Gildenblat et al., [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam), 2020
- Simonyan & Zisserman, [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556), ICLR 2015

---

## License

Educational project, built for the GNR 638 (Deep Learning) course at IIT Bombay.
