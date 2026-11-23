# Microtubule Segmentation in Cilia Microscopy Images

End-to-end computer vision and deep learning pipeline for automated detection and semantic segmentation of axonemal microtubules (`9+2` arrangement) in transmission electron microscopy (TEM) images.

## Project Overview

Manual annotation of nanometer-scale ciliary microtubules is time-consuming and sensitive to imaging noise. This project combines classical image processing for automated pseudo-label generation with deep U-Net architectures for robust segmentation:

1. **Classical CV Pipeline (`src/classical_pipeline.py`):** Localizes ~1,000 individual cilia across 17 microscopy images using bilateral filtering (`d=11`), CLAHE contrast enhancement, normalized cross-correlation template matching, and morphological reconstruction (`skimage.morphology.reconstruction`) to isolate internal microtubule doublets from the outer ciliary membrane.
2. **Leakage-Free Data Splitting (`src/dataset.py`):** Uses `GroupShuffleSplit` grouped by source microscopy image ID (80/20 split) so patches from the same full-field micrograph never appear in both training and validation sets, paired with synchronized geometric (`flips`, $90^\circ$ `rotations`) and photometric (`brightness/contrast`, `Gaussian noise`) augmentations.
3. **Ablation Study (`src/models.py`, `src/train.py`):** Compares three architectures trained under identical hyperparameters (`BCEWithLogitsLoss + DiceLoss`, `Adam` with `lr=1e-4`, `ReduceLROnPlateau`, and early stopping):
   * `UNet3` — Lightweight 3-level baseline (`64 → 512` channels).
   * `UNet4` — Standard 4-level U-Net (`64 → 1024` channels).
   * `UNet-ResNet18` — Transfer learning U-Net with an ImageNet-pretrained `ResNet18` encoder via `segmentation_models_pytorch`.

---

## Quantitative Results

Evaluated on held-out validation microscopy images against classical pipeline masks (threshold `0.5`):

| Model | Mean Per-Patch Dice | Global F1 | IoU | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `UNet3` (Baseline, 3-level) | 0.7702 | 0.8064 | 0.6756 | 0.8084 | 0.8045 |
| `UNet4` (Standard, 4-level) | 0.7920 | 0.8203 | 0.6954 | 0.8151 | 0.8256 |
| **`UNet-ResNet18` (ImageNet)** | **0.8030** | **0.8354** | **0.7174** | **0.8286** | **0.8423** |

### Key Takeaways
* **Receptive Field & Depth:** Expanding from `UNet3` to `UNet4` improved `Mean Per-Patch Dice` by `+2.18%` (`0.7702 → 0.7920`), reducing false positives along thick membrane folds.
* **Transfer Learning:** Using a pretrained `ResNet18` encoder achieved the strongest performance across all metrics (`0.8030` Dice / `0.7174` IoU) with faster convergence.
* **Visual Error Analysis:** Qualitative overlays show crisp segmentation of the 9 peripheral doublets and central pair while filtering out minor external background artifacts from the classical pipeline.

---

## Visual Results

### Training Dynamics (`UNet-ResNet18`)
![Training Curves](assets/training_curves.png)

### Qualitative Error Analysis: TP (Green), FP (Red), FN (Blue)
![Error Analysis](assets/error_analysis.png)

---

## Repository Structure

```text
├── assets/                     # Training curves and qualitative error maps
├── notebooks/                  # Full walkthrough notebook with ablation experiments
├── src/
│   ├── classical_pipeline.py   # OpenCV + skimage pseudo-mask generation
│   ├── dataset.py              # PyTorch Dataset, augmentations, and GroupShuffleSplit
│   ├── models.py               # UNet3, UNet4, and UNet-ResNet18 definitions
│   ├── train.py                # Unified training loop with checkpointing
│   └── evaluate.py             # Region & pixel-level metrics + visualization helpers
├── requirements.txt
└── README.md