# Cilia Ultrastructure Analysis: a Two-Stage YOLO Pipeline

Detects cilia cross-sections in microscopy images, finds the microtubules inside every cilium and classifies each cilium as **normal** (9+2 arrangement), **anomaly** or **unreadable**. This is the second part of the cilia project; the first part (U-Net segmentation of microtubules) is in [`01_segmentation`](../01_segmentation). Work in progress.

## Background

A healthy motile cilium shows nine outer microtubule doublets around a central pair ("9+2"). Fewer than nine doublets or a missing central pair indicate a structural defect (the files and functions are labelled PCD, primary ciliary dyskinesia). The images are large (2672 × 3406 px) and contain dozens of cilia, so the pipeline finds and classifies them automatically.

## Pipeline

```
microscopy image
  → bilateral filter + CLAHE
  → multi-scale tiling (1024 px, 1536 px and full-size tiles, 50% overlap)
  → YOLO 1: cilia detection in every tile
  → drop boxes touching tile borders, global NMS (IoU + IoMin)
  → crop every cilium
  → YOLO 2: doublets and central pair inside every crop
  → geometric post-processing (NMS, ring filter, ray filter)
  → rule-based classification: normal / anomaly / unreadable
  → annotated image (green = normal, red = anomaly)
```

Classification rules:

- **unreadable:** 5 or fewer doublets, low mean detection confidence, or a strongly elongated crop (oblique or longitudinal section).
- **anomaly:** fewer than 9 doublets, or no central pair.
- **normal:** otherwise.

Geometric post-processing of doublets: NMS by intersection over the smaller box (IoMin), a ring filter (doublets must lie at a similar distance from the centre) and a ray filter (of two doublets on the same ray, the farther one is dropped).

<!-- Add an annotated example and uncomment: ![Annotated example](images/example_annotated.png) -->

## Models and training

| Model | Task | Training data | Training setup | Validation (best epoch) |
|---|---|---|---|---|
| YOLO 1 | cilia detection (1 class) | 60 tiles, 3 random 1024 px tiles from each of the 20 training images, annotated in Roboflow | YOLO11n, 512 px, 80 epochs | precision 0.880, recall 1.000, mAP50 0.988, mAP50-95 0.865 (epoch 44) |
| YOLO 2 | doublet and central-pair detection | 82 annotated cilia patches: 61 for training (11 photos), 21 for validation (7 photos), split by source photo | YOLO11n, 256 px, 150 epochs (patience 40), rotation up to 180°, flips, no mosaic | precision 0.949, recall 0.846, mAP50 0.912, mAP50-95 0.595 (epoch 122) |

YOLO 2 per class on the validation set (154 instances):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| doublet | 0.912 | 0.892 | 0.943 | 0.618 |
| central_pair | 0.986 | 0.800 | 0.881 | 0.570 |

The YOLO 1 numbers are probably optimistic: its validation tiles come from the same 20 photos as the training tiles.

## Results on held-out test images

Five images were never used for training: the labelled tiles and patches all come from the 20 training images. The pipeline's counts on them:

| Image | Normal | Anomaly | Unreadable | Anomaly % of readable |
|---|---|---|---|---|
| Tv54 | 15 | 3 | 3 | 16.7 |
| Tv63 | 16 | 3 | 1 | 15.8 |
| Tv7 | 5 | 2 | 0 | 28.6 |
| Tv8 | 46 | 5 | 3 | 9.8 |
| Tv9 | 36 | 6 | 7 | 14.3 |

In total 118 normal and 19 anomalous cilia (13.9% of the readable ones). There is no per-cilium ground truth for these images, so quality was checked by visually auditing all 19 predicted anomalies and a random sample of 24 normal cilia (the crops are shown in the last notebook cell).

## Repository structure

```
02_yolo_pipeline/
├── README.md
└── 02_yolo_pipeline.ipynb
```

## Getting started

```bash
pip install ultralytics opencv-python numpy pandas scikit-learn matplotlib torch jupyter
```

- The images and trained weights are **not** included. The notebook expects the 30 `.tif` images in a `cilia-all/` folder and the Roboflow exports in YOLO format.
- It was run in Google Colab on a T4 GPU, so some paths (`/content/runs/...`) and shell commands (`!unzip`) refer to Colab and must be adapted for a local run.

## Limitations and next steps

- **Test data was used for tuning.** Scales, confidence thresholds and test-time augmentation were explored on `Tv63`, which belongs to the test set, so the test counts are slightly optimistic. The 5 validation images are set aside but not used yet, and thresholds should be tuned on them instead.
- **No end-to-end accuracy.** Correctness is judged by visual audit. Labelling normal or anomalous cilia in a held-out set would allow a confusion matrix.
- **Small data.** 30 images, 60 annotated tiles and 82 annotated patches, so the reported YOLO 2 metrics rest on 21 validation patches.
- **Hand-set rules.** The thresholds for "unreadable" and the post-processing parameters were chosen manually.
- **Notebook cleanup.** Colab shell commands and some Russian print messages remain.

## Tech stack

Python, Ultralytics YOLO11, PyTorch, OpenCV, NumPy, pandas, scikit-learn (k-means), Matplotlib, Roboflow (annotation).
