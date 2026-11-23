from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt


def evaluate_model(model, loader, model_name: str, device, weights_dir: str = "."):
    tp, tn, fp, fn = 0, 0, 0, 0
    patch_dices = []

    weights_path = Path(weights_dir) / f"best_{model_name}.pth"
    model = model.to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)

            output = model(imgs)
            output_sigmoid = torch.sigmoid(output)
            output_classes = (output_sigmoid > 0.5).float()

            tp += ((output_classes == 1) & (masks == 1)).sum().item()
            tn += ((output_classes == 0) & (masks == 0)).sum().item()
            fp += ((output_classes == 1) & (masks == 0)).sum().item()
            fn += ((output_classes == 0) & (masks == 1)).sum().item()

            intersection = (output_classes * masks).sum(dim=(1, 2, 3))
            union = output_classes.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
            dice_per_patch = (2.0 * intersection + 1e-8) / (union + 1e-8)
            patch_dices.extend(dice_per_patch.cpu().tolist())

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)
    mean_patch_dice = float(np.mean(patch_dices))
    confusion_matrix = np.array([[tp, fn],
                                 [fp, tn]])
    iou = tp / (tp + fp + fn + 1e-8)

    print(f"--- Results for {model_name} ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 score:  {f1_score:.4f}")
    print(f"Dice:      {mean_patch_dice:.4f}")
    print(f"IoU:       {iou:.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix}\n")

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1_score,
        "Dice": mean_patch_dice,
        "IoU": iou,
        "ConfMat": confusion_matrix,
    }


def plot_results(model, history, loader, device, idx: int = 3, save_dir: str | None = None):
    out_path = Path(save_dir) if save_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history["train_losses"], label="Train Loss")
    ax1.plot(history["val_losses"], label="Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("BCE + Dice Loss")
    ax1.legend()

    ax2.plot(history["val_dices_hard"], label="Validation Dice Hard")
    ax2.plot(history["val_dices_soft"], label="Validation Dice Soft")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Dice Score")
    ax2.set_title("Dice Coefficient")
    ax2.legend()
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.show()

    model = model.to(device)
    model.eval()
    imgs, masks = next(iter(loader))
    with torch.no_grad():
        preds = (torch.sigmoid(model(imgs.to(device))) > 0.5).float()

    img = imgs[idx].cpu().numpy().squeeze()
    gt_mask = masks[idx].cpu().numpy().squeeze()
    pred_mask = preds[idx].cpu().numpy().squeeze()

    gt_rgba = np.zeros((*gt_mask.shape, 4))
    gt_rgba[gt_mask == 1] = [0, 1, 0, 0.5]

    pred_rgba = np.zeros((*pred_mask.shape, 4))
    pred_rgba[pred_mask == 1] = [1, 0, 0, 0.5]

    error_mask = np.zeros((*gt_mask.shape, 4))
    error_mask[(pred_mask == 1) & (gt_mask == 1)] = [0, 1, 0, 0.5]  # TP
    error_mask[(pred_mask == 1) & (gt_mask == 0)] = [1, 0, 0, 0.6]  # FP
    error_mask[(pred_mask == 0) & (gt_mask == 1)] = [0, 0, 1, 0.6]  # FN

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    ax1.imshow(img, cmap="gray")
    ax1.imshow(gt_rgba)
    ax1.set_title("Pipeline Mask (Target)")
    ax1.axis("off")

    ax2.imshow(img, cmap="gray")
    ax2.imshow(pred_rgba)
    ax2.set_title("Model Prediction")
    ax2.axis("off")

    ax3.imshow(img, cmap="gray")
    ax3.imshow(error_mask)
    ax3.set_title("Errors: TP (Green), FP (Red), FN (Blue)")
    ax3.axis("off")

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path / "error_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()