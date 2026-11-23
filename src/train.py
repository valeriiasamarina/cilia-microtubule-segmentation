from pathlib import Path
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


def train_model(
    model,
    train_loader,
    val_loader,
    model_name: str,
    num_epochs: int = 30,
    lr: float = 1e-4,
    patience: int = 8,
    save_dir: str = ".",
):
    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)

    def loss_fn(logits, targets):
        return bce_loss(logits, targets) + dice_loss(logits, targets)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / f"best_{model_name}.pth"

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    min_delta = 1e-4
    train_losses = []
    val_losses = []
    val_dices_hard = []
    val_dices_soft = []
    best_dice = 0.0
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        val_loss = 0.0
        val_dice_hard = 0.0
        val_dice_soft = 0.0

        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)

            optimizer.zero_grad()
            output = model(imgs)
            loss = loss_fn(output, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        epoch_loss = train_loss / len(train_loader)
        train_losses.append(epoch_loss)

        model.eval()
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)

                output = model(imgs)
                output_sigmoid = torch.sigmoid(output)
                output_classes = (output_sigmoid > 0.5).float()

                loss = loss_fn(output, masks)
                val_loss += loss.item()

                intersection = (output_classes * masks).sum(dim=(1, 2, 3))
                union = output_classes.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
                dice_hard = ((2.0 * intersection + 1e-8) / (union + 1e-8)).sum()
                val_dice_hard += dice_hard.item()

                intersection_soft = (output_sigmoid * masks).sum(dim=(1, 2, 3))
                union_soft = output_sigmoid.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
                dice_soft = ((2.0 * intersection_soft + 1e-8) / (union_soft + 1e-8)).sum()
                val_dice_soft += dice_soft.item()

        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss)

        epoch_dice_hard = val_dice_hard / len(val_loader.dataset)
        val_dices_hard.append(epoch_dice_hard)

        epoch_dice_soft = val_dice_soft / len(val_loader.dataset)
        val_dices_soft.append(epoch_dice_soft)

        scheduler.step(epoch_dice_hard)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] | Train Loss: {epoch_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Dice Hard: {epoch_dice_hard:.4f} | "
            f"Val Dice Soft: {epoch_dice_soft:.4f}"
        )

        if epoch_dice_hard > best_dice + min_delta:
            best_dice = epoch_dice_hard
            epochs_no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch + 1}. Best Val Dice: {best_dice:.4f}")
                break

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_dices_hard": val_dices_hard,
        "val_dices_soft": val_dices_soft,
        "best_dice": best_dice,
    }