import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import GroupShuffleSplit


class CiliaDataset(Dataset):
    def __init__(self, pairs, augment: bool = False, img_size: int = 256):
        self.pairs = pairs
        self.augment = augment
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.pairs[idx]

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise FileNotFoundError(f"Failed to load image or mask: '{img_path}', '{mask_path}'")

        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        img = img.astype(np.float32) / 255.0
        mask = (mask.astype(np.float32) / 255.0 > 0.5).astype(np.float32)

        if self.augment:
            # Spatial augmentations (applied identically to image and mask)
            if np.random.rand() > 0.5:
                img = cv2.flip(img, 0)
                mask = cv2.flip(mask, 0)

            if np.random.rand() > 0.5:
                img = cv2.flip(img, 1)
                mask = cv2.flip(mask, 1)

            if np.random.rand() > 0.5:
                k = int(np.random.randint(1, 4))
                img = np.rot90(img, k)
                mask = np.rot90(mask, k)

            # Photometric augmentations (applied to image only)
            if np.random.rand() > 0.5:
                alpha = float(np.random.uniform(0.8, 1.2))
                beta = float(np.random.uniform(-0.15, 0.15))
                img = np.clip(img * alpha + beta, 0.0, 1.0).astype(np.float32)

            if np.random.rand() > 0.5:
                sigma = float(np.random.uniform(0.01, 0.05))
                noise = np.random.normal(0.0, sigma, img.shape).astype(np.float32)
                img = np.clip(img + noise, 0.0, 1.0).astype(np.float32)

        img = np.expand_dims(img, axis=0)
        mask = np.expand_dims(mask, axis=0)

        img_tensor = torch.from_numpy(np.ascontiguousarray(img))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask))

        return img_tensor, mask_tensor


def split_dataset(pairs, image_ids, train_size: float = 0.8, random_state: int = 42):
    gss = GroupShuffleSplit(n_splits=1, train_size=train_size, random_state=random_state)
    train_idx, val_idx = next(gss.split(pairs, groups=image_ids))

    train_set = [pairs[i] for i in train_idx]
    val_set = [pairs[i] for i in val_idx]

    return train_set, val_set