from pathlib import Path
import cv2
import numpy as np
from skimage.morphology import reconstruction


def generate_dataset_from_raw(
    raw_dir: str = "data",
    output_dir: str = "data_patches",
    patch_size: int = 200,
    match_threshold: int = 220,
    diff_threshold: int = 20,
    min_contours: int = 6,
) -> list[int]:
    """
    Runs the classical CV pipeline on raw TEM microscopy images (.tif) to localize
    individual cilia, generate binary microtubule masks, and save patch-mask pairs.

    Returns:
        patches_ids: List of source image indices corresponding to each saved patch
                     (used for leakage-free GroupShuffleSplit).
    """
    data_path = Path(raw_dir)
    files = sorted(data_path.glob("*.tif"))
    if not files:
        raise FileNotFoundError(f"No .tif images found in '{raw_dir}'.")

    # 1. Load grayscale microscopy images
    images = [cv2.imread(str(file), cv2.IMREAD_GRAYSCALE) for file in files]

    # 2. Edge-preserving denoising & CLAHE contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
    images_clahe = []
    for img in images:
        img_bi = cv2.bilateralFilter(img, d=11, sigmaColor=50, sigmaSpace=75)
        images_clahe.append(clahe.apply(img_bi))

    # 3. Template matching using a reference cilium crop
    template = images_clahe[0][800:970, 700:870]
    patches = []
    patches_images_ids = []

    for img_idx, img_clahe in enumerate(images_clahe):
        result_map = cv2.matchTemplate(img_clahe, template, cv2.TM_CCOEFF_NORMED)
        result_map_8u = cv2.normalize(result_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        _, img_bin = cv2.threshold(result_map_8u, match_threshold, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(img_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            moments = cv2.moments(contour)
            if moments["m00"] != 0:
                x = int(moments["m10"] / moments["m00"])
                y = int(moments["m01"] / moments["m00"])

                if y + patch_size <= images[img_idx].shape[0] and x + patch_size <= images[img_idx].shape[1]:
                    patches.append(images[img_idx][y : y + patch_size, x : x + patch_size])
                    patches_images_ids.append(img_idx)

    # 4. Morphological reconstruction & opening to isolate internal microtubules
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    patches_final = []
    patches_original = []
    patches_ids = []

    for i, patch in enumerate(patches):
        patch_inverted = cv2.bitwise_not(patch)
        patch_eroded = cv2.erode(patch_inverted, erode_kernel, iterations=1)

        # Regrow outer membrane without internal microtubules
        patch_reconstructed = reconstruction(patch_eroded, patch_inverted).astype(np.uint8)
        patch_diff = cv2.absdiff(patch_reconstructed, patch_inverted)

        _, patch_bin = cv2.threshold(patch_diff, diff_threshold, 255, cv2.THRESH_BINARY)
        patch_cleaned = cv2.morphologyEx(patch_bin, cv2.MORPH_OPEN, open_kernel)

        # Filter out false-positive crops with too few microtubule components
        contours, _ = cv2.findContours(patch_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) >= min_contours:
            patches_final.append(patch_cleaned)
            patches_original.append(patch)
            patches_ids.append(patches_images_ids[i])

    # 5. Save valid image-mask pairs to disk
    images_out = Path(output_dir) / "images"
    masks_out = Path(output_dir) / "masks"
    images_out.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)

    for i, (orig_patch, mask) in enumerate(zip(patches_original, patches_final), start=1):
        idx = str(i).zfill(3)
        cv2.imwrite(str(images_out / f"img_{idx}.png"), orig_patch)
        cv2.imwrite(str(masks_out / f"img_{idx}_mask.png"), mask)

    print(f"Processed {len(files)} images -> saved {len(patches_final)} valid patch-mask pairs to '{output_dir}'.")
    return patches_ids


if __name__ == "__main__":
    generate_dataset_from_raw(raw_dir="data", output_dir="data_patches")