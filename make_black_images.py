"""Insect crops with the background painted pure black.

Takes each insect crop from Jute_Pest_Crop256/ and sets every pixel outside the SAM 2 insect
mask to (0, 0, 0). Unlike the insect_only image set, the image itself changes, so every
feature (HOG included) and the pixel neural networks see only the insect and black.

Images with no insect detected (found=False) have an all-True mask and stay unchanged.

Needs vision/locate_insects.py to have run first (insect_boxes.csv, insect_masks.npz).
Writes Jute_Pest_Black256/ with the same file names as Jute_Pest_Crop256/.

Usage:
    python make_black_images.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

from extract_features import black_path, unpack_masks

PROJECT_DIR = Path(__file__).parent
BLACK_DIR = "Jute_Pest_Black256"


def paint(crop_path: str, mask: np.ndarray) -> float:
    with Image.open(PROJECT_DIR / crop_path) as img:
        rgb = np.asarray(img.convert("RGB")).copy()
    rgb[~mask] = 0
    dst = PROJECT_DIR / black_path(crop_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(dst, optimize=False)
    return float(mask.mean())


def main():
    located = pd.read_csv(PROJECT_DIR / "insect_boxes.csv", keep_default_na=False)
    masks = unpack_masks(np.load(PROJECT_DIR / "insect_masks.npz")["crop_mask"])
    assert len(masks) == len(located)
    share = np.array(Parallel(n_jobs=-1, batch_size=64)(
        delayed(paint)(p, m) for p, m in zip(located["crop_path"], masks)))
    found = (located["found"].astype(str) == "True").to_numpy()
    print(f"Wrote {len(located)} images to {BLACK_DIR}/")
    print(f"Insect share of the crop (found images): median {np.median(share[found]):.2f}, "
          f"10th-90th percentile {np.percentile(share[found], 10):.2f}-{np.percentile(share[found], 90):.2f}")
    print(f"Left unchanged (no insect found): {int((~found).sum())}")


if __name__ == "__main__":
    main()
