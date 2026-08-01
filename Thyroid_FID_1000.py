# =============================================================
# FID score — real TN3K images vs. generated thyroid images
# Run this after generation has already produced images in
# /kaggle/working/thyroid_synthetic (from Thyroid_DDPM.py)
# =============================================================

import subprocess
subprocess.run(["pip", "install", "-q", "clean-fid"], check=False)

import os, glob, shutil

TN3K_ROOT = "/kaggle/input/datasets/tjahan/tn3k-thyroid-nodule-region-segmentation-dataset"
GENERATED_DIR = "/kaggle/input/notebooks/hibagargouri6/<EDIT-THIS-notebook-id>/thyroid_synthetic_1000"
REAL_IMAGES_TEMP_DIR = "/kaggle/working/tn3k_real_images_for_fid"

# Build a clean folder of real images only (excluding masks), since clean-fid
# needs a plain folder of images to compare against — same mask-exclusion
# logic used during training, so the comparison is apples-to-apples.
os.makedirs(REAL_IMAGES_TEMP_DIR, exist_ok=True)
all_paths = []
for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
    all_paths.extend(glob.glob(os.path.join(TN3K_ROOT, "**", ext), recursive=True))
real_paths = [p for p in all_paths if "mask" not in p.lower()]

print(f"Found {len(real_paths)} real TN3K images (masks excluded)")
print(f"Copying into {REAL_IMAGES_TEMP_DIR} for FID comparison...")
for p in real_paths:
    shutil.copy(p, os.path.join(REAL_IMAGES_TEMP_DIR, os.path.basename(p)))

if not os.path.isdir(GENERATED_DIR) or len(os.listdir(GENERATED_DIR)) == 0:
    raise RuntimeError(
        f"No generated images found in {GENERATED_DIR}. "
        f"Run Thyroid_DDPM.py first to produce them."
    )

print(f"\nComparing {len(os.listdir(GENERATED_DIR))} generated images against "
      f"{len(real_paths)} real TN3K images...\n")

from cleanfid import fid
score = fid.compute_fid(REAL_IMAGES_TEMP_DIR, GENERATED_DIR)
print(f"FID score: {score:.2f}")
print("(Lower is better — no fixed 'good' threshold exists for medical ultrasound "
      "specifically, but this gives you an objective number to track improvement "
      "against future changes, and to report alongside the visual grid.)")

shutil.rmtree(REAL_IMAGES_TEMP_DIR)
