# =============================================================
# Segmentation validation — does synthetic data help?
#
# Trains the SAME U-Net segmentation architecture twice:
#   (a) on real TN3K pairs only (baseline)
#   (b) on real TN3K pairs + a mix of synthetic pairs
# Both are evaluated on the SAME held-out REAL validation split,
# so the comparison is fair — synthetic data never appears in
# validation, only (optionally) in training.
# =============================================================

import subprocess
subprocess.run(["pip", "uninstall", "-y", "-q", "torchvision"], check=False)

import os, glob, random, gc, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ---------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------
TN3K_ROOT = "/kaggle/input/datasets/tjahan/tn3k-thyroid-nodule-region-segmentation-dataset"

# EDIT to wherever your conditional-DDPM notebook's output is accessible
SYNTHETIC_IMAGES_DIR = "/kaggle/input/notebooks/hibagargouri6/notebook8ddad17c37/thyroid_synthetic_paired"
SYNTHETIC_MASKS_DIR = "/kaggle/input/notebooks/hibagargouri6/notebook8ddad17c37/thyroid_synthetic_paired_masks"

RESOLUTION = 256
BATCH_SIZE = 8  # reduced from 16 for the higher memory use at 256x256
EPOCHS = 50
LR = 1e-4
VAL_FRACTION = 0.15
SYNTHETIC_MIX_RATIOS = {"B (25%)": 0.25, "C (50%)": 0.50}  # per Mme Yosr's 3-scenario protocol


# ---------------------------------------------------------------
# U-Net for segmentation (image -> mask), simpler than the DDPM
# version: no time embedding, sigmoid output for binary mask.
# ---------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class SegUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base_ch=32):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.enc4 = ConvBlock(base_ch * 4, base_ch * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_ch * 8, base_ch * 16)

        self.up4 = nn.ConvTranspose2d(base_ch * 16, base_ch * 8, 2, stride=2)
        self.dec4 = ConvBlock(base_ch * 16, base_ch * 8)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)

        self.out_conv = nn.Conv2d(base_ch, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)  # logits — apply sigmoid outside for probabilities


# ---------------------------------------------------------------
# Loss + metrics
# ---------------------------------------------------------------
def dice_loss(pred_logits, target, eps=1e-6):
    pred = torch.sigmoid(pred_logits)
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()

def combined_loss(pred_logits, target):
    bce = F.binary_cross_entropy_with_logits(pred_logits, target)
    return bce + dice_loss(pred_logits, target)

@torch.no_grad()
def compute_dice_iou(pred_logits, target, eps=1e-6, threshold=0.5):
    pred = (torch.sigmoid(pred_logits) > threshold).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + eps) / (union + eps)
    iou = (intersection + eps) / (union - intersection + eps)
    return dice.mean().item(), iou.mean().item()


# ---------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------
def load_resized(path, resolution):
    img = Image.open(path).convert("L")
    w, h = img.size
    scale = resolution / min(w, h)
    new_w, new_h = round(w * scale), round(h * scale)
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left = (new_w - resolution) // 2
    top = (new_h - resolution) // 2
    return img.crop((left, top, left + resolution, top + resolution))

class SegDataset(Dataset):
    def __init__(self, pairs, resolution=RESOLUTION):
        self.pairs = pairs  # list of (image_path, mask_path)
        self.resolution = resolution

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        img = load_resized(img_path, self.resolution)
        mask = load_resized(mask_path, self.resolution)

        img_arr = (np.asarray(img).astype(np.float32) / 255.0 - 0.5) / 0.5  # [-1, 1]
        mask_arr = (np.asarray(mask).astype(np.float32) / 255.0 > 0.5).astype(np.float32)  # {0, 1}

        img_tensor = torch.from_numpy(img_arr).unsqueeze(0).contiguous()
        mask_tensor = torch.from_numpy(mask_arr).unsqueeze(0).contiguous()
        return img_tensor, mask_tensor


def get_real_pairs():
    all_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        all_paths.extend(glob.glob(os.path.join(TN3K_ROOT, "**", ext), recursive=True))
    mask_paths = {os.path.basename(p): p for p in all_paths if "mask" in p.lower()}
    image_paths = {os.path.basename(p): p for p in all_paths if "mask" not in p.lower()}
    common = sorted(set(mask_paths.keys()) & set(image_paths.keys()))
    return [(image_paths[n], mask_paths[n]) for n in common]


def get_synthetic_pairs():
    if not os.path.isdir(SYNTHETIC_IMAGES_DIR) or not os.path.isdir(SYNTHETIC_MASKS_DIR):
        return []
    filenames = sorted(os.listdir(SYNTHETIC_IMAGES_DIR))
    pairs = []
    for f in filenames:
        img_path = os.path.join(SYNTHETIC_IMAGES_DIR, f)
        mask_path = os.path.join(SYNTHETIC_MASKS_DIR, f)  # same filename by construction
        if os.path.isfile(mask_path):
            pairs.append((img_path, mask_path))
    return pairs


# ---------------------------------------------------------------
# Training
# ---------------------------------------------------------------
def train_one_model(train_pairs, val_pairs, label):
    print(f"\n{'='*60}\nTraining: {label} ({len(train_pairs)} training pairs)\n{'='*60}")

    train_ds = SegDataset(train_pairs)
    val_ds = SegDataset(val_pairs)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = SegUNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(EPOCHS):
        model.train()
        epoch_start = time.time()
        epoch_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            with torch.autocast("cuda"):
                pred = model(images)
                loss = combined_loss(pred, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        epoch_time = time.time() - epoch_start
        if epoch == 0:
            print(f"Epoch 1 took {epoch_time:.1f}s — estimated total: ~{epoch_time * EPOCHS / 60:.1f} min")
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} — loss: {avg_loss:.4f}")

    # Final evaluation on the held-out REAL validation set
    model.eval()
    dices, ious = [], []
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            pred = model(images)
            d, i = compute_dice_iou(pred, masks)
            dices.append(d); ious.append(i)

    mean_dice, mean_iou = np.mean(dices), np.mean(ious)
    print(f"\n{label} — Validation Dice: {mean_dice:.4f} | IoU: {mean_iou:.4f}")

    del model
    torch.cuda.empty_cache(); gc.collect()
    return mean_dice, mean_iou


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
if __name__ == "__main__":
    real_pairs = get_real_pairs()
    print(f"Found {len(real_pairs)} real (image, mask) pairs")

    random.seed(42)
    random.shuffle(real_pairs)
    n_val = int(len(real_pairs) * VAL_FRACTION)
    val_pairs = real_pairs[:n_val]
    real_train_pairs = real_pairs[n_val:]
    print(f"Split: {len(real_train_pairs)} real training pairs, {len(val_pairs)} real validation pairs (held out)")

    synthetic_pairs = get_synthetic_pairs()
    print(f"Found {len(synthetic_pairs)} synthetic (image, mask) pairs available\n")

    results = {}

    # --- Scenario A: baseline, real only ---
    dice_a, iou_a = train_one_model(real_train_pairs, val_pairs, "A — BASELINE (real only)")
    results["A — Baseline (real only)"] = (dice_a, iou_a)

    # --- Scenarios B and C: real + synthetic at each target ratio ---
    for label, ratio in SYNTHETIC_MIX_RATIOS.items():
        needed = int(len(real_train_pairs) * ratio / (1 - ratio))
        if len(synthetic_pairs) >= needed:
            used = random.sample(synthetic_pairs, needed)
            print(f"[{label}] Using {needed} unique synthetic pairs (target {ratio*100:.0f}% reached exactly)")
        else:
            # Not enough unique synthetic pairs — sample WITH replacement to hit the
            # exact target ratio, but flag this clearly since repeated images make
            # for a weaker test than genuinely unique ones would.
            used = random.choices(synthetic_pairs, k=needed)
            print(f"\n⚠️  [{label}] Only {len(synthetic_pairs)} synthetic pairs available, "
                  f"but {needed} needed for a true {ratio*100:.0f}% mix.")
            print(f"   Reusing some images (sampling with replacement) to hit the exact ratio — "
                  f"for a cleaner test with no duplicates, regenerate at least {needed} synthetic "
                  f"pairs first (no retraining needed, just re-run generation with NUM_GENERATE={needed}).")

        augmented = real_train_pairs + used
        dice, iou = train_one_model(augmented, val_pairs, f"{label} — real + synthetic")
        results[f"{label} — real + {ratio*100:.0f}% synthetic"] = (dice, iou)

    # --- Comparison ---
    print("\n" + "=" * 60)
    print("FINAL COMPARISON (same held-out real validation set)")
    print("=" * 60)
    print(f"{'Scenario':<40} {'Dice':>10} {'IoU':>10}")
    for label, (dice, iou) in results.items():
        print(f"{label:<40} {dice:>10.4f} {iou:>10.4f}")

    dice_base, iou_base = results["A — Baseline (real only)"]
    print()
    for label, (dice, iou) in results.items():
        if label.startswith("A"):
            continue
        print(f"{label}: Dice {dice - dice_base:+.4f} | IoU {iou - iou_base:+.4f} vs baseline")
    print("(Positive = synthetic data helped. Negative = it hurt or made no difference.)")
