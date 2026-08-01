# =============================================================
# Thyroid Ultrasound — DDPM (grayscale, from scratch)
# Trains on TN3K only — DDTI was dropped after research confirmed TN3K
# and DDTI are a documented domain-gap pair (different probes/devices),
# and TN3K alone (~3,500 images) is large enough on its own.
# Single unconditional model (no per-class split — simplest, most
# efficient given no clear class structure needed yet).
#
# Reuses everything already debugged on the DFU project:
# - diffusers.DDPMScheduler for the diffusion math (not hand-rolled —
#   this was the fix that finally stabilized training/sampling)
# - GradScaler correctly wired (scale/unscale/step/update)
# - No torchvision (avoids the torch/torchvision ABI-mismatch crash
#   hit on the SD script — same risk applies here, fixed proactively)
# - Early existence/image-count checks (avoids the "0 images loaded"
#   failures hit repeatedly before)
#
# Changed for this new domain:
# - U-Net takes 1 channel (grayscale) instead of 3 (RGB) — no need
#   to fake 3-channel duplication, cleaner and slightly faster
# - Single flat pool from both datasets, no grade/class distinction
# - Dataset loader finds images by recursive glob, not hardcoded
#   subfolder names — sidesteps having to guess TN3K's exact
#   internal folder structure
# =============================================================

import subprocess
subprocess.run(["pip", "uninstall", "-y", "-q", "torchvision"], check=False)

import os, math, glob, random, gc, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib.pyplot as plt
from diffusers import DDPMScheduler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ---------------------------------------------------------------
# CONFIG — check these paths against your actual Kaggle inputs first
# (run os.listdir("/kaggle/input") to confirm the real mounted names,
# same lesson as the DFU project)
# ---------------------------------------------------------------
TN3K_ROOT = "/kaggle/input/datasets/tjahan/tn3k-thyroid-nodule-region-segmentation-dataset"

RESOLUTION = 128
TIMESTEPS = 1000
BATCH_SIZE = 16
EPOCHS = 80
LR = 2e-4
NUM_GENERATE = 200

CKPT_PATH = "/kaggle/working/thyroid_ddpm.pt"
OUTPUT_DIR = "/kaggle/working/thyroid_synthetic"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------
# U-Net — same architecture as the DFU DDPM, in_ch=1 for grayscale
# ---------------------------------------------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.out = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, c, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(c), dim=-1)
        out = (v @ attn.transpose(1, 2)).reshape(b, c, h, w)
        return x + self.out(out)


class UNet(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, time_dim=256):  # in_ch=1: grayscale
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim), nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        self.down1 = ResBlock(base_ch, base_ch, time_dim)
        self.pool1 = nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1)
        self.down2 = ResBlock(base_ch * 2, base_ch * 2, time_dim)
        self.pool2 = nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1)
        self.down3 = ResBlock(base_ch * 4, base_ch * 4, time_dim)
        self.pool3 = nn.Conv2d(base_ch * 4, base_ch * 4, 4, stride=2, padding=1)

        self.mid1 = ResBlock(base_ch * 4, base_ch * 4, time_dim)
        self.mid_attn = SelfAttention(base_ch * 4)
        self.mid2 = ResBlock(base_ch * 4, base_ch * 4, time_dim)

        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 4, 4, stride=2, padding=1)
        self.upres3 = ResBlock(base_ch * 8, base_ch * 4, time_dim)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 4, stride=2, padding=1)
        self.upres2 = ResBlock(base_ch * 4, base_ch * 2, time_dim)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 4, stride=2, padding=1)
        self.upres1 = ResBlock(base_ch * 2, base_ch, time_dim)

        self.out_norm = nn.GroupNorm(8, base_ch)
        self.out_conv = nn.Conv2d(base_ch, in_ch, 3, padding=1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        h0 = self.in_conv(x)
        h1 = self.down1(h0, t_emb)
        h2 = self.down2(self.pool1(h1), t_emb)
        h3 = self.down3(self.pool2(h2), t_emb)
        m = self.mid1(self.pool3(h3), t_emb)
        m = self.mid_attn(m)
        m = self.mid2(m, t_emb)
        u3 = self.upres3(torch.cat([self.up3(m), h3], dim=1), t_emb)
        u2 = self.upres2(torch.cat([self.up2(u3), h2], dim=1), t_emb)
        u1 = self.upres1(torch.cat([self.up1(u2), h1], dim=1), t_emb)
        return self.out_conv(F.silu(self.out_norm(u1)))


# ---------------------------------------------------------------
# Diffusion — thin wrapper around diffusers' tested DDPMScheduler
# ---------------------------------------------------------------
class Diffusion:
    def __init__(self, timesteps=TIMESTEPS, device=DEVICE):
        self.T = timesteps
        self.scheduler = DDPMScheduler(
            num_train_timesteps=timesteps,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            clip_sample_range=1.0,
            prediction_type="epsilon",
        )

    def q_sample(self, x0, t, noise):
        return self.scheduler.add_noise(x0, noise, t)

    @torch.no_grad()
    def ancestral_sample(self, model, n_images, resolution, device=DEVICE):
        model.eval()
        self.scheduler.set_timesteps(self.T)
        x = torch.randn(n_images, 1, resolution, resolution, device=device)
        for t in self.scheduler.timesteps:
            t_batch = torch.full((n_images,), int(t), device=device, dtype=torch.long)
            pred_noise = model(x, t_batch)
            x = self.scheduler.step(pred_noise, t, x).prev_sample
        model.train()
        return x.clamp(-1, 1)


# ---------------------------------------------------------------
# Dataset — grayscale, recursive glob (no hardcoded subfolder names)
# ---------------------------------------------------------------
class GrayscaleImagePool(Dataset):
    def __init__(self, root_dirs, resolution=RESOLUTION):
        if isinstance(root_dirs, str):
            root_dirs = [root_dirs]
        paths = []
        for root in root_dirs:
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
                paths.extend(glob.glob(os.path.join(root, "**", ext), recursive=True))

        # Exclude segmentation masks — TN3K stores masks alongside real images
        # in a separate folder (e.g. "trainval-mask"), and our recursive glob
        # picked up both indiscriminately. A real ultrasound frame is a
        # grayscale photo; a mask is a flat binary (near black-and-white)
        # image, and its folder name reliably contains "mask".
        before = len(paths)
        paths = [p for p in paths if "mask" not in p.lower()]
        excluded = before - len(paths)
        if excluded:
            print(f"  Excluded {excluded} likely segmentation-mask files (path contains 'mask')")

        random.shuffle(paths)
        self.paths = paths
        self.resolution = resolution
        print(f"  Loaded {len(self.paths)} images from {len(root_dirs)} folder(s)")
        if len(self.paths) == 0:
            raise RuntimeError(
                f"No images found in: {root_dirs}\n"
                f"Check these paths exist and are attached as inputs before training starts."
            )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("L")  # grayscale

        # Resize preserving aspect ratio, then center-crop to a square —
        # a direct squish-to-square resize would distort TN3K's rectangular
        # (560x360) images, likely contributing to the grainy/warped artifacts.
        w, h = image.size
        scale = self.resolution / min(w, h)
        new_w, new_h = round(w * scale), round(h * scale)
        image = image.resize((new_w, new_h), Image.BILINEAR)
        left = (new_w - self.resolution) // 2
        top = (new_h - self.resolution) // 2
        image = image.crop((left, top, left + self.resolution, top + self.resolution))

        arr = np.asarray(image).astype(np.float32) / 255.0   # [0, 1]
        arr = (arr - 0.5) / 0.5                               # -> [-1, 1]
        tensor = torch.from_numpy(arr).unsqueeze(0).contiguous()  # -> (1, H, W)
        return tensor


# ---------------------------------------------------------------
# Training
# ---------------------------------------------------------------
def train():
    print("\n" + "=" * 60)
    print("Training DDPM on TN3K thyroid ultrasound pool")
    print("=" * 60)

    for path in (TN3K_ROOT,):
        if not os.path.isdir(path):
            raise RuntimeError(
                f"Path does not exist: {path}\n"
                f"Run os.listdir('/kaggle/input') to find the real mounted name "
                f"and update TN3K_ROOT accordingly."
            )

    dataset = GrayscaleImagePool([TN3K_ROOT], resolution=RESOLUTION)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                             num_workers=2, drop_last=True)

    model = UNet(in_ch=1).to(DEVICE)
    diffusion = Diffusion()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        epoch_loss = 0.0
        for images in dataloader:
            images = images.to(DEVICE)
            t = torch.randint(0, diffusion.T, (images.shape[0],), device=DEVICE).long()
            noise = torch.randn_like(images)
            noisy = diffusion.q_sample(images, t, noise)

            optimizer.zero_grad()
            with torch.autocast("cuda"):
                pred_noise = model(noisy, t)
                loss = F.mse_loss(pred_noise, noise)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        epoch_time = time.time() - epoch_start
        if epoch == 0:
            print(f"Epoch 1 took {epoch_time:.1f}s — estimated total for {EPOCHS} epochs: "
                  f"~{epoch_time * EPOCHS / 60:.1f} min")
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} — loss: {avg_loss:.4f} ({epoch_time:.1f}s/epoch)")

    torch.save(model.state_dict(), CKPT_PATH)
    print(f"✅ Saved checkpoint → {CKPT_PATH}")
    return CKPT_PATH


# ---------------------------------------------------------------
# Generation
# ---------------------------------------------------------------
def generate(ckpt_path, num_images=NUM_GENERATE):
    print(f"\nGenerating {num_images} images...")
    diffusion = Diffusion()
    model = UNet(in_ch=1).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))

    batch_size = 25
    saved = 0
    while saved < num_images:
        n = min(batch_size, num_images - saved)
        samples = diffusion.ancestral_sample(model, n, RESOLUTION)
        imgs = ((samples.clamp(-1, 1) + 1) * 127.5).byte().squeeze(1).cpu().numpy()  # (n, H, W)
        for i in range(n):
            Image.fromarray(imgs[i], mode="L").save(
                os.path.join(OUTPUT_DIR, f"thyroid_{saved+i+1:04d}.png"))
        saved += n
        print(f"  {saved}/{num_images}")

    del model
    torch.cuda.empty_cache(); gc.collect()
    print(f"✅ {num_images} images saved → {OUTPUT_DIR}")


def show_grid():
    files = sorted(os.listdir(OUTPUT_DIR))[:20]
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for i, fname in enumerate(files):
        row, col = divmod(i, 5)
        img = Image.open(os.path.join(OUTPUT_DIR, fname))
        axes[row][col].imshow(img, cmap="gray")
        axes[row][col].axis("off")
    fig.suptitle("Thyroid Ultrasound DDPM (grayscale, TN3K)", fontsize=12)
    plt.tight_layout()
    plt.savefig("/kaggle/working/thyroid_ddpm_results.png", dpi=150)
    plt.show()
    print("✅ Visual grid saved")


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
if __name__ == "__main__":
    ckpt = train()
    print("\n===== TRAINING TEST DONE — check the epoch 1 timing above =====")
    print(f"Checkpoint saved at: {ckpt}")
    print("If this looks good, run the full Thyroid_DDPM.py script next to generate images.")
