# =============================================================
# Thyroid Ultrasound — CONDITIONAL DDPM (mask-conditioned)
#
# Generates a synthetic ultrasound image conditioned on a REAL TN3K
# mask, by concatenating the mask as an extra channel alongside the
# noisy image at every diffusion step. The mask itself is never
# noised — it's a fixed conditioning signal throughout.
#
# Why: to validate whether synthetic images actually help a
# segmentation model (Mme Yosr's step 2), the synthetic images need
# a corresponding mask. Since we already have thousands of real TN3K
# masks, conditioning generation on them gives us paired
# (synthetic image, real mask) samples directly — no need to
# generate synthetic masks at all.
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
# CONFIG
# ---------------------------------------------------------------
TN3K_ROOT = "/kaggle/input/datasets/tjahan/tn3k-thyroid-nodule-region-segmentation-dataset"

RESOLUTION = 256       # matches the 256x256 conditional checkpoint
TIMESTEPS = 1000
BATCH_SIZE = 16
EPOCHS = 80
LR = 2e-4
NUM_GENERATE = 650  # up from 200 — enough for a true 20% synthetic mix (~612 needed)

# EDIT to wherever your conditional-DDPM notebook's checkpoint is accessible
CKPT_PATH_EXISTING = "/kaggle/input/notebooks/hibagargouri6/notebook8650131e2f/thyroid_ddpm_conditional.pt"

CKPT_PATH = "/kaggle/working/thyroid_ddpm_conditional.pt"
OUTPUT_DIR = "/kaggle/working/thyroid_synthetic_paired"
MASK_OUTPUT_DIR = "/kaggle/working/thyroid_synthetic_paired_masks"
for d in (OUTPUT_DIR, MASK_OUTPUT_DIR):
    os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------
# U-Net — now takes 2 input channels (noisy image + mask), still
# outputs 1 channel (predicted noise for the image only)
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
    def __init__(self, in_ch=2, out_ch=1, base_ch=64, time_dim=256):  # in_ch=2: noisy image + mask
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
        self.out_conv = nn.Conv2d(base_ch, out_ch, 3, padding=1)  # out_ch=1: noise for image channel only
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
# Diffusion — same tested diffusers scheduler, adapted for
# image-only noising (mask channel is never noised)
# ---------------------------------------------------------------
class Diffusion:
    def __init__(self, timesteps=TIMESTEPS, device=DEVICE):
        self.T = timesteps
        self.scheduler = DDPMScheduler(
            num_train_timesteps=timesteps, beta_schedule="squaredcos_cap_v2",
            clip_sample=True, clip_sample_range=1.0, prediction_type="epsilon",
        )
    def q_sample(self, x0, t, noise):
        return self.scheduler.add_noise(x0, noise, t)

    @torch.no_grad()
    def conditional_sample(self, model, masks, resolution, device=DEVICE):
        """masks: (n, 1, H, W) tensor of REAL masks, fixed throughout sampling."""
        model.eval()
        self.scheduler.set_timesteps(self.T)
        n = masks.shape[0]
        image = torch.randn(n, 1, resolution, resolution, device=device)

        for t in self.scheduler.timesteps:
            t_batch = torch.full((n,), int(t), device=device, dtype=torch.long)
            model_input = torch.cat([image, masks], dim=1)  # concat mask as conditioning
            pred_noise = model(model_input, t_batch)
            image = self.scheduler.step(pred_noise, t, image).prev_sample

        model.train()
        return image.clamp(-1, 1)


# ---------------------------------------------------------------
# Dataset — paired (image, mask), matched by filename
# ---------------------------------------------------------------
class PairedImageMaskDataset(Dataset):
    def __init__(self, root, resolution=RESOLUTION):
        all_paths = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            all_paths.extend(glob.glob(os.path.join(root, "**", ext), recursive=True))

        mask_paths = {os.path.basename(p): p for p in all_paths if "mask" in p.lower()}
        image_paths = {os.path.basename(p): p for p in all_paths if "mask" not in p.lower()}

        # Only keep filenames that exist in BOTH sets — a real pair
        common_names = sorted(set(mask_paths.keys()) & set(image_paths.keys()))
        self.pairs = [(image_paths[n], mask_paths[n]) for n in common_names]
        self.resolution = resolution

        print(f"  Found {len(image_paths)} images, {len(mask_paths)} masks, "
              f"{len(self.pairs)} matched pairs")
        if len(self.pairs) == 0:
            raise RuntimeError(
                f"No matching (image, mask) pairs found under {root}. "
                f"Filenames may not match between the image and mask folders — "
                f"check the actual folder structure with os.listdir()."
            )

    def __len__(self):
        return len(self.pairs)

    def _load_resized(self, path):
        img = Image.open(path).convert("L")
        w, h = img.size
        scale = self.resolution / min(w, h)
        new_w, new_h = round(w * scale), round(h * scale)
        img = img.resize((new_w, new_h), Image.BILINEAR)
        left = (new_w - self.resolution) // 2
        top = (new_h - self.resolution) // 2
        img = img.crop((left, top, left + self.resolution, top + self.resolution))
        return img

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        image = self._load_resized(img_path)
        image_arr = (np.asarray(image).astype(np.float32) / 255.0 - 0.5) / 0.5  # [-1, 1]
        image_tensor = torch.from_numpy(image_arr).unsqueeze(0).contiguous()

        mask = self._load_resized(mask_path)
        mask_arr = np.asarray(mask).astype(np.float32) / 255.0
        mask_arr = (mask_arr > 0.5).astype(np.float32)  # binarize
        mask_arr = mask_arr * 2 - 1  # -> [-1, 1], same range as the image
        mask_tensor = torch.from_numpy(mask_arr).unsqueeze(0).contiguous()

        return image_tensor, mask_tensor


# ---------------------------------------------------------------
# Training
# ---------------------------------------------------------------
def train():
    print("\n" + "=" * 60)
    print("Training CONDITIONAL DDPM on TN3K (image, mask) pairs")
    print("=" * 60)

    if not os.path.isdir(TN3K_ROOT):
        raise RuntimeError(f"TN3K_ROOT not found: {TN3K_ROOT}")

    dataset = PairedImageMaskDataset(TN3K_ROOT, resolution=RESOLUTION)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                             num_workers=2, drop_last=True)

    model = UNet(in_ch=2, out_ch=1).to(DEVICE)
    diffusion = Diffusion()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        epoch_loss = 0.0
        for images, masks in dataloader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            t = torch.randint(0, diffusion.T, (images.shape[0],), device=DEVICE).long()
            noise = torch.randn_like(images)
            noisy_images = diffusion.q_sample(images, t, noise)

            model_input = torch.cat([noisy_images, masks], dim=1)  # mask conditioning, never noised

            optimizer.zero_grad()
            with torch.autocast("cuda"):
                pred_noise = model(model_input, t)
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
    return CKPT_PATH, dataset


# ---------------------------------------------------------------
# Generation — condition on REAL masks, save (synthetic image, real mask) pairs
# ---------------------------------------------------------------
def generate(ckpt_path, dataset, num_images=NUM_GENERATE):
    print(f"\nGenerating {num_images} paired (synthetic image, real mask) samples...")
    diffusion = Diffusion()
    model = UNet(in_ch=2, out_ch=1).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))

    # Sample real masks from the dataset to condition on
    indices = random.sample(range(len(dataset)), min(num_images, len(dataset)))

    batch_size = 25
    saved = 0
    while saved < len(indices):
        batch_indices = indices[saved:saved + batch_size]
        masks = torch.stack([dataset[i][1] for i in batch_indices]).to(DEVICE)

        samples = diffusion.conditional_sample(model, masks, RESOLUTION)
        imgs = ((samples.clamp(-1, 1) + 1) * 127.5).byte().squeeze(1).cpu().numpy()
        masks_out = ((masks.clamp(-1, 1) + 1) * 127.5).byte().squeeze(1).cpu().numpy()

        for i in range(len(batch_indices)):
            n = saved + i + 1
            Image.fromarray(imgs[i], mode="L").save(
                os.path.join(OUTPUT_DIR, f"synthetic_{n:04d}.png"))
            Image.fromarray(masks_out[i], mode="L").save(
                os.path.join(MASK_OUTPUT_DIR, f"synthetic_{n:04d}.png"))  # same filename → matched pair

        saved += len(batch_indices)
        print(f"  {saved}/{len(indices)}")

    del model
    torch.cuda.empty_cache(); gc.collect()
    print(f"✅ {saved} paired samples saved → {OUTPUT_DIR} (images) / {MASK_OUTPUT_DIR} (masks)")


def show_grid():
    files = sorted(os.listdir(OUTPUT_DIR))[:10]
    fig, axes = plt.subplots(2, 10, figsize=(20, 5))
    for i, fname in enumerate(files):
        img = Image.open(os.path.join(OUTPUT_DIR, fname))
        mask = Image.open(os.path.join(MASK_OUTPUT_DIR, fname))
        axes[0][i].imshow(img, cmap="gray"); axes[0][i].axis("off")
        axes[1][i].imshow(mask, cmap="gray"); axes[1][i].axis("off")
    axes[0][0].set_ylabel("Synthetic image", fontsize=9)
    axes[1][0].set_ylabel("Conditioning mask", fontsize=9)
    fig.suptitle("Conditional DDPM — synthetic image (top) + real mask used to condition it (bottom)")
    plt.tight_layout()
    plt.savefig("/kaggle/working/conditional_ddpm_pairs.png", dpi=150)
    plt.show()
    print("✅ Visual grid saved")


if __name__ == "__main__":
    if not os.path.isfile(CKPT_PATH_EXISTING):
        raise RuntimeError(
            f"Checkpoint not found at: {CKPT_PATH_EXISTING}\n"
            f"Add that notebook's output as an input (Add Input -> Notebook "
            f"Output Files), then check os.listdir('/kaggle/input') to confirm the path."
        )
    # Rebuild the dataset just to access real masks to condition on —
    # this is cheap/fast (just listing files), no training happens here.
    print("Loading dataset (for mask access only, no training)...")
    dataset = PairedImageMaskDataset(TN3K_ROOT, resolution=RESOLUTION)
    generate(CKPT_PATH_EXISTING, dataset, NUM_GENERATE)
    show_grid()
    print("\n===== ALL DONE =====")
