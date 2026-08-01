# =============================================================
# Thyroid Ultrasound — Generate from an already-trained checkpoint
# No training here — just loads thyroid_ddpm.pt and generates images.
# =============================================================

import subprocess
subprocess.run(["pip", "uninstall", "-y", "-q", "torchvision"], check=False)

import os, math, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from diffusers import DDPMScheduler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Checkpoint path is resolved automatically below — tries the same-session
# path first, then the last known Notebook Output path, then searches.
import glob

# Tries several likely locations, in order, so you don't have to manually
# figure out which one applies to your current session:
CANDIDATE_PATHS = [
    "/kaggle/working/thyroid_ddpm.pt",  # same live session as training
    "/kaggle/input/notebooks/hibagargouri6/notebookd0291fd02e/thyroid_ddpm.pt",  # last known Notebook Output path
]

def resolve_checkpoint_path():
    for path in CANDIDATE_PATHS:
        if os.path.isfile(path):
            print(f"Found checkpoint at: {path}")
            return path

    # Fallback: search anywhere under /kaggle/input for it
    matches = glob.glob("/kaggle/input/**/thyroid_ddpm.pt", recursive=True)
    if matches:
        print(f"Found checkpoint via search at: {matches[0]}")
        return matches[0]

    raise RuntimeError(
        "Could not find thyroid_ddpm.pt anywhere under /kaggle/working or "
        "/kaggle/input. Make sure the notebook that trained it is attached "
        "as an input (Add Input -> Notebook Output Files), then check "
        "os.listdir('/kaggle/input') to confirm the exact path."
    )

CKPT_PATH = resolve_checkpoint_path()

RESOLUTION = 128
TIMESTEPS = 1000
NUM_GENERATE = 200
OUTPUT_DIR = "/kaggle/working/thyroid_synthetic"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---- U-Net (must match training exactly) ----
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
    def __init__(self, in_ch=1, base_ch=64, time_dim=256):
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


class Diffusion:
    def __init__(self, timesteps=TIMESTEPS, device=DEVICE):
        self.T = timesteps
        self.scheduler = DDPMScheduler(
            num_train_timesteps=timesteps, beta_schedule="squaredcos_cap_v2",
            clip_sample=True, clip_sample_range=1.0, prediction_type="epsilon",
        )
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


def generate(ckpt_path, num_images=NUM_GENERATE):
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(
            f"Checkpoint not found at: {ckpt_path}\n"
            f"Run os.listdir('/kaggle/input') to find where it's actually mounted, "
            f"then update CKPT_PATH."
        )
    print(f"Loading checkpoint from {ckpt_path}...")
    diffusion = Diffusion()
    model = UNet(in_ch=1).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))

    print(f"Generating {num_images} images...")
    batch_size = 25
    saved = 0
    while saved < num_images:
        n = min(batch_size, num_images - saved)
        samples = diffusion.ancestral_sample(model, n, RESOLUTION)
        imgs = ((samples.clamp(-1, 1) + 1) * 127.5).byte().squeeze(1).cpu().numpy()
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
    fig.suptitle("Thyroid Ultrasound DDPM (grayscale, TN3K + DDTI)", fontsize=12)
    plt.tight_layout()
    plt.savefig("/kaggle/working/thyroid_ddpm_results.png", dpi=150)
    plt.show()
    print("✅ Visual grid saved")


if __name__ == "__main__":
    generate(CKPT_PATH, NUM_GENERATE)
    show_grid()
    print("\n===== ALL DONE =====")
