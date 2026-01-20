# src/06-2_finetune_unet_ohda.py
import random
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================
# CONFIG
# =========================
BASE = Path("/Users/admin/c.elegans")

PAIRS_CSV = BASE / "outputs/pairs_add_ohda.csv"
CKPT_IN   = Path("/Users/admin/c.elegans/outputs/2st test/outputs_unet/best_unet.pt")
OUT_DIR   = Path("/Users/admin/c.elegans/outputs/2st test/outputs_unet")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_OUT  = OUT_DIR / "best_unet_ft_ohda.pt"

SEED   = 42
PATCH  = 512
BATCH  = 4
EPOCHS = 12            # 10~15 추천
LR     = 3e-4          # 파인튜닝은 낮게
NUM_WORKERS = 0

device = "cuda" if torch.cuda.is_available() else "cpu"

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

# =========================
# Utils
# =========================
def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)

def norm01(img):
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)

class PatchSegDataset(Dataset):
    def __init__(self, df, patch=512, augment=True):
        self.df = df.reset_index(drop=True)
        self.patch = patch
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def _random_crop(self, img, msk):
        H, W = img.shape
        p = self.patch
        if H < p or W < p:
            pad_h = max(0, p - H)
            pad_w = max(0, p - W)
            img = np.pad(img, ((0, pad_h), (0, pad_w)), mode="constant")
            msk = np.pad(msk, ((0, pad_h), (0, pad_w)), mode="constant")
            H, W = img.shape
        y = random.randint(0, H - p)
        x = random.randint(0, W - p)
        return img[y:y+p, x:x+p], msk[y:y+p, x:x+p]

    def _augment(self, img, msk):
        if random.random() < 0.5:
            img = np.fliplr(img).copy()
            msk = np.fliplr(msk).copy()
        if random.random() < 0.5:
            img = np.flipud(img).copy()
            msk = np.flipud(msk).copy()
        if random.random() < 0.5:
            k = random.randint(0, 3)
            img = np.rot90(img, k).copy()
            msk = np.rot90(msk, k).copy()
        return img, msk

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = read_gray(row["image"])
        msk = cv2.imread(str(row["mask"]), cv2.IMREAD_GRAYSCALE)
        if msk is None:
            raise FileNotFoundError(row["mask"])
        msk = (msk > 127).astype(np.float32)

        x = norm01(img)
        x, y = self._random_crop(x, msk)
        if self.augment:
            x, y = self._augment(x, y)

        x = torch.from_numpy(x).unsqueeze(0)  # [1,H,W]
        y = torch.from_numpy(y).unsqueeze(0)
        return x, y

# =========================
# Model (same as before)
# =========================
def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        self.enc1 = conv_block(in_ch, base)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = conv_block(base, base*2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = conv_block(base*2, base*4)
        self.pool3 = nn.MaxPool2d(2)

        self.mid = conv_block(base*4, base*8)

        self.up3 = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3 = conv_block(base*8, base*4)
        self.up2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = conv_block(base*4, base*2)
        self.up1 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1 = conv_block(base*2, base)

        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        m  = self.mid(self.pool3(e3))

        d3 = self.up3(m)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.out(d1)

# =========================
# Loss
# =========================
def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    num = 2*(probs*targets).sum(dim=(2,3)) + eps
    den = (probs+targets).sum(dim=(2,3)) + eps
    return (1 - (num/den)).mean()

def train_one_epoch(model, loader, optim):
    model.train()
    total = 0.0
    bce = nn.BCEWithLogitsLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad()
        logit = model(x)
        loss = 0.5*bce(logit, y) + 0.5*dice_loss(logit, y)
        loss.backward()
        optim.step()
        total += loss.item()
    return total / max(1, len(loader))

@torch.no_grad()
def valid_one_epoch(model, loader):
    model.eval()
    total = 0.0
    bce = nn.BCEWithLogitsLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logit = model(x)
        loss = 0.5*bce(logit, y) + 0.5*dice_loss(logit, y)
        total += loss.item()
    return total / max(1, len(loader))

# =========================
# Main
# =========================
def main():
    if not PAIRS_CSV.exists():
        raise FileNotFoundError(f"pairs csv not found: {PAIRS_CSV}")
    if not CKPT_IN.exists():
        raise FileNotFoundError(f"base ckpt not found: {CKPT_IN}")

    df = pd.read_csv(PAIRS_CSV)
    print("[INFO] pairs:", len(df))

    # split (20% val)
    ids = df["id"].tolist()
    random.shuffle(ids)
    n_val = max(1, int(len(ids) * 0.2))
    val_ids = set(ids[:n_val])

    train_df = df[~df["id"].isin(val_ids)].copy()
    val_df   = df[df["id"].isin(val_ids)].copy()
    print("[INFO] train:", len(train_df), "val:", len(val_df))

    train_ds = PatchSegDataset(train_df, patch=PATCH, augment=True)
    val_ds   = PatchSegDataset(val_df, patch=PATCH, augment=False)

    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS)
    val_ld   = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS)

    model = UNet().to(device)
    model.load_state_dict(torch.load(CKPT_IN, map_location=device))
    print("[INFO] loaded base:", CKPT_IN)
    print("[INFO] device:", device)

    optim = torch.optim.Adam(model.parameters(), lr=LR)

    best = 1e18
    for ep in range(1, EPOCHS + 1):
        tr = train_one_epoch(model, train_ld, optim)
        va = valid_one_epoch(model, val_ld)
        print(f"[EPOCH {ep:03d}] train_loss={tr:.4f}  val_loss={va:.4f}")

        if va < best:
            best = va
            torch.save(model.state_dict(), CKPT_OUT)
            print("[INFO] saved:", CKPT_OUT)

    print("\n[DONE] finetuned saved:", CKPT_OUT)

if __name__ == "__main__":
    main()
