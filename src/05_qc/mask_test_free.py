# 수동/자유 마스크 테스트용 QC 스크립트다.
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

## 초기에 만든 마스크 30장으로 테스트

# =========================
# Config
# =========================
PROJECT_DIR = Path(".")               # 현재 작업 폴더가 c.elegans라고 가정
DATA_DIR = PROJECT_DIR / "datasets"
IMAGES_DIR = DATA_DIR / "images"
MASKS_DIR  = DATA_DIR / "masks"

RUN_DIR = PROJECT_DIR / "runs"
PRED_DIR = RUN_DIR / "preds"
RUN_DIR.mkdir(exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
IMG_SIZE = 256       # 빠른 테스트용(원본이 크면 리사이즈)
BATCH_SIZE = 4
EPOCHS = 30          # 70~100이면 데이터 적어서 epoch 좀 돌려도 됨
LR = 1e-3
VAL_RATIO = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

# =========================
# Helpers: list paired ids
# =========================
def get_paired_ids(images_dir: Path, masks_dir: Path):
    """
    images: {id}.jpg
    masks:  {id}_Mask.png
    """
    mask_files = sorted(masks_dir.glob("*_Mask.png"))
    ids = []

    for m in mask_files:
        stem = m.stem          # e.g. "70_Mask"
        if not stem.endswith("_Mask"):
            continue
        id_str = stem[:-5]     # "_Mask" 제거
        img_path = images_dir / f"{id_str}.jpg"
        if img_path.exists():
            ids.append(id_str)

    return ids


paired_ids = get_paired_ids(IMAGES_DIR, MASKS_DIR)
if len(paired_ids) == 0:
    raise RuntimeError("매칭되는 (image, mask) 쌍이 하나도 없습니다. 파일명을 다시 확인하세요.")

print(f"[INFO] Found paired samples: {len(paired_ids)}")
print(f"[INFO] Example ids: {paired_ids[:5]}")

# train/val split
random.shuffle(paired_ids)
val_n = max(1, int(len(paired_ids) * VAL_RATIO))
val_ids = paired_ids[:val_n]
train_ids = paired_ids[val_n:]

print(f"[INFO] Train: {len(train_ids)}, Val: {len(val_ids)}")

# =========================
# Dataset
# =========================
class NeuronSegDataset(Dataset):
    def __init__(self, ids, images_dir, masks_dir, img_size=256):
        self.ids = ids
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.img_size = img_size

    def __len__(self):
        return len(self.ids)

    def _load_gray(self, path: Path):
        # grayscale float [0,1]
        img = Image.open(path).convert("L").resize((self.img_size, self.img_size), resample=Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        return arr

    def _load_mask(self, path: Path):
        # mask grayscale -> binary {0,1}
        m = Image.open(path).convert("L").resize((self.img_size, self.img_size), resample=Image.NEAREST)
        arr = np.array(m, dtype=np.float32)
        # threshold: >0 => 1
        arr = (arr > 0).astype(np.float32)
        return arr

    def __getitem__(self, idx):
        id_str = self.ids[idx]
        img_path = self.images_dir / f"{id_str}.jpg"
        mask_path = self.masks_dir / f"{id_str}_Mask.png"

        img = self._load_gray(img_path)   # (H,W)
        mask = self._load_mask(mask_path) # (H,W)

        # add channel dim -> (1,H,W)
        img_t = torch.from_numpy(img).unsqueeze(0)
        mask_t = torch.from_numpy(mask).unsqueeze(0)

        return img_t, mask_t, id_str

train_ds = NeuronSegDataset(train_ids, IMAGES_DIR, MASKS_DIR, IMG_SIZE)
val_ds   = NeuronSegDataset(val_ids, IMAGES_DIR, MASKS_DIR, IMG_SIZE)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

# =========================
# Simple U-Net (tiny)
# =========================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class UNetTiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = DoubleConv(1, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(128, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = DoubleConv(64, 32)

        self.out = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        b  = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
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
# Loss: BCE + Dice
# =========================
def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    num = 2 * (probs * targets).sum(dim=(2,3))
    den = (probs + targets).sum(dim=(2,3)) + eps
    dice = 1 - (num / den)
    return dice.mean()

bce = nn.BCEWithLogitsLoss()

def loss_fn(logits, targets):
    return 0.5 * bce(logits, targets) + 0.5 * dice_loss(logits, targets)

# =========================
# Train / Val
# =========================
model = UNetTiny().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)

best_val = 1e9
best_path = RUN_DIR / "best_unet_tiny.pth"

for epoch in range(1, EPOCHS + 1):
    model.train()
    tr_losses = []
    for x, y, _ in train_loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        opt.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
        tr_losses.append(loss.item())

    model.eval()
    va_losses = []
    with torch.no_grad():
        for x, y, _ in val_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x)
            loss = loss_fn(logits, y)
            va_losses.append(loss.item())

    tr = float(np.mean(tr_losses))
    va = float(np.mean(va_losses))
    print(f"Epoch {epoch:03d} | train {tr:.4f} | val {va:.4f}")

    if va < best_val:
        best_val = va
        torch.save(model.state_dict(), best_path)

print(f"[INFO] Best model saved to: {best_path}")

# =========================
# Inference: save predicted masks for val set
# =========================
model.load_state_dict(torch.load(best_path, map_location=DEVICE))
model.eval()

def save_pred_mask(img_t, out_path: Path, thr=0.5):
    with torch.no_grad():
        logits = model(img_t.to(DEVICE))
        probs = torch.sigmoid(logits).cpu().numpy()[0,0]  # (H,W)
    pred = (probs >= thr).astype(np.uint8) * 255
    Image.fromarray(pred).save(out_path)

# val 예측 저장
for x, _, id_str in val_loader:
    out_path = PRED_DIR / f"{id_str[0]}_pred.png"
    save_pred_mask(x, out_path)

print(f"[INFO] Saved val predictions to: {PRED_DIR}")
