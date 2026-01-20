# 자동 마스크 예측 결과를 점검하는 QC 스크립트다.
import os, re, math, random
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================
# Config
# =========================
PAIRS_CSV = "pairs_100.csv"         # id,image,mask
OUT_DIR   = Path("outputs_unet")
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEED = 42
IMG_SIZE = 512        # 학습은 패치로 (원본 2048x1536 유지하면서)
BATCH = 4
EPOCHS = 25
LR = 1e-3

THRESH = 0.5          # pred mask threshold

device = "cuda" if torch.cuda.is_available() else "cpu"

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

# =========================
# Utils: preprocessing
# =========================
def read_gray(path):
    # OpenCV는 BGR. 원본이 green이든 grayscale이든 일단 gray로 통일.
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)
    return img

def norm01(img):
    # robust normalize (밝기 편차 큰 형광 이미지에서 안정적)
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    return img

# =========================
# Dataset: random patches
# =========================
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
            # 혹시라도 작으면 padding
            pad_h = max(0, p - H)
            pad_w = max(0, p - W)
            img = np.pad(img, ((0, pad_h), (0, pad_w)), mode="constant")
            msk = np.pad(msk, ((0, pad_h), (0, pad_w)), mode="constant")
            H, W = img.shape

        y = random.randint(0, H - p)
        x = random.randint(0, W - p)
        return img[y:y+p, x:x+p], msk[y:y+p, x:x+p]

    def _augment(self, img, msk):
        # 가벼운 증강만 (회전/플립)
        if random.random() < 0.5:
            img = np.fliplr(img).copy()
            msk = np.fliplr(msk).copy()
        if random.random() < 0.5:
            img = np.flipud(img).copy()
            msk = np.flipud(msk).copy()
        if random.random() < 0.5:
            # 0/90/180/270
            k = random.randint(0,3)
            img = np.rot90(img, k).copy()
            msk = np.rot90(msk, k).copy()
        return img, msk

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = read_gray(row["image"])
        msk = cv2.imread(str(row["mask"]), cv2.IMREAD_GRAYSCALE)
        if msk is None:
            raise FileNotFoundError(row["mask"])

        # mask는 0/255라고 가정 -> 0/1
        msk = (msk > 127).astype(np.float32)

        # 학습은 "흑백 처리된 입력"으로 진행 (너가 말한 방향)
        x = norm01(img)

        # 패치 크롭
        x, y = self._random_crop(x, msk)
        if self.augment:
            x, y = self._augment(x, y)

        # tensor [1,H,W]
        x = torch.from_numpy(x).unsqueeze(0)
        y = torch.from_numpy(y).unsqueeze(0)
        return x, y

# =========================
# Simple U-Net (light)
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
# Tiled inference (full-res 유지)
# =========================
@torch.no_grad()
def predict_full_mask(model, img_gray, tile=512, overlap=64):
    """
    img_gray: float32 (원본 그레이)
    출력: pred mask (0/1) same size
    """
    model.eval()
    H, W = img_gray.shape
    x = norm01(img_gray)

    step = tile - overlap
    out_prob = np.zeros((H, W), np.float32)
    out_cnt  = np.zeros((H, W), np.float32)

    for y in range(0, H, step):
        for x0 in range(0, W, step):
            y1 = min(y + tile, H)
            x1 = min(x0 + tile, W)
            yy0 = max(0, y1 - tile)
            xx0 = max(0, x1 - tile)

            patch = x[yy0:y1, xx0:x1]
            if patch.shape[0] != tile or patch.shape[1] != tile:
                # pad to tile
                pad_h = tile - patch.shape[0]
                pad_w = tile - patch.shape[1]
                patch = np.pad(patch, ((0,pad_h),(0,pad_w)), mode="constant")

            inp = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
            logit = model(inp)
            prob = torch.sigmoid(logit).squeeze().cpu().numpy()

            prob = prob[:(y1-yy0), :(x1-xx0)]
            out_prob[yy0:y1, xx0:x1] += prob
            out_cnt[yy0:y1, xx0:x1]  += 1.0

    out_prob = out_prob / (out_cnt + 1e-6)
    pred = (out_prob >= THRESH).astype(np.uint8)
    return pred, out_prob

# =========================
# IntDen 계산 (ImageJ 방식)
# =========================
def intden(img_gray, mask01):
    """
    ImageJ IntDen = sum of pixel intensities within ROI
    img_gray: 원본 그레이(float32 or uint16/uint8)
    mask01: 0/1
    """
    roi = img_gray.astype(np.float64) * (mask01.astype(np.float64))
    return float(roi.sum())

def find_bg_box(img_gray, neurite_mask, pad=10, search=25):
    """
    "배경 ROI도 비슷한 크기로" -> neurite bounding box와 동일 크기 box를
    주변(search 범위)에서 mean intensity가 가장 낮은 위치로 자동 선택.
    """
    ys, xs = np.where(neurite_mask > 0)
    H, W = img_gray.shape
    if len(xs) < 10:
        return None  # 마스크가 너무 작으면 실패 처리

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()

    # bbox margin
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(W-1, x1 + pad); y1 = min(H-1, y1 + pad)

    bw = x1 - x0 + 1
    bh = y1 - y0 + 1

    # 주변 후보를 탐색해서 가장 어두운 box를 배경으로 선택
    best = None
    best_mean = 1e18

    for dy in range(-search, search+1, 5):
        for dx in range(-search, search+1, 5):
            xx0 = x0 + dx
            yy0 = y0 + dy
            xx1 = xx0 + bw
            yy1 = yy0 + bh

            if xx0 < 0 or yy0 < 0 or xx1 >= W or yy1 >= H:
                continue

            # neurite와 겹치면 배경으로 부적절
            overlap = neurite_mask[yy0:yy1, xx0:xx1].sum()
            if overlap > 0:
                continue

            patch = img_gray[yy0:yy1, xx0:xx1]
            m = patch.mean()
            if m < best_mean:
                best_mean = m
                best = (xx0, yy0, xx1, yy1)

    return best  # (x0,y0,x1,y1)

def save_qc_overlay(img_gray, neur_mask, bg_box, out_path):
    # QC용: 원본을 보기 좋게 0~255로 스케일
    vis = norm01(img_gray) * 255
    vis = vis.astype(np.uint8)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    # neurite mask contour
    cnts, _ = cv2.findContours((neur_mask*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0,255,0), 2)  # green

    if bg_box is not None:
        x0,y0,x1,y1 = bg_box
        cv2.rectangle(vis, (x0,y0), (x1,y1), (255,0,0), 2)  # blue

    cv2.imwrite(str(out_path), vis)

# =========================
# Train / Validate
# =========================
def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    num = 2*(probs*targets).sum(dim=(2,3)) + eps
    den = (probs+targets).sum(dim=(2,3)) + eps
    dice = 1 - (num/den)
    return dice.mean()

def train_one_epoch(model, loader, optim):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad()
        logit = model(x)
        loss = 0.5*nn.BCEWithLogitsLoss()(logit, y) + 0.5*dice_loss(logit, y)
        loss.backward()
        optim.step()
        total += loss.item()
    return total/ max(1, len(loader))

@torch.no_grad()
def valid_one_epoch(model, loader):
    model.eval()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logit = model(x)
        loss = 0.5*nn.BCEWithLogitsLoss()(logit, y) + 0.5*dice_loss(logit, y)
        total += loss.item()
    return total/ max(1, len(loader))

# =========================
# Main
# =========================
def main():
    df = pd.read_csv(PAIRS_CSV)
    print("[INFO] paired:", len(df))

    # split
    ids = df["id"].tolist()
    random.shuffle(ids)
    n_val = max(1, int(len(ids)*0.2))
    val_ids = set(ids[:n_val])
    train_df = df[~df["id"].isin(val_ids)].copy()
    val_df   = df[df["id"].isin(val_ids)].copy()
    print("[INFO] train:", len(train_df), "val:", len(val_df))

    train_ds = PatchSegDataset(train_df, patch=IMG_SIZE, augment=True)
    val_ds   = PatchSegDataset(val_df, patch=IMG_SIZE, augment=False)
    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_ld   = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    model = UNet().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=LR)

    best = 1e18
    ckpt_path = OUT_DIR / "best_unet.pt"

    for ep in range(1, EPOCHS+1):
        tr = train_one_epoch(model, train_ld, optim)
        va = valid_one_epoch(model, val_ld)
        print(f"[EPOCH {ep:03d}] train_loss={tr:.4f}  val_loss={va:.4f}")

        if va < best:
            best = va
            torch.save(model.state_dict(), ckpt_path)
            print("[INFO] saved:", ckpt_path)

    # -------- Inference + IntDen --------
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    results = []

    qc_dir = OUT_DIR / "qc"
    qc_dir.mkdir(exist_ok=True, parents=True)

    for _, row in df.iterrows():
        _id = row["id"]
        img_p = row["image"]
        msk_p = row["mask"]

        img_gray = read_gray(img_p)  # 원본 그레이 (정량도 이걸로!)
        pred_mask, prob = predict_full_mask(model, img_gray, tile=512, overlap=64)

        # neurite IntDen
        neur_intden = intden(img_gray, pred_mask)

        # bg box 자동 선택 -> bg mask 생성 -> IntDen
        bg_box = find_bg_box(img_gray, pred_mask, pad=10, search=60)
        if bg_box is None:
            bg_intden = np.nan
        else:
            x0,y0,x1,y1 = bg_box
            bg_mask = np.zeros_like(pred_mask, dtype=np.uint8)
            bg_mask[y0:y1, x0:x1] = 1
            bg_intden = intden(img_gray, bg_mask)

        value = neur_intden - bg_intden if (bg_intden == bg_intden) else np.nan

        results.append({
            "id": _id,
            "image": img_p,
            "pred_neurite_intden": neur_intden,
            "bg_intden": bg_intden,
            "final_intden_minus_bg": value
        })

        # QC 저장 (초록=뉴런, 파랑=BG 박스)
        save_qc_overlay(img_gray, pred_mask, bg_box, qc_dir / f"{_id}_qc.png")

    out_csv = OUT_DIR / "intden_results.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print("[DONE] saved:", out_csv)
    print("[DONE] qc folder:", qc_dir.resolve())

if __name__ == "__main__":
    main()
