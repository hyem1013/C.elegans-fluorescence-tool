# 추가학습 모델로 ctrl/6ohda 이미지 마스크를 생성한다.
import os
from pathlib import Path
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# 모델 정의 (필수)
# -------------------------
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

# -------------------------
# 설정
# -------------------------
PROJECT_ROOT = Path(".")  # c.elegans 폴더에서 실행 가정
MODEL_PATH = Path("/Users/admin/c.elegans/outputs/2st test/outputs_unet/best_unet_ft_ohda.pt")

CTRL_DIR = PROJECT_ROOT / "datasets" / "labeled_images" / "ctrl"
OHDA_DIR = PROJECT_ROOT / "datasets" / "labeled_images" / "ohda"

OUT_DIR = PROJECT_ROOT / "outputs" / "infer_test_1to50"
OUT_MASK_DIR = OUT_DIR / "masks"
OUT_OVERLAY_DIR = OUT_DIR / "overlays"

CTRL_FNAME_FMT = "ctrl_{:03d}.jpg"   # ctrl_001.jpg 규칙
OHDA_FNAME_FMT = "6_{:03d}.jpg"   # 6_001.jpg 규칙
IMG_SIZE = 512
THRESH = 0.5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# 유틸
# -------------------------
def load_image_as_tensor(img_path, size=512):
    # ✅ UNet in_ch=1이므로 반드시 1채널
    img = Image.open(img_path).convert("L")
    if size is not None:
        img = img.resize((size, size), Image.BILINEAR)

    arr = np.array(img).astype(np.float32) / 255.0   # (H, W)
    arr = arr[None, ...]                             # (1, H, W)
    t = torch.from_numpy(arr).unsqueeze(0)           # (1, 1, H, W)
    return t

def save_mask_png(mask01: np.ndarray, out_path: Path):
    out = (mask01 * 255).astype(np.uint8)
    Image.fromarray(out).save(out_path)

def save_overlay(img_path: Path, mask01: np.ndarray, out_path: Path, alpha: float = 0.45):
    img = Image.open(img_path).convert("RGB").resize((mask01.shape[1], mask01.shape[0]), Image.BILINEAR)
    img_arr = np.array(img).astype(np.float32)

    overlay = img_arr.copy()
    overlay[..., 0] = np.clip(overlay[..., 0] + mask01 * 255 * alpha, 0, 255)

    overlay = overlay.astype(np.uint8)
    Image.fromarray(overlay).save(out_path)

def mask_pixel_stats(mask01: np.ndarray):
    return {"mask_area_px": int(mask01.sum())}

# -------------------------
# 모델 로드
# -------------------------
def load_model(model_path):
    ckpt = torch.load(model_path, map_location="cpu")

    # ✅ ckpt가 {"model": ...} 형태일 때도 대응
    if isinstance(ckpt, dict) and "model" in ckpt:
        ckpt = ckpt["model"]

    model = UNet(in_ch=1, out_ch=1, base=32)
    model.load_state_dict(ckpt)
    model.eval()
    return model

# -------------------------
# 추론
# -------------------------
@torch.no_grad()
def infer_one(model, img_tensor: torch.Tensor):
    model.eval()
    img_tensor = img_tensor.to(DEVICE)

    logits = model(img_tensor)
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)

    prob = torch.sigmoid(logits)
    mask = (prob >= THRESH).float()
    mask01 = mask.squeeze().cpu().numpy().astype(np.uint8)
    return mask01

def run_group(group_name: str, group_dir: Path, model, fname_fmt: str):
    for i in range(1, 51):
        img_path = group_dir / fname_fmt.format(i)
        if not img_path.exists():
            print(f"[SKIP] {img_path} not found")
            continue

        img_t = load_image_as_tensor(img_path, IMG_SIZE)
        mask01 = infer_one(model, img_t)

        out_mask_path = OUT_MASK_DIR / group_name / f"{i}_mask.png"
        out_overlay_path = OUT_OVERLAY_DIR / group_name / f"{i}_overlay.png"
        out_mask_path.parent.mkdir(parents=True, exist_ok=True)
        out_overlay_path.parent.mkdir(parents=True, exist_ok=True)

        save_mask_png(mask01, out_mask_path)
        save_overlay(img_path, mask01, out_overlay_path)

        stats = mask_pixel_stats(mask01)
        print(f"[{group_name}] {i:02d}  mask_area_px={stats['mask_area_px']}")

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading model:", MODEL_PATH)
    model = load_model(MODEL_PATH).to(DEVICE)
    print("Loaded. First weight:", next(model.parameters()).shape)

    print("Running ctrl 1~50...")
    run_group("ctrl", CTRL_DIR, model, CTRL_FNAME_FMT)

    print("Running 6ohda 1~50...")
    run_group("6ohda", OHDA_DIR, model, OHDA_FNAME_FMT)

    print("\nDone.")
    print("Saved masks:", OUT_MASK_DIR)
    print("Saved overlays:", OUT_OVERLAY_DIR)

if __name__ == "__main__":
    main()
