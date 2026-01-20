import os
from pathlib import Path
import numpy as np
from PIL import Image

import torch
import torch.nn as nn

# -------------------------
# 모델 정의 (학습과 동일해야 함)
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
# 설정 (너 폴더 구조에 맞춤)
# -------------------------
PROJECT_ROOT = Path(".")  # c.elegans 루트에서 실행 가정

# ✅ 여기 모델 경로만 바꾸면 됨
MODEL_PATH = Path("/Users/admin/c.elegans/outputs/2st test/outputs_unet/best_unet_ft_ohda.pt")

CTRL_DIR = PROJECT_ROOT / "datasets" / "labeled_images" / "ctrl"
OHDA_DIR = PROJECT_ROOT / "datasets" / "labeled_images" / "ohda"

OUT_DIR = PROJECT_ROOT / "outputs" / "infer_A_head30"
OUT_MASK_DIR = OUT_DIR / "masks"
OUT_OVERLAY_DIR = OUT_DIR / "overlays"

IMG_SIZE = 512
THRESH = 0.5
HEAD_FRAC = 0.30  # ✅ 앞 30%

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# 유틸
# -------------------------
def load_image_as_tensor(img_path, size=512):
    # UNet in_ch=1 이므로 1채널로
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

def head_from_worm_mask(worm_mask01: np.ndarray, head_frac: float = 0.30) -> np.ndarray:
    """
    worm_mask01: HxW (0/1)
    head_frac: 앞쪽 몇 %를 head ROI로 쓸지
    """
    ys, xs = np.where(worm_mask01 > 0)
    if len(xs) < 50:
        return worm_mask01.astype(np.uint8)

    coords = np.stack([xs, ys], axis=1).astype(np.float32)  # (N,2) (x,y)
    center = coords.mean(axis=0, keepdims=True)
    X = coords - center

    cov = (X.T @ X) / max(len(X) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    v = eigvecs[:, np.argmax(eigvals)]  # 주축 벡터

    proj = X @ v  # (N,)

    # head를 proj가 큰 쪽으로 정의
    thr = np.quantile(proj, 1.0 - head_frac)
    head_coords = coords[proj >= thr]

    head_mask = np.zeros_like(worm_mask01, dtype=np.uint8)
    head_mask[head_coords[:, 1].astype(int), head_coords[:, 0].astype(int)] = 1
    return head_mask

# -------------------------
# 모델 로드
# -------------------------
def load_model(model_path):
    ckpt = torch.load(model_path, map_location="cpu")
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
def infer_prob(model, img_tensor: torch.Tensor):
    model.eval()
    img_tensor = img_tensor.to(DEVICE)

    logits = model(img_tensor)
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)

    prob = torch.sigmoid(logits)
    prob = prob.squeeze().detach().cpu().numpy().astype(np.float32)  # HxW
    return prob

def run_group(group_name: str, group_dir: Path, model, limit=50):
    # 폴더 내 이미지 자동 수집
    img_list = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"):
        img_list.extend(group_dir.glob(ext))
    img_list = sorted(img_list)[:limit]

    if len(img_list) == 0:
        print(f"[ERROR] No images found in: {group_dir}")
        return

    print(f"[{group_name}] Found {len(img_list)} images. Running first {len(img_list)}...")

    for idx, img_path in enumerate(img_list, start=1):
        img_t = load_image_as_tensor(img_path, IMG_SIZE)

        prob = infer_prob(model, img_t)
        base_mask01 = (prob >= THRESH).astype(np.uint8)          # 모델이 잡은 영역(현재는 웜/형광 포함)
        head_mask01 = head_from_worm_mask(base_mask01, HEAD_FRAC) # ✅ 앞 30%만

        out_mask_path = OUT_MASK_DIR / group_name / f"{idx:02d}_{img_path.stem}_head30_mask.png"
        out_overlay_path = OUT_OVERLAY_DIR / group_name / f"{idx:02d}_{img_path.stem}_head30_overlay.png"
        out_mask_path.parent.mkdir(parents=True, exist_ok=True)
        out_overlay_path.parent.mkdir(parents=True, exist_ok=True)

        save_mask_png(head_mask01, out_mask_path)
        save_overlay(img_path, head_mask01, out_overlay_path)

        stats = mask_pixel_stats(head_mask01)
        print(f"[{group_name}] {idx:02d}  {img_path.name}  head_area_px={stats['mask_area_px']}")

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("CTRL_DIR:", CTRL_DIR, "exists:", CTRL_DIR.exists())
    print("OHDA_DIR:", OHDA_DIR, "exists:", OHDA_DIR.exists())

    print("Loading model:", MODEL_PATH)
    model = load_model(MODEL_PATH).to(DEVICE)
    print("Loaded. First weight:", next(model.parameters()).shape)

    print("\nRunning CTRL...")
    run_group("ctrl", CTRL_DIR, model, limit=50)

    print("\nRunning OHDA...")
    run_group("ohda", OHDA_DIR, model, limit=50)

    print("\nDone.")
    print("Saved masks:", OUT_MASK_DIR)
    print("Saved overlays:", OUT_OVERLAY_DIR)

if __name__ == "__main__":
    main()
