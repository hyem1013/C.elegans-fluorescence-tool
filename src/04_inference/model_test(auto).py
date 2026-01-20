# 학습된 모델로 추론하고 정량 지표/ QC를 저장한다.
import os
import math
import random
from pathlib import Path
from typing import Tuple, Optional, List, Dict

import numpy as np
import pandas as pd
import cv2

import torch
import torch.nn as nn


# =========================
# CONFIG (필요시 여기만 수정)
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 1) 학습된 모델 가중치
MODEL_CKPT = "/Users/admin/c.elegans/outputs_unet/best_unet.pt"  # 너 환경에 맞게 수정

# 2) 분류된 이미지 폴더
DATA_ROOT = "/Users/admin/c.elegans/datasets/labeled_images"
CTRL_DIR = os.path.join(DATA_ROOT, "ctrl")  # 혹시 폴더명이 ctrl이면 바꿔줘
OHDA_DIR = os.path.join(DATA_ROOT, "ohda")   # 혹시 폴더명이 ohda면 바꿔줘

# 3) 결과 저장 폴더
OUT_DIR = "/Users/admin/c.elegans/outputs/infer_test_ctrl_ohda"
QC_DIR = os.path.join(OUT_DIR, "qc")
Path(QC_DIR).mkdir(parents=True, exist_ok=True)

# 4) 테스트 개수
N_PER_GROUP = 20

# 5) U-Net 추론 타일 설정 (원본 해상도 유지)
TILE = 512
OVERLAP = 64
THRESH = 0.5

# 6) BG 샘플링 설정
BG_TRIALS = 30          # 몇 번 샘플링해서 "제일 어두운" BG 선택할지
BG_SEED_BASE = 42       # 이미지마다 seed 달라지게 base로 사용
HALO_KERNEL = 31        # ROI 주변 BG 제외(halo)용 dilation 커널 크기

# 7) QC 점 표시 제한(너무 많으면 파일이 무거워짐)
MAX_BG_POINTS_DRAW = 6000

# =========================
# Utils
# =========================
def read_gray(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)

def norm01(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)

def list_images(folder: str) -> List[str]:
    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    paths = []
    for p in sorted(Path(folder).glob("*")):
        if p.suffix.lower() in exts and p.is_file():
            paths.append(str(p))
    return paths

def intden_mask(img_gray: np.ndarray, mask01: np.ndarray) -> float:
    # ImageJ IntDen = sum within ROI
    return float((img_gray.astype(np.float64) * mask01.astype(np.float64)).sum())

def intden_from_points(img_gray: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> float:
    return float(img_gray[ys, xs].astype(np.float64).sum())

# =========================
# Worm mask (배경 후보 만들기)
# =========================
def build_worm_mask(img_gray: np.ndarray) -> np.ndarray:
    """
    "웜이 있는 영역"을 대략적으로 잡는 마스크(0/1).
    목적: BG 후보에서 웜 부분을 제외하기 위함.
    """
    x = (norm01(img_gray) * 255).astype(np.uint8)

    # 약간 blur -> threshold 안정화
    x_blur = cv2.GaussianBlur(x, (5, 5), 0)

    # Otsu로 웜+밝은 구조물 검출
    _, th = cv2.threshold(x_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 작은 잡음 제거/구멍 메우기
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)

    worm_mask01 = (th > 0).astype(np.uint8)
    return worm_mask01

# =========================
# BG sampling (ROI 면적만큼)
# =========================
def find_bg_box_minmean(
    img_gray: np.ndarray,
    bg_candidates_mask01: np.ndarray,
    roi_area: int,
    step: int = 10
) -> Optional[Tuple[int, int, int, int, int]]:
    """
    웜 없는 영역(bg_candidates_mask01==1)에서 roi_area에 대응되는 정사각 박스 중
    평균 intensity가 가장 낮은 박스를 찾는다.
    return: (x0, y0, x1, y1, side) with x1/y1 exclusive
    """
    if roi_area <= 0:
        return None

    H, W = img_gray.shape
    side = int(math.ceil(math.sqrt(roi_area)))
    if side <= 0 or side > H or side > W:
        return None

    best = None
    best_mean = 1e18

    for y0 in range(0, H - side + 1, step):
        for x0 in range(0, W - side + 1, step):
            y1 = y0 + side
            x1 = x0 + side

            patch_mask = bg_candidates_mask01[y0:y1, x0:x1]
            if np.any(patch_mask == 0):
                continue

            patch = img_gray[y0:y1, x0:x1]
            m = float(patch.mean())
            if m < best_mean:
                best_mean = m
                best = (x0, y0, x1, y1, side)

    return best

def pick_A_pixels_inside_box(
    img_gray: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    A: int,
    seed: int = 42
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """
    박스 내부에서 A개 픽셀을 랜덤 선택해 BG 평균 계산.
    return: (ys, xs, mean) or (None, None, nan)
    """
    if A <= 0:
        return None, None, float("nan")

    h = max(0, y1 - y0)
    w = max(0, x1 - x0)
    n = h * w
    if n < A:
        return None, None, float("nan")

    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=A, replace=False)
    ys = (idx // w) + y0
    xs = (idx % w) + x0
    vals = img_gray[ys, xs].astype(np.float64)
    return ys, xs, float(vals.mean())

def pick_bg_pixels_same_area(
    img_gray: np.ndarray,
    bg_candidates_mask01: np.ndarray,
    roi_area: int,
    trials: int = 30,
    seed: int = 42
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """
    bg_candidates_mask01: 1이면 배경 후보 픽셀
    roi_area: ROI 픽셀 개수
    trials: 샘플 여러 번 뽑아 가장 어두운(평균 최소) 샘플 채택
    return: (ys, xs, best_mean) or (None,None,nan)
    """
    rng = np.random.default_rng(seed)
    ys, xs = np.where(bg_candidates_mask01 > 0)
    n = len(xs)

    if roi_area <= 0 or n < roi_area:
        return None, None, float("nan")

    best_ys = None
    best_xs = None
    best_mean = 1e18

    for _ in range(trials):
        idx = rng.choice(n, size=roi_area, replace=False)
        ysel = ys[idx]
        xsel = xs[idx]
        vals = img_gray[ysel, xsel].astype(np.float64)
        m = float(vals.mean())
        if m < best_mean:
            best_mean = m
            best_ys, best_xs = ysel, xsel

    return best_ys, best_xs, best_mean

# =========================
# QC overlay
# =========================
def save_qc_overlay_points(
    img_gray: np.ndarray,
    neur_mask01: np.ndarray,
    ys_bg: Optional[np.ndarray],
    xs_bg: Optional[np.ndarray],
    out_path: str,
    max_points: int = 6000
):
    vis = (norm01(img_gray) * 255).astype(np.uint8)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    # neurite contour green
    cnts, _ = cv2.findContours((neur_mask01 * 255).astype(np.uint8),
                              cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)

    # BG points blue
    if ys_bg is not None and xs_bg is not None and len(xs_bg) > 0:
        n = len(xs_bg)
        if n > max_points:
            idx = np.random.choice(n, size=max_points, replace=False)
            ys = ys_bg[idx]
            xs = xs_bg[idx]
        else:
            ys, xs = ys_bg, xs_bg
        vis[ys, xs] = (255, 0, 0)

    cv2.imwrite(out_path, vis)

def save_qc_overlay_box(
    img_gray: np.ndarray,
    neur_mask01: np.ndarray,
    bg_box: Optional[Tuple[int, int, int, int, int]],
    out_path: str
):
    vis = (norm01(img_gray) * 255).astype(np.uint8)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    # neurite contour green
    cnts, _ = cv2.findContours((neur_mask01 * 255).astype(np.uint8),
                              cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)

    if bg_box is not None:
        x0, y0, x1, y1, _side = bg_box
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (255, 0, 0), 2)

    cv2.imwrite(out_path, vis)

# =========================
# Simple U-Net (훈련 코드와 동일)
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
def predict_full_mask(model: nn.Module, img_gray: np.ndarray, tile=512, overlap=64) -> Tuple[np.ndarray, np.ndarray]:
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
                pad_h = tile - patch.shape[0]
                pad_w = tile - patch.shape[1]
                patch = np.pad(patch, ((0, pad_h), (0, pad_w)), mode="constant")

            inp = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(DEVICE)
            logit = model(inp)
            prob = torch.sigmoid(logit).squeeze().cpu().numpy()

            prob = prob[:(y1-yy0), :(x1-xx0)]
            out_prob[yy0:y1, xx0:x1] += prob
            out_cnt[yy0:y1, xx0:x1]  += 1.0

    out_prob = out_prob / (out_cnt + 1e-6)
    pred = (out_prob >= THRESH).astype(np.uint8)
    return pred, out_prob

# =========================
# Welch t-test (scipy 없이)
# =========================
def welch_ttest(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return {"t": np.nan, "df": np.nan, "p_approx": np.nan}

    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)

    t = (ma - mb) / math.sqrt(va/na + vb/nb + 1e-12)
    df = (va/na + vb/nb)**2 / ((va**2)/((na**2)*(na-1)+1e-12) + (vb**2)/((nb**2)*(nb-1)+1e-12) + 1e-12)

    # p-value를 정확히 계산하려면 t분포 CDF 필요(=scipy). 여기선 근사:
    # df가 충분히 크면 정규근사 사용
    # p ≈ 2*(1 - Phi(|t|))
    from math import erf, sqrt
    z = abs(t)
    p_approx = 2.0 * (1.0 - 0.5 * (1.0 + erf(z / sqrt(2.0))))
    return {"t": float(t), "df": float(df), "p_approx": float(p_approx)}

# =========================
# Main pipeline
# =========================
def quantify_one_image(model: nn.Module, img_path: str, group: str, idx_in_group: int) -> Dict:
    img_gray = read_gray(img_path)  # ✅ 원본에서 정량

    # 1) 뉴런 ROI 예측
    pred_mask, prob = predict_full_mask(model, img_gray, tile=TILE, overlap=OVERLAP)
    neur_mask01 = (pred_mask > 0).astype(np.uint8)

    roi_area = int(neur_mask01.sum())
    neur_intden = intden_mask(img_gray, neur_mask01)

    # 2) 배경 후보 만들기 (웜 영역 제외)
    worm_mask01 = build_worm_mask(img_gray)
    bg_candidates = (worm_mask01 == 0).astype(np.uint8)

    # 3) 뉴런 ROI 주변은 배경 후보에서 제외(halo 방지)
    if roi_area > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HALO_KERNEL, HALO_KERNEL))
        roi_dil = cv2.dilate(neur_mask01, k, iterations=1)
        bg_candidates[roi_dil > 0] = 0

    # 4) 웜 없는 영역에서 가장 어두운 박스 찾기 -> 박스 내 A픽셀로 BG IntDen 계산
    bg_box = find_bg_box_minmean(img_gray, bg_candidates, roi_area, step=10)

    if bg_box is None:
        bg_intden = np.nan
        corrected = np.nan
        bg_mean = np.nan
        drop_pct = np.nan
        remain_pct = np.nan
        ys_bg = xs_bg = None
    else:
        x0, y0, x1, y1, _side = bg_box
        seed = BG_SEED_BASE + (hash(Path(img_path).name) % 100000) + idx_in_group
        ys_bg, xs_bg, bg_mean = pick_A_pixels_inside_box(
            img_gray, x0, y0, x1, y1, roi_area, seed=seed
        )

        if ys_bg is None:
            bg_intden = np.nan
            corrected = np.nan
            drop_pct = np.nan
            remain_pct = np.nan
        else:
            bg_intden = intden_from_points(img_gray, ys_bg, xs_bg)
            corrected = neur_intden - bg_intden
            drop_pct = (bg_intden / (neur_intden + 1e-9)) * 100.0
            remain_pct = (corrected / (neur_intden + 1e-9)) * 100.0

    # 5) QC 저장 (초록=뉴런, 파랑=BG 픽셀)
    qc_name = f"{group}_{idx_in_group:03d}__{Path(img_path).stem}_qc.png"
    qc_path = os.path.join(QC_DIR, qc_name)
    save_qc_overlay_box(img_gray, neur_mask01, bg_box, qc_path)

    return {
        "group": group,
        "idx_in_group": idx_in_group,
        "image_path": img_path,
        "qc_path": qc_path,
        "roi_area_px": roi_area,
        "neur_intden_raw": neur_intden,
        "bg_mean": bg_mean,
        "bg_intden_same_area": bg_intden,
        "corrected_intden": corrected,
        "drop_pct": drop_pct,
        "remain_pct": remain_pct,
    }

def main():
    # 0) 모델 로드
    model = UNet().to(DEVICE)
    ckpt = torch.load(MODEL_CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt)
    model.eval()
    print(f"[INFO] model loaded: {MODEL_CKPT}")
    print(f"[INFO] device: {DEVICE}")

    # 1) 이미지 리스트 (각 20장)
    ctrl_paths = list_images(CTRL_DIR)[:N_PER_GROUP]
    ohda_paths = list_images(OHDA_DIR)[:N_PER_GROUP]
    print(f"[INFO] ctrl images: {len(ctrl_paths)} from {CTRL_DIR}")
    print(f"[INFO] ohda images: {len(ohda_paths)} from {OHDA_DIR}")

    rows = []
    # 2) ctrl 정량
    for i, p in enumerate(ctrl_paths, start=1):
        print(f"[CTRL {i}/{len(ctrl_paths)}] {Path(p).name}")
        rows.append(quantify_one_image(model, p, "ctrl", i))

    # 3) ohda 정량
    for i, p in enumerate(ohda_paths, start=1):
        print(f"[OHDA {i}/{len(ohda_paths)}] {Path(p).name}")
        rows.append(quantify_one_image(model, p, "ohda", i))

    df = pd.DataFrame(rows)

    # 4) t-test (corrected_intden 기준)
    a = df[df["group"] == "ctrl"]["corrected_intden"].to_numpy()
    b = df[df["group"] == "ohda"]["corrected_intden"].to_numpy()
    tt = welch_ttest(a, b)

    summary = {
        "metric": "corrected_intden",
        "ctrl_n": int(np.isfinite(a).sum()),
        "ohda_n": int(np.isfinite(b).sum()),
        "ctrl_mean": float(np.nanmean(a)),
        "ohda_mean": float(np.nanmean(b)),
        "ctrl_std": float(np.nanstd(a, ddof=1)),
        "ohda_std": float(np.nanstd(b, ddof=1)),
        "welch_t": tt["t"],
        "welch_df": tt["df"],
        "p_approx_norm": tt["p_approx"],
        "note": "p는 scipy 없이 정규근사(p_approx_norm). 정확한 p 원하면 scipy.stats.ttest_ind로 교체 권장."
    }
    df_summary = pd.DataFrame([summary])

    # 5) 저장 (CSV + XLSX)
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    out_csv = os.path.join(OUT_DIR, "results_ctrl_ohda_20each.csv")
    out_xlsx = os.path.join(OUT_DIR, "results_ctrl_ohda_20each.xlsx")

    df.to_csv(out_csv, index=False)

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="results")
        df_summary.to_excel(w, index=False, sheet_name="summary")
        # 그룹별 기술통계도 같이
        stats = df.groupby("group")["corrected_intden"].agg(["count", "mean", "std", "min", "max"]).reset_index()
        stats.to_excel(w, index=False, sheet_name="group_stats")

    print("\n[DONE]")
    print(" - CSV :", out_csv)
    print(" - XLSX:", out_xlsx)
    print(" - QC  :", QC_DIR)
    print("\n[SUMMARY]")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()
