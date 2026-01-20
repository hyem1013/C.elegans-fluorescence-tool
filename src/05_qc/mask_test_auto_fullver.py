# ctrl/ohda 폴더 전체를 U-Net 예측 마스크로 정량하고,
# ImageJ 스타일 IntDen(ROI) - IntDen(BG) 결과를
# 엑셀(per-image + summary + stats + final) + plot PNG로 저장한다.
#
# ✅ plot 포함 (bar mean±SE, boxplot)
# ✅ ctrl vs ohda p-value -> 유의성 별표 표시 (*, **, ***, ****, ns)
# ✅ QC: 초록=ROI contour, 파랑=BG box
#
# 실행:
#   /opt/anaconda3/bin/python -m pip install -U matplotlib openpyxl scipy
#   /opt/anaconda3/bin/python src/05_qc/quant_ctrl_ohda_plotstar.py

import os
import math
from pathlib import Path
from typing import Tuple, Optional, List, Dict

import numpy as np
import pandas as pd
import cv2

import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")  # GUI 없이 파일 저장
import matplotlib.pyplot as plt

from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage

# =========================
# CONFIG (여기만 네 환경에 맞게)
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 1) 학습된 모델 가중치 (state_dict)
MODEL_CKPT = "/Users/admin/c.elegans/outputs/2st test/outputs_unet/best_unet.pt"

# 2) 이미지 폴더
DATA_ROOT = "/Users/admin/c.elegans/datasets/labeled_images"
CTRL_DIR = os.path.join(DATA_ROOT, "ctrl")
OHDA_DIR = os.path.join(DATA_ROOT, "ohda")

# 3) 결과 폴더
OUT_DIR = "/Users/admin/c.elegans/outputs/quant_ctrl_ohda"
QC_DIR = os.path.join(OUT_DIR, "qc")
PLOT_DIR = os.path.join(OUT_DIR, "plots")
Path(QC_DIR).mkdir(parents=True, exist_ok=True)
Path(PLOT_DIR).mkdir(parents=True, exist_ok=True)

OUT_XLSX = os.path.join(OUT_DIR, "ctrl_vs_ohda_intden.xlsx")

# 4) 처리 개수: None이면 전부
N_PER_GROUP = None  # 예: 50

# 5) U-Net tiled inference
TILE = 512
OVERLAP = 64
THRESH = 0.5

# 6) BG 박스 찾기 설정 (네가 “박스 잘 따졌던 방식”)
HALO_KERNEL = 31   # ROI 주변 배경 제외 halo
BOX_STEP = 10       # bg box 슬라이딩 step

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
    return float((img_gray.astype(np.float64) * mask01.astype(np.float64)).sum())

# =========================
# Worm mask -> BG candidates
# =========================
def build_worm_mask(img_gray: np.ndarray) -> np.ndarray:
    """
    웜이 있는 영역을 대략적으로 잡는 마스크(0/1).
    BG 후보에서 웜 영역을 제외하기 위함.
    """
    x = (norm01(img_gray) * 255).astype(np.uint8)
    x_blur = cv2.GaussianBlur(x, (5, 5), 0)
    _, th = cv2.threshold(x_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)

    return (th > 0).astype(np.uint8)

# =========================
# BG box = 최소 평균 박스 (ROI 면적 기반)
# =========================
def find_bg_box_minmean(
    img_gray: np.ndarray,
    bg_candidates_mask01: np.ndarray,
    roi_area: int,
    step: int = 10
) -> Optional[Tuple[int, int, int, int, int]]:
    """
    bg_candidates_mask01==1 영역에서
    roi_area에 대응되는 정사각 박스(side=ceil(sqrt(A))) 중
    mean intensity가 가장 낮은 박스를 찾는다.
    return: (x0, y0, x1, y1, side) (x1/y1는 end-exclusive)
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
        y1 = y0 + side
        for x0 in range(0, W - side + 1, step):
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

# =========================
# QC overlay (ROI contour + BG box)
# =========================
def save_qc_overlay_box(
    img_gray: np.ndarray,
    neur_mask01: np.ndarray,
    bg_box: Optional[Tuple[int, int, int, int, int]],
    out_path: str
):
    vis = (norm01(img_gray) * 255).astype(np.uint8)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    cnts, _ = cv2.findContours((neur_mask01 * 255).astype(np.uint8),
                              cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)

    if bg_box is not None:
        x0, y0, x1, y1, _ = bg_box
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (255, 0, 0), 2)

    cv2.imwrite(out_path, vis)

# =========================
# UNet (훈련 코드와 동일)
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
# Tiled inference (full-res)
# =========================
@torch.no_grad()
def predict_full_mask(model: nn.Module, img_gray: np.ndarray, tile=512, overlap=64, thresh=0.5):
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
    pred = (out_prob >= thresh).astype(np.uint8)
    return pred, out_prob

# =========================
# Stats (Welch t-test)
# =========================
def welch_ttest(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return {"t": np.nan, "df": np.nan, "p_value": np.nan, "method": "insufficient_n"}

    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)

    t = (ma - mb) / math.sqrt(va/na + vb/nb + 1e-12)
    df = (va/na + vb/nb)**2 / (
        (va**2)/((na**2)*(na-1)+1e-12) + (vb**2)/((nb**2)*(nb-1)+1e-12) + 1e-12
    )

    # scipy 있으면 정확 p
    try:
        from scipy import stats
        p = 2 * stats.t.sf(abs(t), df)
        return {"t": float(t), "df": float(df), "p_value": float(p), "method": "scipy_exact"}
    except Exception:
        # 없으면 정규근사
        from math import erf, sqrt
        z = abs(t)
        p_approx = 2.0 * (1.0 - 0.5 * (1.0 + erf(z / sqrt(2.0))))
        return {"t": float(t), "df": float(df), "p_value": float(p_approx), "method": "normal_approx"}

def p_to_star(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"

# =========================
# Quantify single image
# =========================
def quantify_one_image(model: nn.Module, img_path: str, group: str, idx_in_group: int) -> Dict:
    img_gray = read_gray(img_path)

    pred_mask, _ = predict_full_mask(model, img_gray, tile=TILE, overlap=OVERLAP, thresh=THRESH)
    neur_mask01 = (pred_mask > 0).astype(np.uint8)

    roi_area = int(neur_mask01.sum())
    head_intden = intden_mask(img_gray, neur_mask01)

    worm_mask01 = build_worm_mask(img_gray)
    bg_candidates = (worm_mask01 == 0).astype(np.uint8)

    if roi_area > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HALO_KERNEL, HALO_KERNEL))
        roi_dil = cv2.dilate(neur_mask01, k, iterations=1)
        bg_candidates[roi_dil > 0] = 0

    bg_box = find_bg_box_minmean(img_gray, bg_candidates, roi_area, step=BOX_STEP)

    if bg_box is None:
        bg_intden = np.nan
        bg_mean = np.nan
        head_minus_bg = np.nan
        bg_side = np.nan
        bg_found = False
    else:
        x0, y0, x1, y1, side = bg_box
        bg_patch = img_gray[y0:y1, x0:x1]
        bg_mean = float(bg_patch.mean())
        bg_intden = float(bg_patch.astype(np.float64).sum())
        head_minus_bg = head_intden - bg_intden
        bg_side = side
        bg_found = True

    qc_name = f"{group}_{idx_in_group:04d}__{Path(img_path).stem}_qc.png"
    qc_path = os.path.join(QC_DIR, qc_name)
    save_qc_overlay_box(img_gray, neur_mask01, bg_box, qc_path)

    return {
        "group": group,
        "idx_in_group": idx_in_group,
        "filename": Path(img_path).name,
        "image_path": img_path,
        "qc_path": qc_path,
        "roi_area_px": roi_area,
        "bg_found": bg_found,
        "bg_side_px": bg_side,
        "head_intden": head_intden,
        "bg_intden": bg_intden,
        "head_minus_bg": head_minus_bg,
        "bg_mean": bg_mean,
    }

# =========================
# Summary tables
# =========================
def summarize(per_df: pd.DataFrame) -> pd.DataFrame:
    g = per_df.groupby("group")["head_minus_bg"]
    summary = g.agg(
        n=lambda x: int(np.isfinite(x).sum()),
        mean="mean",
        sd="std"
    ).reset_index()
    summary["se"] = summary["sd"] / np.sqrt(summary["n"].replace(0, np.nan))

    if "ohda" in summary["group"].tolist():
        ohda_mean = summary.loc[summary["group"] == "ohda", "mean"].values
        if len(ohda_mean) == 1 and np.isfinite(float(ohda_mean[0])):
            base = float(ohda_mean[0])
            summary["improve_vs_ohda_pct"] = (summary["mean"] - base) / (base + 1e-12) * 100.0
        else:
            summary["improve_vs_ohda_pct"] = np.nan
    else:
        summary["improve_vs_ohda_pct"] = np.nan

    return summary

def make_stats(per_df: pd.DataFrame) -> pd.DataFrame:
    a = per_df.loc[per_df["group"] == "ctrl", "head_minus_bg"].values
    b = per_df.loc[per_df["group"] == "ohda", "head_minus_bg"].values
    tt = welch_ttest(a, b)

    return pd.DataFrame([{
        "comparison": "ctrl_vs_ohda",
        "test": "Welch t-test (two-sided)",
        "t": tt["t"],
        "df": tt["df"],
        "p_value": tt["p_value"],
        "p_method": tt["method"],
        "ctrl_mean": float(np.nanmean(a)) if len(a) else np.nan,
        "ohda_mean": float(np.nanmean(b)) if len(b) else np.nan,
        "ctrl_n": int(np.isfinite(a).sum()),
        "ohda_n": int(np.isfinite(b).sum()),
    }])

# =========================
# Plotting (with stars)
# =========================
def _get_order(per_df: pd.DataFrame) -> List[str]:
    # ctrl, ohda 우선
    order = []
    if "ctrl" in per_df["group"].unique(): order.append("ctrl")
    if "ohda" in per_df["group"].unique(): order.append("ohda")
    for g in per_df["group"].unique():
        if g not in order:
            order.append(g)
    return order

def plot_bar_mean_se_with_star(summary_df: pd.DataFrame, p_value: float, out_path: str):
    order = []
    if "ctrl" in summary_df["group"].tolist(): order.append("ctrl")
    if "ohda" in summary_df["group"].tolist(): order.append("ohda")
    for g in summary_df["group"].tolist():
        if g not in order:
            order.append(g)

    df = summary_df.set_index("group").loc[order].reset_index()

    x = np.arange(len(df))
    means = df["mean"].values
    ses = df["se"].values

    plt.figure(figsize=(6, 4))
    plt.bar(x, means, yerr=ses, capsize=4)
    plt.xticks(x, df["group"].values)
    plt.ylabel("Head IntDen - BG IntDen")
    plt.title("Group mean ± SE")

    # star annotation for ctrl vs ohda if both exist
    if "ctrl" in df["group"].values and "ohda" in df["group"].values:
        i = int(np.where(df["group"].values == "ctrl")[0][0])
        j = int(np.where(df["group"].values == "ohda")[0][0])

        ymax = np.nanmax(means + np.nan_to_num(ses, nan=0.0))
        y = ymax * 1.08 if np.isfinite(ymax) else 1.0
        h = ymax * 0.03 if np.isfinite(ymax) else 0.1

        # bracket
        plt.plot([i, i, j, j], [y, y+h, y+h, y], linewidth=1.5)

        star = p_to_star(p_value)
        txt = f"{star} (p={p_value:.3g})" if np.isfinite(p_value) else f"{star}"
        plt.text((i+j)/2, y+h*1.2, txt, ha="center", va="bottom")

        plt.ylim(top=y+h*3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_box_with_star(per_df: pd.DataFrame, p_value: float, out_path: str):
    order = _get_order(per_df)
    data = [per_df.loc[per_df["group"] == g, "head_minus_bg"].dropna().values for g in order]

    plt.figure(figsize=(6, 4))
    plt.boxplot(data, labels=order, showfliers=True)
    plt.ylabel("Head IntDen - BG IntDen")
    plt.title("Per-image distribution")

    if "ctrl" in order and "ohda" in order:
        i = order.index("ctrl") + 1  # boxplot positions are 1-based
        j = order.index("ohda") + 1

        # y position
        allv = np.concatenate([d for d in data if len(d) > 0]) if any(len(d) for d in data) else np.array([1.0])
        ymax = np.nanmax(allv) if np.isfinite(np.nanmax(allv)) else 1.0
        y = ymax * 1.08
        h = ymax * 0.03

        plt.plot([i, i, j, j], [y, y+h, y+h, y], linewidth=1.5)
        star = p_to_star(p_value)
        txt = f"{star} (p={p_value:.3g})" if np.isfinite(p_value) else f"{star}"
        plt.text((i+j)/2, y+h*1.2, txt, ha="center", va="bottom")
        plt.ylim(top=y+h*3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

# =========================
# Excel: embed plot images
# =========================
def embed_image_to_sheet(xlsx_path: str, sheet_name: str, img_path: str, cell: str):
    wb = load_workbook(xlsx_path)
    if sheet_name not in wb.sheetnames:
        wb.create_sheet(sheet_name)
    ws = wb[sheet_name]
    xl_img = XLImage(img_path)
    ws.add_image(xl_img, cell)
    wb.save(xlsx_path)

# =========================
# Main
# =========================
def main():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(QC_DIR).mkdir(parents=True, exist_ok=True)
    Path(PLOT_DIR).mkdir(parents=True, exist_ok=True)

    print("[INFO] DEVICE:", DEVICE)
    print("[INFO] MODEL_CKPT:", MODEL_CKPT)
    print("[INFO] CTRL_DIR:", CTRL_DIR, os.path.exists(CTRL_DIR))
    print("[INFO] OHDA_DIR:", OHDA_DIR, os.path.exists(OHDA_DIR))
    print("[INFO] OUT_DIR:", OUT_DIR)

    # Load model
    model = UNet().to(DEVICE)
    ckpt = torch.load(MODEL_CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt)
    model.eval()

    # List images
    ctrl_paths = list_images(CTRL_DIR)
    ohda_paths = list_images(OHDA_DIR)

    if N_PER_GROUP is not None:
        ctrl_paths = ctrl_paths[:N_PER_GROUP]
        ohda_paths = ohda_paths[:N_PER_GROUP]

    print(f"[INFO] ctrl images: {len(ctrl_paths)}")
    print(f"[INFO] ohda images: {len(ohda_paths)}")

    rows = []

    for i, p in enumerate(ctrl_paths, start=1):
        print(f"[CTRL {i}/{len(ctrl_paths)}] {Path(p).name}")
        rows.append(quantify_one_image(model, p, "ctrl", i))

    for i, p in enumerate(ohda_paths, start=1):
        print(f"[OHDA {i}/{len(ohda_paths)}] {Path(p).name}")
        rows.append(quantify_one_image(model, p, "ohda", i))

    per_df = pd.DataFrame(rows)

    summary_df = summarize(per_df)
    stats_df = make_stats(per_df)

    # Plot
    p_value = float(stats_df.loc[0, "p_value"]) if len(stats_df) else np.nan
    bar_png = os.path.join(PLOT_DIR, "bar_mean_se.png")
    box_png = os.path.join(PLOT_DIR, "boxplot.png")

    plot_bar_mean_se_with_star(summary_df, p_value, bar_png)
    plot_box_with_star(per_df, p_value, box_png)

    # Excel 저장
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        per_df.to_excel(writer, index=False, sheet_name="per_image")
        summary_df.to_excel(writer, index=False, sheet_name="summary")
        stats_df.to_excel(writer, index=False, sheet_name="stats")

        final = summary_df.copy()
        cols = ["group", "n", "mean", "sd", "se", "improve_vs_ohda_pct"]
        final = final[cols]
        final.to_excel(writer, index=False, sheet_name="final")

    # embed plots into Excel
    embed_image_to_sheet(OUT_XLSX, "plots", bar_png, "A1")
    embed_image_to_sheet(OUT_XLSX, "plots", box_png, "A25")

    # BG not found 비율 출력
    if "bg_found" in per_df.columns:
        for g in per_df["group"].unique():
            sub = per_df[per_df["group"] == g]
            miss = int((~sub["bg_found"]).sum())
            tot = len(sub)
            print(f"[INFO] {g}: bg_not_found {miss}/{tot} ({(miss/max(1,tot))*100:.1f}%)")

    print("\n[DONE]")
    print("Excel:", OUT_XLSX)
    print("QC:", QC_DIR)
    print("Plots:", PLOT_DIR)
    print("\n[STATS]")
    print(stats_df.to_string(index=False))


if __name__ == "__main__":
    main()
