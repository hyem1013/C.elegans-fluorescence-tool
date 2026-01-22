# c_elegans_web/core/quant.py
from __future__ import annotations
import os, math
from pathlib import Path
from typing import List, Dict, Callable, Optional

import numpy as np
import pandas as pd
import cv2
import torch

from .model import load_unet
from .plots import plot_bar_scatter_with_stars

#### Module 1: 입력 전처리/로드
# 이미지 정규화와 그레이스케일 로드
def norm01(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)

def read_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)

#### Module 2: 타일 기반 예측
# 큰 이미지를 타일로 나눠 UNet 마스크 예측
@torch.no_grad()
def predict_full_mask(model, img_gray, tile=512, overlap=64, thresh=0.5, device="cpu"):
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
                patch = np.pad(patch, ((0,pad_h),(0,pad_w)), mode="constant")

            inp = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
            prob = torch.sigmoid(model(inp)).squeeze().cpu().numpy()
            prob = prob[:(y1-yy0), :(x1-xx0)]
            out_prob[yy0:y1, xx0:x1] += prob
            out_cnt[yy0:y1, xx0:x1]  += 1.0

    out_prob = out_prob / (out_cnt + 1e-6)
    pred = (out_prob >= thresh).astype(np.uint8)
    return pred, out_prob

#### Module 3: 마스크/배경 계산
# ROI, 배경 박스, 강도 계산
def intden(img_gray: np.ndarray, mask01: np.ndarray) -> float:
    return float((img_gray.astype(np.float64) * mask01.astype(np.float64)).sum())

def build_worm_mask(img_gray: np.ndarray) -> np.ndarray:
    x = (norm01(img_gray) * 255).astype(np.uint8)
    x_blur = cv2.GaussianBlur(x, (5, 5), 0)
    _, th = cv2.threshold(x_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)
    return (th > 0).astype(np.uint8)

def find_bg_box_minmean(img_gray, bg_candidates_mask01, roi_area, step=10):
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
            m = float(img_gray[y0:y1, x0:x1].mean())
            if m < best_mean:
                best_mean = m
                best = (x0, y0, x1, y1, side)
    return best

#### Module 4: QC 오버레이 저장
# ROI/배경 위치 시각화
def save_qc_overlay(img_gray, neur_mask01, bg_box, out_path: str):
    vis = (norm01(img_gray) * 255).astype(np.uint8)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    cnts, _ = cv2.findContours((neur_mask01 * 255).astype(np.uint8),
                              cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0,255,0), 2)  # ROI green
    if bg_box is not None:
        x0,y0,x1,y1,_ = bg_box
        cv2.rectangle(vis, (x0,y0), (x1-1,y1-1), (255,0,0), 2)  # BG blue
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, vis)

#### Module 5: 전체 정량 파이프라인
# 예측, 배경 보정, 리포트 생성
def run_quantification(
    files: List[Dict],      # [{"path":..., "filename":..., "group":...}, ...]
    model_ckpt: str,
    out_dir: str,
    device: str,
    thresh: float,
    tile: int,
    overlap: int,
    halo_kernel: int,
    baseline: str,
    progress_cb: Optional[Callable[[float,str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
) -> Dict:
    out_dir = str(out_dir)
    qc_dir = os.path.join(out_dir, "qc")
    plot_dir = os.path.join(out_dir, "plots")
    Path(qc_dir).mkdir(parents=True, exist_ok=True)
    Path(plot_dir).mkdir(parents=True, exist_ok=True)

    model = load_unet(model_ckpt, device=device)

    rows = []
    n = len(files)

    for i, it in enumerate(files, start=1):
        if cancel_cb and cancel_cb():
            return {"status": "canceled"}

        if progress_cb:
            progress_cb((i-1)/max(1,n), f"{i}/{n}  {it['filename']}")

        img_gray = read_gray(it["path"])
        pred, _ = predict_full_mask(model, img_gray, tile=tile, overlap=overlap, thresh=thresh, device=device)
        neur_mask01 = (pred > 0).astype(np.uint8)

        roi_area = int(neur_mask01.sum())
        head_intden = intden(img_gray, neur_mask01)

        worm_mask01 = build_worm_mask(img_gray)
        bg_candidates = (worm_mask01 == 0).astype(np.uint8)

        if roi_area > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_kernel, halo_kernel))
            roi_dil = cv2.dilate(neur_mask01, k, iterations=1)
            bg_candidates[roi_dil > 0] = 0

        bg_box = find_bg_box_minmean(img_gray, bg_candidates, roi_area, step=10)
        if bg_box is None:
            bg_intden = np.nan
            head_minus_bg = np.nan
        else:
            x0,y0,x1,y1,_ = bg_box
            bg_mask = np.zeros_like(neur_mask01, dtype=np.uint8)
            bg_mask[y0:y1, x0:x1] = 1
            bg_intden = intden(img_gray, bg_mask)
            head_minus_bg = head_intden - bg_intden

        qc_path = os.path.join(qc_dir, f"{i:04d}_{it['group']}__{Path(it['filename']).stem}_qc.png")
        save_qc_overlay(img_gray, neur_mask01, bg_box, qc_path)

        rows.append({
            "group": it["group"],
            "idx": i,
            "filename": it["filename"],
            "path": it["path"],
            "roi_area_px": roi_area,
            "head_intden": head_intden,
            "bg_intden": bg_intden,
            "head_minus_bg": head_minus_bg,
            "qc_png": qc_path
        })

    per_df = pd.DataFrame(rows)

    summary_df = per_df.groupby("group")["head_minus_bg"].agg(["count","mean","std"]).reset_index()
    summary_df["se"] = summary_df["std"] / np.sqrt(summary_df["count"].replace(0, np.nan))

    plot_path = os.path.join(plot_dir, f"bar_vs_{baseline}.png")
    star_info = plot_bar_scatter_with_stars(per_df, plot_path, baseline=baseline, title=f"Corrected IntDen (baseline: {baseline})")
    stars_df = pd.DataFrame(star_info["stars"])

    out_xlsx = os.path.join(out_dir, "results.xlsx")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        per_df.to_excel(w, index=False, sheet_name="per_image")
        summary_df.to_excel(w, index=False, sheet_name="summary")
        stars_df.to_excel(w, index=False, sheet_name="pvalue_stars")

    if progress_cb:
        progress_cb(1.0, "Done")

    return {
        "status": "done",
        "xlsx": out_xlsx,
        "plot": plot_path,
        "baseline": baseline,
        "n_images": len(per_df),
        "per_df": per_df,
    }
