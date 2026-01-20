import os
from pathlib import Path
import numpy as np
from PIL import Image

import cv2  # opencv-python

# =========================
# 설정
# =========================
PROJECT_ROOT = Path(".")  # c.elegans 루트에서 실행 가정

CTRL_DIR = PROJECT_ROOT / "datasets" / "labeled_images" / "ctrl"
OHDA_DIR = PROJECT_ROOT / "datasets" / "labeled_images" / "ohda"

OUT_DIR = PROJECT_ROOT / "outputs" / "roi_neurite_box"
OUT_MASK_DIR = OUT_DIR / "masks"
OUT_OVERLAY_DIR = OUT_DIR / "overlays"
OUT_CROP_DIR = OUT_DIR / "crops"

LIMIT_N = 50
IMG_SIZE = 512  # 필요시 리사이즈

# -------------------------
# 튜닝 파라미터
# -------------------------
USE_OTSU = True
FG_MIN_THR = 0.08        # Otsu가 너무 낮으면 이 값으로 클램프 (0~1)

SOMA_SEED_PCTL = 99.3
SOMA_MIN_AREA = 250

SOMA_DILATE = 18
ATTACH_DILATE = 10

START_FRAC = 0.10
END_FRAC = 0.65

PAD_ALONG = 8
PAD_ACROSS = 10
MAX_HALF_WIDTH = 90

# =========================
# 유틸
# =========================
def imread_rgb(path: Path, size=512):
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize((size, size), Image.BILINEAR)
    return np.array(img)

def save_png(arr_uint8, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_uint8).save(path)

def connected_components(mask01):
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask01.astype(np.uint8), connectivity=8)
    return num, labels, stats, centroids

def largest_component(mask01, min_area=1):
    num, labels, stats, _ = connected_components(mask01)
    best_idx = -1
    best_area = 0
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area and area > best_area:
            best_area = area
            best_idx = i
    out = np.zeros_like(mask01, dtype=np.uint8)
    if best_idx != -1:
        out[labels == best_idx] = 1
    return out, best_area

def centroid_from_mask(mask01):
    ys, xs = np.where(mask01 > 0)
    if len(xs) == 0:
        return None
    return np.array([xs.mean(), ys.mean()], dtype=np.float32)  # (x,y)

def pca_direction(coords_xy):
    c = coords_xy.mean(axis=0, keepdims=True)
    X = coords_xy - c
    cov = (X.T @ X) / max(len(X) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    v = eigvecs[:, np.argmax(eigvals)].astype(np.float32)
    v = v / (np.linalg.norm(v) + 1e-8)
    return c.squeeze(0), v

def fill_rotated_rect_mask(H, W, center_xy, v_unit, along_min, along_max, half_width):
    v = v_unit
    u = np.array([-v[1], v[0]], dtype=np.float32)

    c = center_xy
    p1 = c + v*along_min + u*(-half_width)
    p2 = c + v*along_min + u*(+half_width)
    p3 = c + v*along_max + u*(+half_width)
    p4 = c + v*along_max + u*(-half_width)

    pts = np.stack([p1, p2, p3, p4], axis=0)
    pts_int = np.round(pts).astype(np.int32)

    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [pts_int], 1)
    return mask, pts_int

def overlay_roi(rgb, roi_mask01, rect_pts=None):
    out = rgb.copy().astype(np.float32)
    alpha = 0.35
    out[..., 0] = np.clip(out[..., 0] + roi_mask01*255*alpha, 0, 255)

    if rect_pts is not None:
        # OpenCV는 BGR인데 여기서는 PIL 저장이니까 (R,G,B) 그대로 두고 선만 그리면 됨
        # color=(0,0,255)는 "파란 선" (B=255)로 보임
        cv2.polylines(out, [rect_pts.reshape(-1,1,2)], isClosed=True, color=(0,0,255), thickness=2)

    return out.astype(np.uint8)

# =========================
# 핵심: neurite ROI 만들기
# =========================
def make_neurite_roi(rgb):
    H, W = rgb.shape[:2]

    # 1) Green 채널 (0~1)
    g01 = (rgb[..., 1].astype(np.float32) / 255.0)

    # 2) 블러
    g_blur = cv2.GaussianBlur(g01, (0,0), sigmaX=1.2)

    # 3) foreground mask
    if USE_OTSU:
        g8 = np.clip(g_blur*255.0, 0, 255).astype(np.uint8)
        # ✅ OpenCV 반환: ret(스칼라), dst(이미지)
        ret, dst = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr01 = max(float(ret)/255.0, FG_MIN_THR)
    else:
        thr01 = FG_MIN_THR

    fg = (g_blur >= thr01).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3)))

    # 4) soma seed: 상위 퍼센타일 + largest blob
    if fg.sum() > 0:
        p = np.percentile(g_blur[fg > 0], SOMA_SEED_PCTL)
    else:
        p = np.percentile(g_blur, SOMA_SEED_PCTL)

    soma_seed = ((g_blur >= p) & (fg > 0)).astype(np.uint8)
    soma_seed = cv2.morphologyEx(soma_seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)))
    soma_seed, soma_area = largest_component(soma_seed, min_area=SOMA_MIN_AREA)

    if soma_area < SOMA_MIN_AREA:
        # fallback: brightest point 주변
        y, x = np.unravel_index(np.argmax(g_blur), g_blur.shape)
        soma_seed = np.zeros((H,W), dtype=np.uint8)
        cv2.circle(soma_seed, (int(x), int(y)), 12, 1, -1)

    soma_center = centroid_from_mask(soma_seed)
    if soma_center is None:
        soma_center = np.array([W/2, H/2], dtype=np.float32)

    # 5) soma 제외 영역
    soma_excl = cv2.dilate(
        soma_seed,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SOMA_DILATE*2+1, SOMA_DILATE*2+1))
    )

    neur = fg.copy()
    neur[soma_excl > 0] = 0

    # 6) soma에 붙은 neurite component 선택
    attach_zone = cv2.dilate(
        soma_seed,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ATTACH_DILATE*2+1, ATTACH_DILATE*2+1))
    )

    num, labels, stats, _ = connected_components(neur)

    best_idx = -1
    best_score = -1

    for i in range(1, num):
        comp = (labels == i).astype(np.uint8)
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 80:
            continue
        if (comp & attach_zone).sum() == 0:
            continue

        ys, xs = np.where(comp > 0)
        mean_int = float(g_blur[ys, xs].mean()) if len(xs) > 0 else 0.0
        score = area + 5000.0 * mean_int

        if score > best_score:
            best_score = score
            best_idx = i

    neur_best = np.zeros((H,W), dtype=np.uint8)
    if best_idx != -1:
        neur_best[labels == best_idx] = 1
    else:
        neur_best, _ = largest_component(neur, min_area=80)

    # 7) PCA 방향
    ys, xs = np.where(neur_best > 0)
    if len(xs) < 50:
        roi = np.zeros((H,W), dtype=np.uint8)
        return roi, soma_seed, neur_best, None

    coords = np.stack([xs, ys], axis=1).astype(np.float32)
    center, v = pca_direction(coords)

    proj = (coords - center) @ v
    soma_proj = (soma_center - center) @ v
    sign = 1.0 if (float(proj.mean()) - float(soma_proj)) >= 0 else -1.0

    proj_s = (proj - soma_proj) * sign
    pmin, pmax = float(proj_s.min()), float(proj_s.max())

    if pmax - pmin < 5:
        roi = np.zeros((H,W), dtype=np.uint8)
        return roi, soma_seed, neur_best, None

    start = pmin + (pmax - pmin) * START_FRAC
    end   = pmin + (pmax - pmin) * END_FRAC

    use = (proj_s >= start) & (proj_s <= end)
    coords_use = coords[use]
    if len(coords_use) < 30:
        coords_use = coords

    # 8) 박스 폭(수직방향)
    u = np.array([-v[1], v[0]], dtype=np.float32)
    proj_u = (coords_use - center) @ u
    lo, hi = np.percentile(proj_u, 5), np.percentile(proj_u, 95)
    half_width = float(max(abs(lo), abs(hi))) + PAD_ACROSS
    half_width = min(half_width, float(MAX_HALF_WIDTH))

    proj_v = (coords_use - center) @ v
    along_min = float(np.min(proj_v)) - PAD_ALONG
    along_max = float(np.max(proj_v)) + PAD_ALONG

    roi_mask, rect_pts = fill_rotated_rect_mask(H, W, center, v, along_min, along_max, half_width)
    return roi_mask, soma_seed, neur_best, rect_pts

# =========================
# 실행 루프
# =========================
def run_group(group_name: str, group_dir: Path, limit=50):
    img_list = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"):
        img_list.extend(group_dir.glob(ext))
    img_list = sorted(img_list)[:limit]

    if len(img_list) == 0:
        print(f"[ERROR] No images in {group_dir}")
        return

    print(f"[{group_name}] {len(img_list)} images")

    for i, img_path in enumerate(img_list, start=1):
        rgb = imread_rgb(img_path, size=IMG_SIZE)

        roi_mask, soma_seed, neur_best, rect_pts = make_neurite_roi(rgb)
        ov = overlay_roi(rgb, roi_mask, rect_pts=rect_pts)

        out_mask = OUT_MASK_DIR / group_name / f"{i:02d}_{img_path.stem}_roi_mask.png"
        out_ov = OUT_OVERLAY_DIR / group_name / f"{i:02d}_{img_path.stem}_roi_overlay.png"

        save_png((roi_mask*255).astype(np.uint8), out_mask)
        save_png(ov, out_ov)

        # crop 저장 (optional)
        if rect_pts is not None and roi_mask.sum() > 0:
            ys, xs = np.where(roi_mask > 0)
            y1, y2 = int(ys.min()), int(ys.max())
            x1, x2 = int(xs.min()), int(xs.max())
            crop = rgb[y1:y2+1, x1:x2+1]
            out_crop = OUT_CROP_DIR / group_name / f"{i:02d}_{img_path.stem}_roi_crop.png"
            save_png(crop.astype(np.uint8), out_crop)

        print(f"[{group_name}] {i:02d} {img_path.name} ROI_area={int(roi_mask.sum())}")

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("CTRL_DIR:", CTRL_DIR, CTRL_DIR.exists())
    print("OHDA_DIR:", OHDA_DIR, OHDA_DIR.exists())

    run_group("ctrl", CTRL_DIR, limit=LIMIT_N)
    run_group("ohda", OHDA_DIR, limit=LIMIT_N)

    print("\nDone.")
    print("masks:", OUT_MASK_DIR)
    print("overlays:", OUT_OVERLAY_DIR)
    print("crops:", OUT_CROP_DIR)

if __name__ == "__main__":
    main()

