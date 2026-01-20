# 인벤토리 CSV에서 train/val/test split을 만든다.
import shutil
from pathlib import Path
import pandas as pd

# =========================
# 설정
# =========================
CSV_PATH = Path("/Users/admin/c.elegans/outputs/inventory_labeled.csv")

# 복사본 저장 위치 (네가 원한 경로)
DST_BASE = Path("/Users/admin/c.elegans/datasets/labeled_images")

# 먼저 True로 점검 → 문제 없으면 False로 바꿔서 실제 복사
DRY_RUN = False

# CSV에 들어있는 group 값 -> (폴더명, 파일 prefix) 매핑
GROUP_MAP = {
    "control":   ("ctrl",      "ctrl"),
    "damage":    ("ohda",      "6"),      # ✅ damage를 6_### 로 저장
    "treatment": ("treatment", "treat"),
    "rnai":      ("rnai",      "rnai"),
}

# 허용 확장자
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# =========================
# main
# =========================
def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    # ✅ 컬럼명 고정: group, image_path 라고 했으니 그대로 사용
    if "group" not in df.columns or "image_path" not in df.columns:
        raise RuntimeError(f"CSV에 'group' 또는 'image_path' 컬럼이 없어. 현재 컬럼: {list(df.columns)}")

    print("[INFO] rows:", len(df))
    print("[INFO] DRY_RUN:", DRY_RUN)
    print("[INFO] DST_BASE:", DST_BASE)

    # 폴더 생성
    for _, (folder, _) in GROUP_MAP.items():
        (DST_BASE / folder).mkdir(parents=True, exist_ok=True)

    # 그룹별 카운터
    counters = {g: 0 for g in GROUP_MAP.keys()}

    # 결과 컬럼(추가)
    new_names = []
    dst_paths = []
    copy_status = []   # copied / skipped / missing / bad_ext / unknown_group

    missing = 0
    copied = 0
    bad_ext = 0
    unknown_group = 0

    for i, row in df.iterrows():
        g = str(row["group"]).strip().lower()
        img_path = Path(str(row["image_path"]))

        # group 값이 매핑에 없으면 스킵
        if g not in GROUP_MAP:
            unknown_group += 1
            new_names.append("")
            dst_paths.append("")
            copy_status.append("unknown_group")
            continue

        # 파일 존재 확인
        if not img_path.exists():
            missing += 1
            new_names.append("")
            dst_paths.append("")
            copy_status.append("missing")
            continue

        # 확장자 확인
        if img_path.suffix.lower() not in EXTS:
            bad_ext += 1
            new_names.append("")
            dst_paths.append("")
            copy_status.append("bad_ext")
            continue

        folder, prefix = GROUP_MAP[g]
        counters[g] += 1
        idx = counters[g]

        new_filename = f"{prefix}_{idx:03d}{img_path.suffix.lower()}"
        dst = DST_BASE / folder / new_filename

        # 복사 (원본은 안 건드림)
        if not DRY_RUN:
            shutil.copyfile(img_path, dst)
            copied += 1

        new_names.append(new_filename)
        dst_paths.append(str(dst))
        copy_status.append("copied" if not DRY_RUN else "dry_run")

    # CSV에 새 열 추가
    df["new_filename"] = new_names
    df["dst_path"] = dst_paths
    df["copy_status"] = copy_status

    # 새 CSV 저장 (원본 CSV는 그대로 두고, 옆에 새로운 파일로 저장)
    out_csv = CSV_PATH.parent / "inventory_labeled_with_newname.csv"
    df.to_csv(out_csv, index=False)

    print("\n===== SUMMARY =====")
    print("missing files:", missing)
    print("bad ext:", bad_ext)
    print("unknown group:", unknown_group)
    print("would_copy(copied rows):", sum(s in ("copied", "dry_run") for s in copy_status))
    if not DRY_RUN:
        print("copied:", copied)
    print("saved csv:", out_csv)

    # 그룹별 카운트 출력
    print("\n===== GROUP COUNTS =====")
    for g in GROUP_MAP.keys():
        print(g, "->", counters[g])

if __name__ == "__main__":
    main()
