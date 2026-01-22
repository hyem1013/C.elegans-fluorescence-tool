import re
from pathlib import Path

import pandas as pd

#### Module 1: 입력 설정
# 이미지 확장자와 정렬 기준
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

#### Module 2: 유틸
# 자연 정렬 키
def natural_key(s: str):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]

#### Module 3: 인벤토리 생성
# 실험 폴더를 훑어 CSV로 저장
def main():
    root = Path("/Volumes/NO NAME/BZ555")
    if not root.exists():
        raise FileNotFoundError(f"Not found: {root}")

    rows = []
    for exp_dir in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: natural_key(p.name)):
        if not exp_dir.name.isdigit():
            continue
        exp_id = int(exp_dir.name)

        for p in exp_dir.rglob("*"):
            if not p.is_file():
                continue
            if p.name.startswith("."):
                continue
            if p.suffix.lower() not in IMG_EXTS:
                continue

            # condition_raw = experiment 폴더(1~15) 아래부터 파일 직전까지 경로
            rel_parts = p.relative_to(exp_dir).parts[:-1]
            condition_raw = "/".join(rel_parts) if rel_parts else "ROOT"

            rows.append(
                {
                    "experiment_id": exp_id,
                    "condition_raw": condition_raw,
                    "image_path": str(p),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No images found. Check extensions or folder structure.")

    df = df.sort_values(["experiment_id", "condition_raw", "image_path"], key=lambda col: col.map(str))

    df["image_id"] = (
        df.groupby(["experiment_id", "condition_raw"])
        .cumcount()
        .add(1)
        .map(lambda x: f"{x:03d}")
    )

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "inventory.csv"
    df.to_csv(out_path, index=False)

    print(f"Saved: {out_path}")
    print(df.head(10).to_string(index=False))
    print("\nCounts by experiment_id:")
    print(df["experiment_id"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
