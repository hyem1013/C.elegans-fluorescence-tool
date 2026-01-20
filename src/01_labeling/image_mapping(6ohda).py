import re
from pathlib import Path
import pandas as pd

# =========================
# CONFIG (필요하면 여기만 수정)
# =========================
BASE = Path("/Users/admin/c.elegans")  # 너 로컬 기준
IMG_DIR = BASE / "datasets/images"
MSK_DIR = BASE / "datasets/add 6-ohda"
OUT_CSV = BASE / "outputs/pairs_add_ohda.csv"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MSK_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}  # 마스크는 png가 보통이지만 확장 가능

# =========================
# parsing helpers
# =========================
def parse_image_key(name: str):
    """
    image examples:
      - 6_001.jpg
      - 1.jpg
      - 12.png
    return: (prefix, num_int) or None
      prefix: "6" or ""
    """
    stem = Path(name).stem

    m = re.match(r"^6_(\d+)$", stem)
    if m:
        return ("6", int(m.group(1)))

    m = re.match(r"^(\d+)$", stem)
    if m:
        return ("", int(m.group(1)))

    return None

def parse_mask_key(name: str):
    """
    mask examples:
      - 6-001-Mask.png
      - 1-Mask.png
      - 12-Mask.png
    return: (prefix, num_int) or None
      prefix: "6" or ""
    """
    stem = Path(name).stem  # remove ext
    # accept Mask / mask / _Mask variations a bit
    # canonical: 6-001-Mask, 1-Mask
    m = re.match(r"^(6-)?(\d+)-Mask$", stem, flags=re.IGNORECASE)
    if m:
        prefix = "6" if m.group(1) else ""
        return (prefix, int(m.group(2)))

    # fallback: maybe 6_001_Mask 같은게 섞이면 여기서 처리
    m = re.match(r"^6[_-](\d+)[_-]Mask$", stem, flags=re.IGNORECASE)
    if m:
        return ("6", int(m.group(1)))

    m = re.match(r"^(\d+)[_-]Mask$", stem, flags=re.IGNORECASE)
    if m:
        return ("", int(m.group(1)))

    return None

def main():
    IMG_DIR.exists() or (_ for _ in ()).throw(FileNotFoundError(f"IMG_DIR not found: {IMG_DIR}"))
    MSK_DIR.exists() or (_ for _ in ()).throw(FileNotFoundError(f"MSK_DIR not found: {MSK_DIR}"))
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # collect images
    img_map = {}
    for p in IMG_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            key = parse_image_key(p.name)
            if key is not None:
                # 같은 key가 여러개면 먼저 발견된 것 유지 (원하면 여기 로직 바꿔도 됨)
                img_map.setdefault(key, p)

    # collect masks
    msk_map = {}
    for p in MSK_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in MSK_EXTS:
            key = parse_mask_key(p.name)
            if key is not None:
                msk_map.setdefault(key, p)

    # match
    keys_all = sorted(set(img_map.keys()) & set(msk_map.keys()), key=lambda x: (x[0], x[1]))
    rows = []
    for (prefix, num) in keys_all:
        # id column은 학습/추론 결과 파일명에 쓰이니까 보기좋게 통일
        if prefix == "6":
            _id = f"ohda_{num:03d}"   # ex) ohda_001
        else:
            _id = f"img_{num:03d}"    # ex) img_001 (혹시 섞인 것 대비)
        rows.append({
            "id": _id,
            "image": str(img_map[(prefix, num)]),
            "mask":  str(msk_map[(prefix, num)]),
        })

    df = pd.DataFrame(rows)

    # report unmatched
    img_only = sorted(set(img_map.keys()) - set(msk_map.keys()), key=lambda x: (x[0], x[1]))
    msk_only = sorted(set(msk_map.keys()) - set(img_map.keys()), key=lambda x: (x[0], x[1]))

    print(f"[INFO] images parsed: {len(img_map)}")
    print(f"[INFO] masks  parsed: {len(msk_map)}")
    print(f"[INFO] matched pairs: {len(df)}")

    if img_only:
        print("\n[WARN] images without mask (show up to 30):")
        for k in img_only[:30]:
            print("  ", k, "->", img_map[k].name)
    if msk_only:
        print("\n[WARN] masks without image (show up to 30):")
        for k in msk_only[:30]:
            print("  ", k, "->", msk_map[k].name)

    df.to_csv(OUT_CSV, index=False)
    print(f"\n[DONE] saved: {OUT_CSV}")

if __name__ == "__main__":
    main()
