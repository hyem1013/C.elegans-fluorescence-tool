# 이미지/마스크 ID를 매칭해 페어 CSV를 만든다.
import re
from pathlib import Path

IMG_DIR = Path("datasets/images")
MSK_DIR = Path("datasets/masks")

def extract_id(p: Path) -> str:
    """
    파일명에서 '첫 번째 숫자 덩어리'를 ID로 사용.
    예) 001.png -> '1',  12-1.png -> '12' (필요하면 규칙 바꿀 수 있음)
    """
    stem = p.stem  # 확장자 제거
    m = re.search(r"\d+", stem)
    if not m:
        return None
    return str(int(m.group()))  # '001' -> '1'

def build_map(folder: Path, exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff")):
    mp = {}
    for p in folder.iterdir():
        if p.suffix.lower() not in exts:
            continue
        _id = extract_id(p)
        if _id is None:
            continue
        mp.setdefault(_id, []).append(p)
    return mp

img_map = build_map(IMG_DIR)
msk_map = build_map(MSK_DIR)

# 1) 중복(같은 ID 파일이 2개 이상) 체크
dup_imgs = {k:v for k,v in img_map.items() if len(v) > 1}
dup_msks = {k:v for k,v in msk_map.items() if len(v) > 1}

print("dup images:", {k:[x.name for x in v] for k,v in dup_imgs.items()})
print("dup masks:",  {k:[x.name for x in v] for k,v in dup_msks.items()})

# 2) 공통 ID만 페어링
common_ids = sorted(set(img_map.keys()) & set(msk_map.keys()), key=lambda x:int(x))
pairs = [(img_map[i][0], msk_map[i][0], i) for i in common_ids]

# 3) 누락 체크
missing_img = sorted(set(msk_map.keys()) - set(img_map.keys()), key=lambda x:int(x))
missing_msk = sorted(set(img_map.keys()) - set(msk_map.keys()), key=lambda x:int(x))

print("paired:", len(pairs))
print("missing images for masks:", missing_img[:20], "..." if len(missing_img)>20 else "")
print("missing masks for images:", missing_msk[:20], "..." if len(missing_msk)>20 else "")

# 4) 페어 목록 저장(학습에서 이 파일만 읽게 하면 깔끔)
OUT = Path("pairs_100.csv")
with OUT.open("w", encoding="utf-8") as f:
    f.write("id,image,mask\n")
    for img_p, msk_p, i in pairs:
        f.write(f"{i},{img_p.as_posix()},{msk_p.as_posix()}\n")

print("saved:", OUT.resolve())
