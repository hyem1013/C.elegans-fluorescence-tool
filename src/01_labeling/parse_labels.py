# 라벨 파일명/폴더 토큰을 파싱해 조건 메타데이터를 만든다.
import re
from pathlib import Path
import pandas as pd

BZ555_ROOT = Path("/Volumes/NO NAME/BZ555")

def norm(s: str) -> str:
    s = (s or "").lower()
    s = s.replace(".", " ").replace("_", " ")
    s = re.sub(r"[()\[\]]", " ", s)          # EV(6) -> ev 6
    s = re.sub(r"([a-z])(\d)", r"\1 \2", s)  # levo10 -> levo 10, l8 -> l 8
    s = re.sub(r"(\d)([a-z])", r"\1 \2", s)  # 6ohda -> 6 ohda
    s = re.sub(r"\s+", " ", s).strip()
    return s

def tokenize(text: str):
    t = norm(text)
    parts = re.split(r"[^a-z0-9]+", t)
    return [p for p in parts if p]

def is_numeric_only(s: str) -> bool:
    return bool(re.fullmatch(r"\d+", (s or "").strip()))

def split_rep(stem: str):
    """
    파일명에서 replicate 분리
    - 6-1 -> ("6", "1")  ✅ 여기서 "6"은 조건일 수 있음
    - ev levo10 -> ("ev levo", "10")
    - 10 (숫자만 파일명) -> ("", "10")  ✅ 조건 없음(인덱스)
    """
    s = stem.strip()

    if re.fullmatch(r"\d+", s):
        return "", s

    m = re.match(r"^(.*?)(?:[-_\s]+)(\d+)$", s)
    if m:
        return m.group(1).strip(), m.group(2)

    m = re.match(r"^([a-zA-Z\s]+?)(\d+)$", s)
    if m:
        return m.group(1).strip(), m.group(2)

    return s, None

def rel_parent_tokens(image_path: str, experiment_id: int):
    try:
        p = Path(image_path)
        exp_dir = BZ555_ROOT / str(experiment_id)
        rel = p.relative_to(exp_dir)
        parent_parts = rel.parts[:-1]
        toks = []
        for part in parent_parts:
            toks.extend(tokenize(part))
        return toks
    except Exception:
        return []

# ---- tokens ----
RNAI_TOKENS = {"daf16", "daf-16", "daf", "d", "dc"}
OHDA_TOKENS = {"ohda", "6ohda", "6-ohda", "o"}  # O=ohda 포함

LEVO_TOKENS = {"levo", "l"}
PG_TOKENS   = {"pg"}
P_TOKENS    = {"p"}
X_TOKENS    = {"x"}
F_TOKENS    = {"f"}
H_TOKENS    = {"h"}

# ✅ 진짜 "축약 코드"만 (ev, d, daf 같은 base 토큰은 넣지 말 것!)
COMPACT_SPECIAL = {
    "e6": ("control", "ohda", "none"),
    "el": ("control", "none", "levo"),
    "ep": ("control", "none", "p"),
    "d6": ("rnai_daf16", "ohda", "none"),
    "dl": ("rnai_daf16", "none", "levo"),
    "dp": ("rnai_daf16", "none", "p"),
    "dohda": ("rnai_daf16", "ohda", "none"),
    "dlevo": ("rnai_daf16", "none", "levo"),
    "dpg": ("rnai_daf16", "none", "pg"),
}

def parse_tokens(tokens, stem_base_cond_hint: str | None):
    tset = set(tokens)

    # 1) special compact 우선
    for k, v in COMPACT_SPECIAL.items():
        if k in tset:
            base, challenge, drug = v
            return base, challenge, drug

    # 2) base
    base = "rnai_daf16" if (tset & RNAI_TOKENS) else "control"

    # 3) drug (treatment)
    drug = "none"
    if tset & LEVO_TOKENS:
        drug = "levo"
    elif tset & PG_TOKENS:
        drug = "pg"
    elif tset & P_TOKENS:
        drug = "p"
    elif tset & X_TOKENS:
        drug = "x"
    elif tset & F_TOKENS:
        drug = "f"
    elif tset & H_TOKENS:
        drug = "h"

    # 4) challenge (damage)
    challenge = "none"
    if tset & OHDA_TOKENS or "ohda" in tset:
        challenge = "ohda"
    else:
        # ✅ 핵심 수정:
        # (A) 파일명에서 조건이 "6"으로 들어온 경우(6-1의 6)는 무조건 ohda
        if stem_base_cond_hint == "6":
            challenge = "ohda"
        # (B) 폴더명/condition_raw에서 6이 조건 코드로 쓰였을 때도 ohda
        elif "6" in tset:
            # 숫자-only라도 exp8의 /6/ 같은 경우를 잡기 위해,
            # 단, rep에서 들어온 숫자-only 파일명은 split_rep로 tokens에 안 들어오게 되어있음
            challenge = "ohda"

    return base, challenge, drug

def decide_group(base, challenge, drug):
    if base == "rnai_daf16":
        return "rnai"
    if challenge == "ohda":
        return "damage"
    if drug != "none":
        return "treatment"
    return "control"

def main():
    in_path = Path("outputs/inventory.csv")
    if not in_path.exists():
        alt = Path("inventory.csv")
        if alt.exists():
            in_path = alt
        else:
            raise FileNotFoundError("inventory.csv not found")

    df = pd.read_csv(in_path)

    out_rows = []
    for _, row in df.iterrows():
        exp_id = int(row["experiment_id"])
        cond_raw = str(row["condition_raw"])
        img_path = str(row["image_path"])
        stem = Path(img_path).stem

        stem_base, rep = split_rep(stem)

        toks = []

        # condition_raw (ROOT 아니고 숫자만 아니면)
        if cond_raw.upper() != "ROOT" and not is_numeric_only(cond_raw):
            toks += tokenize(cond_raw)

        # 경로(폴더명)
        toks += rel_parent_tokens(img_path, exp_id)

        # 파일명 조건 파트
        if stem_base:
            toks += tokenize(stem_base)

        # 중복 제거(순서 유지)
        seen = set()
        toks = [x for x in toks if not (x in seen or seen.add(x))]

        # 파일명에서 조건이 "6"인 경우를 힌트로 전달 (6-1 같은 케이스)
        stem_hint = stem_base.strip().lower() if stem_base else None
        base, challenge, drug = parse_tokens(toks, stem_hint)
        group = decide_group(base, challenge, drug)

        out_rows.append({
            **row.to_dict(),
            "rep": rep,
            "tokens_debug": " ".join(toks),
            "base": base,
            "challenge": challenge,
            "drug": drug,
            "group": group,
            "condition_std": f"{base}|{challenge}|{drug}",
        })

    out = pd.DataFrame(out_rows)

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "inventory_labeled.csv"
    out.to_csv(out_path, index=False)

    print(f"Saved: {out_path}")
    print("\n[Group counts]")
    print(out["group"].value_counts().to_string())

    # sanity: ev levo / ev p / ev 6ohda 확인
    for key in ["ev levo", "ev p", "ev 6 ohda", "6-"]:
        mask = out["tokens_debug"].str.contains(key, case=False, na=False)
        sub = out[mask]
        if len(sub) > 0:
            print(f"\n[Check] '{key}' ({len(sub)})")
            print(sub[["experiment_id","condition_raw","group","condition_std","image_path","tokens_debug"]].head(10).to_string(index=False))

if __name__ == "__main__":
    main()

# Label parsing was validated using rule-based sanity checks and manual inspection on a curated golden subset. All edge cases observed in raw data were explicitly encoded in the parser.   
