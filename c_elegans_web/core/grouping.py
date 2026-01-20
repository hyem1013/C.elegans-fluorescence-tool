# c_elegans_web/core/grouping.py
import os
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

# =========================
# 최종 라벨(고정) - 12개만
# =========================
ORDERED_LABELS = [
    "Control", "6-OHDA", "Levo", "treatment",
    "E.V", "E.V(6)", "E.V(L)", "E.V(treat)",
    "daf-16", "daf-16(6)", "daf-16(L)", "daf-16(treat)"
]
ORDER_IDX = {k: i for i, k in enumerate(ORDERED_LABELS)}

# =========================
# 유틸
# =========================
def _is_hidden(path: str) -> bool:
    base = os.path.basename(path)
    return base.startswith(".") or base.startswith("._")

def _norm(path: str) -> str:
    return path.replace("\\", "/").strip()

def _split(rel_path: str) -> Tuple[List[str], str]:
    rel_path = _norm(rel_path)
    parts = rel_path.split("/")
    folders = parts[:-1] if len(parts) > 1 else []
    filename = parts[-1]
    return folders, filename

def _stem(filename: str) -> str:
    return os.path.splitext(os.path.basename(filename))[0]

def _clean(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s

# =========================
# 키워드 패턴 (base/cond)
# =========================
RGX_EV = re.compile(r"\b(e\.?v\.?|ev|vehicle|empty[_\s-]*vector)\b", re.I)
RGX_DAF = re.compile(r"(daf[\s_-]*16)", re.I)
RGX_CTRL = re.compile(r"\b(c|ctrl|control)\b", re.I)

RGX_6 = re.compile(r"(6[\s_-]*ohda|6ohda|\b6\b)", re.I)
RGX_L = re.compile(r"(l[\s_-]*dopa|ldopa|levo|levodopa|\bl\b)", re.I)

# =========================
# 괄호 파싱 (일반/전각/대괄호/중괄호까지)
#   E.V(abc), E.V（abc）, E.V[abc], E.V{abc}
# =========================
PAREN_ANY = re.compile(
    r"^(?P<head>.*?)\s*[\(\[\{（]\s*(?P<inner>.*?)\s*[\)\]\}）]\s*$"
)

def _extract_bracket(token: str) -> Tuple[str, Optional[str]]:
    token = _clean(token)
    m = PAREN_ANY.match(token)
    if not m:
        return token, None
    head = _clean(m.group("head"))
    inner = _clean(m.group("inner"))
    return head, (inner if inner else None)

def _normalize_cond(inner: str) -> Optional[str]:
    """
    괄호 안 inner가 의미하는 조건을 통일:
    - 6 관련이면 "6"
    - levo 관련이면 "L"
    - 그 외면 "TREAT"
    """
    if not inner:
        return None
    if RGX_6.search(inner):
        return "6"
    if RGX_L.search(inner):
        return "L"
    return "TREAT"

# =========================
# treat 판정 시 제외할 "기술 폴더"
# =========================
IGNORE_FOLDERS = {
    "images","image","img","imgs",
    "masks","mask",
    "raw","data","dataset","datasets",
    "roi","rois",
    "result","results","output","outputs",
    "train","test","val","valid",
    "predict","pred","inference",
    "channel","green","gfp",
}

def _is_noise_folder(name: str) -> bool:
    n = _clean(name).lower()
    if not n:
        return True
    if n in IGNORE_FOLDERS:
        return True
    if re.fullmatch(r"[0-9]+'?(-[0-9]+)?", n):  # 숫자 폴더
        return True
    if len(n) <= 1:
        return True
    return False

# =========================
# 결정 구조체
# =========================
@dataclass
class GroupDecision:
    group: str
    ambiguous: bool
    reason: str

# =========================
# 핵심 결정 로직
# =========================
def decide_group(rel_path: str) -> GroupDecision:
    """
    반드시 12개 중 하나로 강제:
    Control, 6-OHDA, Levo, treatment,
    E.V, E.V(6), E.V(L), E.V(treat),
    daf-16, daf-16(6), daf-16(L), daf-16(treat)
    """
    if _is_hidden(rel_path):
        return GroupDecision("_ignore", False, "hidden")

    folders, filename = _split(rel_path)
    st = _stem(filename)

    # -------------------------
    # 1) base/cond를 결정하는 "강력한 힌트" 먼저 잡기
    #    - E.V(??) / daf-16(??) 형태면 inner로 cond 결정
    # -------------------------
    base_hint: Optional[str] = None   # "EV" / "DAF"
    cond_hint: Optional[str] = None   # "6" / "L" / "TREAT"

    # 폴더 + 파일 stem 모두에서 bracket 구조 확인
    for tok in folders + [st]:
        tok = _clean(tok)
        if not tok:
            continue

        head, inner = _extract_bracket(tok)
        if inner is None:
            continue

        # head가 EV/daf-16인지 확인 (head 쪽에 EV/DAF 키워드가 들어있으면 인정)
        if RGX_EV.search(head):
            base_hint = "EV"
            cond_hint = _normalize_cond(inner) or cond_hint
        if RGX_DAF.search(head):
            base_hint = "DAF"
            cond_hint = _normalize_cond(inner) or cond_hint

        # head가 없고 token 자체가 "E.V(…)"처럼만 있는 경우도 head에 잡힘

    # -------------------------
    # 2) 전체 텍스트 만들기 (폴더/파일)
    # -------------------------
    tokens = [_clean(x) for x in folders] + [_clean(st)]
    text = " / ".join([t for t in tokens if t])

    # -------------------------
    # 3) base 결정
    #    - bracket 기반 힌트가 있으면 그게 최우선
    #    - 아니면 전체 텍스트에서 탐색 (DAF가 EV보다 우선)
    # -------------------------
    base = "WT"
    if base_hint == "EV":
        base = "EV"
    if base_hint == "DAF":
        base = "DAF"

    if base == "WT":
        if RGX_EV.search(text):
            base = "EV"
        if RGX_DAF.search(text):
            base = "DAF"

    # -------------------------
    # 4) condition 결정
    #    우선순위: bracket 힌트 > 6 > L > treat > none
    # -------------------------
    if cond_hint in ("6", "L", "TREAT"):
        cond = cond_hint
    else:
        if RGX_6.search(text):
            cond = "6"
        elif RGX_L.search(text):
            cond = "L"
        else:
            # treat 판정:
            # - base/cond/control 키워드도 아니고 기술폴더도 아닌 "물질 폴더"가 있으면 treat
            treat_hit = False
            for f in folders:
                f = _clean(f)
                if not f:
                    continue

                # bracket 안(inner)이 존재하면(그리고 6/L이 아니면) treat로 간주했어야 함
                # 위에서 못 잡았을 수 있으니 한 번 더:
                head2, inner2 = _extract_bracket(f)
                if inner2:
                    c2 = _normalize_cond(inner2)
                    if c2 == "TREAT":
                        treat_hit = True
                        break
                    # c2가 6/L이면 위에서 걸렸어야 하지만 혹시 몰라:
                    if c2 == "6":
                        return _final(base, "6", "inner6_fallback")
                    if c2 == "L":
                        return _final(base, "L", "innerL_fallback")

                low = f.lower()
                if _is_noise_folder(low):
                    continue
                if RGX_EV.search(low) or RGX_DAF.search(low) or RGX_CTRL.search(low):
                    continue
                if RGX_6.search(low) or RGX_L.search(low):
                    continue

                # 여기 남는 건 '물질/처치명'으로 간주
                treat_hit = True
                break

            cond = "TREAT" if treat_hit else "NONE"

    return _final(base, cond, "ok")

def _final(base: str, cond: str, reason: str) -> GroupDecision:
    # base: WT/EV/DAF, cond: NONE/6/L/TREAT
    if base == "WT":
        if cond == "NONE":
            return GroupDecision("Control", False, f"WT+NONE:{reason}")
        if cond == "6":
            return GroupDecision("6-OHDA", False, f"WT+6:{reason}")
        if cond == "L":
            return GroupDecision("Levo", False, f"WT+L:{reason}")
        return GroupDecision("treatment", False, f"WT+TREAT:{reason}")

    if base == "EV":
        if cond == "NONE":
            return GroupDecision("E.V", False, f"EV+NONE:{reason}")
        if cond == "6":
            return GroupDecision("E.V(6)", False, f"EV+6:{reason}")
        if cond == "L":
            return GroupDecision("E.V(L)", False, f"EV+L:{reason}")
        return GroupDecision("E.V(treat)", False, f"EV+TREAT:{reason}")

    # base == DAF
    if cond == "NONE":
        return GroupDecision("daf-16", False, f"DAF+NONE:{reason}")
    if cond == "6":
        return GroupDecision("daf-16(6)", False, f"DAF+6:{reason}")
    if cond == "L":
        return GroupDecision("daf-16(L)", False, f"DAF+L:{reason}")
    return GroupDecision("daf-16(treat)", False, f"DAF+TREAT:{reason}")

def build_group_table(rel_paths: List[str]) -> Tuple[List[Dict], Dict[str, int], List[str]]:
    rows: List[Dict] = []
    counts: Dict[str, int] = {}
    ambiguous_groups = set()

    for rel in rel_paths:
        if _is_hidden(rel):
            continue

        folders, filename = _split(rel)
        d = decide_group(rel)
        if d.group == "_ignore":
            continue

        r = {
            "filename": filename,
            "rel_path": _norm(rel),
            "token": _stem(filename),
            "group": d.group,
            "ambiguous": "YES" if d.ambiguous else "NO",
            "reason": d.reason,
        }
        rows.append(r)
        counts[d.group] = counts.get(d.group, 0) + 1
        if d.ambiguous:
            ambiguous_groups.add(d.group)

    # counts는 고정 순서로
    counts_sorted = dict(sorted(counts.items(), key=lambda kv: (ORDER_IDX.get(kv[0], 999), kv[0])))

    return rows, counts_sorted, sorted(list(ambiguous_groups))
