# c_elegans_web/core/grouping.py
import os
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

#### Module 1: 라벨/정렬 기준
# 최종 그룹 라벨(12개)과 정렬 인덱스 정의
ORDERED_LABELS = [
    "Control", "6-OHDA", "Levodopa", "Treatment",
    "E.V", "E.V(6)", "E.V(L)", "E.V(Treat)",
    "daf-16", "daf-16(6)", "daf-16(L)", "daf-16(Treat)"
]
ORDER_IDX = {k: i for i, k in enumerate(ORDERED_LABELS)}

#### Module 2: 경로/문자열 유틸
# 숨김 파일, 경로 분해, 문자열 정리용 함수 모음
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

#### Module 3: 키워드 패턴
# 그룹 판정을 위한 정규식 패턴 모음
RGX_EV = re.compile(r"(?<![0-9a-z])(?:e\.?\s*v\.?|ev|vehicle|empty[_\s-]*vector)(?:\s*[_-]?\s*\d+)?(?![0-9a-z])", re.I)
RGX_DAF = re.compile(r"(?<![0-9a-z])(?:daf[\s_-]*16)(?:\s*[_-]?\s*\d+)?(?![0-9a-z])", re.I)
RGX_CTRL = re.compile(r"(?<![0-9a-z])(?:ctrl|control)(?:\s*[_-]?\s*\d+)?(?![0-9a-z])", re.I)

RGX_6 = re.compile(r"(?<![0-9a-z])(?:6[\s_-]*ohda|6ohda)(?:\s*[_-]?\s*\d+)?(?![0-9a-z])|(?<![0-9a-z])6(?![0-9a-z])", re.I)
RGX_L = re.compile(r"(?<![0-9a-z])(?:l[\s_-]*dopa|ldopa|levo|levodopa|l)(?:\s*[_-]?\s*\d+)?(?![0-9a-z])", re.I)
RGX_T = re.compile(r"(?<![0-9a-z])(?:treat(?:ment)?|drug|t)(?:\s*[_-]?\s*\d+)?(?![0-9a-z])", re.I)

#### Module 4: 괄호 파싱
# 괄호 안 조건을 추출해 6/L/TREAT로 정규화
# E.V(abc), E.V（abc）, E.V[abc], E.V{abc}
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
    if RGX_T.search(inner):
        return "TREAT"
    return "TREAT"

def _explicit_cond_token(token: str) -> Optional[str]:
    n = _clean(token).lower()
    compact = n.replace(" ", "").replace(".", "")
    if compact in ("6", "6ohda", "6-ohda"):
        return "6"
    if compact in ("l", "ldopa", "l-dopa", "levo", "levodopa"):
        return "L"
    if compact in ("t", "treat", "treatment", "drug"):
        return "TREAT"
    return None

#### Module 5: 잡음 폴더 필터
# treat 판정 시 제외할 "기술 폴더"
IGNORE_FOLDERS = {
    "images","image","img","imgs",
    "masks","mask",
    "raw","data","dataset","datasets",
    "roi","rois",
    "result","results","output","outputs",
    "train","test","val","valid",
    "predict","pred","inference",
    "channel","green","gfp",
    "rep","reps","replicate","replicates","repeat",
    "sample","samples","worm","worms","plate","plates",
}

def _is_noise_folder(name: str) -> bool:
    n = _clean(name).lower()
    if not n:
        return True
    if n in IGNORE_FOLDERS:
        return True
    if re.fullmatch(r"(rep|reps|replicate|repeat|sample|worm|plate)[_-]?\d*", n):
        return True
    if re.fullmatch(r"[0-9]+'?(-[0-9]+)?", n):  # 숫자 폴더
        return True
    if len(n) <= 1:
        return True
    return False

#### Module 6: 결과 구조체
# 그룹 판정 결과 저장용 타입
@dataclass
class GroupDecision:
    group: str
    ambiguous: bool
    reason: str

#### Module 7: 그룹 판정 로직
# 경로/파일명을 기준으로 12개 그룹 중 하나로 매핑
def decide_group(rel_path: str) -> GroupDecision:
    """
    반드시 12개 중 하나로 강제:
    Control, 6-OHDA, Levodopa, Treatment,
    E.V, E.V(6), E.V(L), E.V(Treat),
    daf-16, daf-16(6), daf-16(L), daf-16(Treat)
    """
    if _is_hidden(rel_path):
        return GroupDecision("_ignore", False, "hidden")

    folders, filename = _split(rel_path)
    st = _stem(filename)

    # 1) 괄호 힌트로 base/cond 결정 (E.V(??), daf-16(??))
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

        # head에 EV/DAF 키워드가 있으면 base 힌트로 인정
        if RGX_EV.search(head):
            base_hint = "EV"
            cond_hint = _normalize_cond(inner) or cond_hint
        if RGX_DAF.search(head):
            base_hint = "DAF"
            cond_hint = _normalize_cond(inner) or cond_hint


    # 2) 폴더/파일 전체 텍스트 구성
    tokens = [_clean(x) for x in folders] + [_clean(st)]
    text = " / ".join([t for t in tokens if t])

    # 3) base 결정 (힌트 우선, 없으면 텍스트 탐색)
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

    # 4) cond 결정 (우선순위: 괄호 힌트 > 폴더/파일의 6/L/TREAT > treat > none)
    if cond_hint in ("6", "L", "TREAT"):
        cond = cond_hint
    else:
        cond = None
        for f in folders:
            tok = _clean(f)
            if not tok:
                continue

            explicit = _explicit_cond_token(tok)
            if explicit:
                cond = explicit
                break

            low = tok.lower()
            if _is_noise_folder(low):
                continue
            if RGX_6.search(tok):
                cond = "6"
                break
            if RGX_L.search(tok):
                cond = "L"
                break
            if RGX_T.search(tok):
                cond = "TREAT"
                break

        if cond is None:
            explicit_st = _explicit_cond_token(st)
            if explicit_st:
                cond = explicit_st
            elif RGX_6.search(st):
                cond = "6"
            elif RGX_L.search(st):
                cond = "L"
            elif RGX_T.search(st):
                cond = "TREAT"

        if cond is None:
            # treat 판정: 키워드/기술폴더가 아닌 폴더가 있으면 treat
            treat_hit = False
            for f in folders:
                f = _clean(f)
                if not f:
                    continue

                # bracket inner가 있으면 한번 더 cond 판정
                head2, inner2 = _extract_bracket(f)
                if inner2:
                    c2 = _normalize_cond(inner2)
                    if c2 == "TREAT":
                        treat_hit = True
                        break
                    # 6/L이면 즉시 확정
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

                # 남는 폴더는 처치명으로 간주
                treat_hit = True
                break

            cond = "TREAT" if treat_hit else "NONE"

    return _final(base, cond, "ok")

#### Module 8: 최종 라벨 매핑
# base/cond 조합을 최종 그룹명으로 변환
def _final(base: str, cond: str, reason: str) -> GroupDecision:
    # base: WT/EV/DAF, cond: NONE/6/L/TREAT
    if base == "WT":
        if cond == "NONE":
            return GroupDecision("Control", False, f"WT+NONE:{reason}")
        if cond == "6":
            return GroupDecision("6-OHDA", False, f"WT+6:{reason}")
        if cond == "L":
            return GroupDecision("Levodopa", False, f"WT+L:{reason}")
        return GroupDecision("Treatment", False, f"WT+TREAT:{reason}")

    if base == "EV":
        if cond == "NONE":
            return GroupDecision("E.V", False, f"EV+NONE:{reason}")
        if cond == "6":
            return GroupDecision("E.V(6)", False, f"EV+6:{reason}")
        if cond == "L":
            return GroupDecision("E.V(L)", False, f"EV+L:{reason}")
        return GroupDecision("E.V(Treat)", False, f"EV+TREAT:{reason}")

    # base == DAF
    if cond == "NONE":
        return GroupDecision("daf-16", False, f"DAF+NONE:{reason}")
    if cond == "6":
        return GroupDecision("daf-16(6)", False, f"DAF+6:{reason}")
    if cond == "L":
        return GroupDecision("daf-16(L)", False, f"DAF+L:{reason}")
    return GroupDecision("daf-16(Treat)", False, f"DAF+TREAT:{reason}")

#### Module 9: 그룹 테이블 생성
# 파일 목록을 그룹/카운트 테이블로 정리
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
