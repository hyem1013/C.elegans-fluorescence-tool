from __future__ import annotations

import json
import math
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover
    scipy_stats = None

try:
    import openpyxl
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Font, PatternFill, Alignment
except Exception as e:  # pragma: no cover
    raise ImportError("openpyxl is required for Excel export") from e


CODE_VERSION = "reporting_v4_lab_formula_compat"

#### Module 1: 라벨/정렬 기준
# 그룹 표준 라벨과 정렬 인덱스 정의
ORDERED_LABELS = [
    "Control", "6-OHDA", "Levodopa", "Treatment",
    "E.V", "E.V(6)", "E.V(L)", "E.V(Treat)",
    "daf-16", "daf-16(6)", "daf-16(L)", "daf-16(Treat)",
]
ORDER_IDX = {k: i for i, k in enumerate(ORDERED_LABELS)}

#### Module 2: 공용 유틸
# 디렉터리, 경로, 컬럼 식별 등 공통 기능
def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _unique_result_dir(out_root: str, prefix: str = "result") -> Path:
    base = Path(out_root) / f"{prefix}_{datetime.now().strftime('%Y-%m-%d')}"
    if not base.exists():
        return base
    i = 1
    while True:
        cand = Path(f"{base}_{i:02d}")
        if not cand.exists():
            return cand
        i += 1


def _id_col(df: pd.DataFrame) -> str:
    if "filename" in df.columns:
        return "filename"
    if "image_id" in df.columns:
        return "image_id"
    raise ValueError("df must contain 'filename' or 'image_id'")


#### Module 3: 그룹 정규화
# 입력 그룹명을 표준 라벨로 정리
def _canonical_group(name: str) -> str:
    """
    - 고정 라벨: Control / 6-OHDA / Levodopa / Treatment
    - RNAi: E.V / E.V(6)/E.V(L)/E.V(Treat), daf-16 / daf-16(6)/(L)/(Treat)
    - 괄호 안에 물질명이 들어와도:
        E.V(???) -> E.V(Treat)
        daf-16(???) -> daf-16(Treat)
      단, (6), (L)은 그대로 유지
    - ORDERED_LABELS에 없는 것은 그대로 반환 (Other 커스텀 라벨로 취급)
    """
    s = str(name or "").strip()
    if not s:
        return s

    low = s.lower().strip()

    # 공통 정규화 (공백/언더스코어/하이픈 제거)
    low_compact = low.replace(" ", "").replace("_", "").replace("-", "")

    # WT 표기 통일
    wt_map = {
        "control": "Control",
        "ctrl": "Control",
        "6ohda": "6-OHDA",
        "6": "6-OHDA",
        "levo": "Levodopa",
        "levodopa": "Levodopa",
        "ldopa": "Levodopa",
        "treat": "Treatment",
        "treatment": "Treatment",
    }
    if low_compact in wt_map:
        return wt_map[low_compact]

    # 숫자 접미형 라벨(예: Levodopa10, control2)도 표준 그룹으로 통일
    if re.fullmatch(r"(levo|levodopa|ldopa)\d+", low_compact):
        return "Levodopa"
    if re.fullmatch(r"(control|ctrl)\d+", low_compact):
        return "Control"
    if re.fullmatch(r"(treat|treatment)\d+", low_compact):
        return "Treatment"
    if re.fullmatch(r"6ohda\d+", low_compact):
        return "6-OHDA"

    # E.V 계열 표기 통일
    if low_compact in ("ev", "e.v", "e.v.", "vehicle", "emptyvector"):
        return "E.V"

    # ev( ... ) 변형 처리
    m_ev = re.match(r"^(e\.?v)\((.+)\)$", low.replace(" ", ""))
    if m_ev:
        inside = m_ev.group(2).strip().lower()
        inside_compact = inside.replace(" ", "").replace("_", "").replace("-", "")
        if inside_compact in ("6", "6ohda"):
            return "E.V(6)"
        if inside_compact in ("l", "levo", "levodopa", "ldopa"):
            return "E.V(L)"
        # 나머지는 전부 treat로 강제
        return "E.V(Treat)"

    # daf-16 계열 표기 통일
    if low_compact in ("daf16", "daf-16", "daf_16"):
        return "daf-16"

    m_daf = re.match(r"^(daf[-_]?16)\((.+)\)$", low.replace(" ", ""))
    if m_daf:
        inside = m_daf.group(2).strip().lower()
        inside_compact = inside.replace(" ", "").replace("_", "").replace("-", "")
        if inside_compact in ("6", "6ohda"):
            return "daf-16(6)"
        if inside_compact in ("l", "levo", "levodopa", "ldopa"):
            return "daf-16(L)"
        return "daf-16(Treat)"

    # 이미 표준 라벨인 경우
    direct_map = {
        "e.v(6)": "E.V(6)",
        "e.v(l)": "E.V(L)",
        "e.v(treat)": "E.V(Treat)",
        "daf-16(6)": "daf-16(6)",
        "daf-16(l)": "daf-16(L)",
        "daf-16(treat)": "daf-16(Treat)",
    }
    if low in direct_map:
        return direct_map[low]

    # 그 외는 커스텀 라벨로 유지
    return s


#### Module 4: 통계/모드 판정
# 그룹 정렬, 유의성, t-test 등 계산
def _group_sort_key(g: str) -> Tuple[int, str]:
    canon = _canonical_group(g)
    return (ORDER_IDX.get(canon, 999), str(canon))


def _star(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _ttest_equalvar(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    if scipy_stats is None:
        raise RuntimeError("scipy is required for p-value calculation. Please install scipy.")

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan

    t, p = scipy_stats.ttest_ind(a, b, equal_var=True)
    df = float(len(a) + len(b) - 2)
    return float(t), df, float(p)


def detect_mode(present_groups: List[str]) -> str:
    """그룹 구성에 따라 wt/rnai 모드 판정"""
    gset = set(present_groups)
    for g in gset:
        if str(g).startswith("E.V") or str(g).startswith("daf-16"):
            return "rnai"
    return "wt"


def baseline_of(group: str, mode: str, present_groups: Optional[set[str]] = None) -> Optional[str]:
    """그룹별 baseline(손상군) 라벨 결정"""
    g = group
    gset = present_groups or set()

    if mode == "rnai":
        if g.startswith("E.V"):
            if "E.V(6)" in gset:
                return "E.V(6)"
            if "6-OHDA" in gset:
                return "6-OHDA"
            return None
        if g.startswith("daf-16"):
            if "daf-16(6)" in gset:
                return "daf-16(6)"
            if "6-OHDA" in gset:
                return "6-OHDA"
            return None
        if "6-OHDA" in gset:
            return "6-OHDA"
        if "E.V(6)" in gset:
            return "E.V(6)"
        if "daf-16(6)" in gset:
            return "daf-16(6)"
        return None

    # WT 모드
    if g != "6-OHDA":
        if gset and "6-OHDA" not in gset:
            return None
        return "6-OHDA"

    return None


def control_of(group: str, mode: str, present_groups: Optional[set[str]] = None) -> Optional[str]:
    """그룹별 control(정상군) 라벨 결정"""
    g = group
    gset = present_groups or set()

    if mode == "rnai":
        if g.startswith("E.V"):
            if "E.V" in gset:
                return "E.V"
            if "Control" in gset:
                return "Control"
            return None
        if g.startswith("daf-16"):
            if "daf-16" in gset:
                return "daf-16"
            if "Control" in gset:
                return "Control"
            return None
        if "Control" in gset:
            return "Control"
        if "E.V" in gset:
            return "E.V"
        if "daf-16" in gset:
            return "daf-16"
        return None

    if gset and "Control" not in gset:
        return None
    return "Control"


#### Module 5: 요약/비교 테이블
# 요약 통계와 비교쌍 생성
def _summary_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("group")["corrected_intensity"]
    out = g.agg(count="count", mean="mean", std="std").reset_index()
    out["sem"] = out["std"] / np.sqrt(out["count"].replace(0, np.nan))
    out = out.sort_values("group", key=lambda s: s.map(_group_sort_key)).reset_index(drop=True)
    return out


def _build_comparisons(present_groups: List[str], mode: str) -> List[Tuple[str, str, str]]:
    """각 그룹을 해당 baseline(손상군)과 비교"""
    gset = set(present_groups)
    comps: List[Tuple[str, str, str]] = []
    for a in sorted(gset, key=_group_sort_key):
        b = baseline_of(a, mode, gset)
        if not b or a == b:
            continue
        if b not in gset:
            continue
        comps.append((f"{a} vs {b}", a, b))
    return comps


def _stats_table(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    groups = df["group"].unique().tolist()
    comps = _build_comparisons(groups, mode)

    rows: List[Dict[str, object]] = []
    for name, a, b in comps:
        arr_a = df.loc[df["group"] == a, "corrected_intensity"].values
        arr_b = df.loc[df["group"] == b, "corrected_intensity"].values
        if np.isfinite(arr_a).sum() < 2 or np.isfinite(arr_b).sum() < 2:
            continue
        t, dfree, p = _ttest_equalvar(arr_a, arr_b)
        rows.append({
            "comparison": name,
            "group_a": a,
            "group_b": b,
            "t": t,
            "df": dfree,
            "p_value": p,
            "sig": _star(p),
            "n_a": int(np.isfinite(arr_a).sum()),
            "n_b": int(np.isfinite(arr_b).sum()),
        })
    return pd.DataFrame(rows)


def _baseline_p_map(stats_df: pd.DataFrame, present_groups: List[str], mode: str) -> Dict[str, float]:
    """baseline 비교 p-value만 추려 그룹별로 매핑"""
    p_map: Dict[str, float] = {}
    if stats_df is None or stats_df.empty:
        return p_map
    gset = set(present_groups)

    for r in stats_df.to_dict("records"):
        a = r.get("group_a")
        b = r.get("group_b")
        p = r.get("p_value")
        if not (isinstance(a, str) and isinstance(b, str)):
            continue
        if p is None or not np.isfinite(p):
            continue
        base = baseline_of(a, mode, gset)
        if base and b == base:
            p_map[a] = float(p)

    return p_map


def _percent_of_control_table(summary: pd.DataFrame, mode: str) -> pd.DataFrame:
    """워크북의 '백분율(%)'과 동일하게 control 평균 대비 % 계산"""
    if summary is None or summary.empty:
        return pd.DataFrame(columns=["group", "control_group", "baseline_group", "PercentOfControl"])

    summ = summary.set_index("group")
    gset = set(summary["group"].tolist())
    rows: List[Dict[str, object]] = []
    for g in summary["group"].tolist():
        ctrl = control_of(g, mode, gset)
        base = baseline_of(g, mode, gset)
        mean = float(summ.loc[g, "mean"])

        if ctrl and ctrl in summ.index:
            mean_ctrl = float(summ.loc[ctrl, "mean"])
            pct = (mean / mean_ctrl * 100.0) if mean_ctrl != 0 else np.nan
        else:
            pct = np.nan

        rows.append({
            "group": g,
            "control_group": ctrl,
            "baseline_group": base,
            "PercentOfControl": pct,
        })
    return pd.DataFrame(rows)


def _ev_reference_table(summary: pd.DataFrame) -> pd.DataFrame:
    """워크북 마지막 'E.V 기준'처럼 E.V 평균 대비 % 계산"""
    if summary is None or summary.empty or "E.V" not in set(summary["group"].tolist()):
        return pd.DataFrame(columns=["group", "PercentVsEV"])

    summ = summary.set_index("group")
    ev_mean = float(summ.loc["E.V", "mean"])
    rows: List[Dict[str, object]] = []
    for g in summary["group"].tolist():
        mean = float(summ.loc[g, "mean"])
        pct = (mean / ev_mean * 100.0) if ev_mean != 0 else np.nan
        rows.append({"group": g, "PercentVsEV": pct})
    return pd.DataFrame(rows)


def _recovery_tables(summary: pd.DataFrame, mode: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """WT/RNAi 회복률 테이블 생성"""
    summ = summary.set_index("group")

    # WT recovery: 모든 WT/Other 그룹 계산 (Control, 6-OHDA 필요)
    wt_rows: List[Dict[str, object]] = []
    if "Control" in summ.index and "6-OHDA" in summ.index:
        mean_ctrl = float(summ.loc["Control", "mean"])
        mean_6 = float(summ.loc["6-OHDA", "mean"])
        denom = (mean_ctrl - mean_6)

        for g in summary["group"].tolist():
            # RNAi 라벨 제외하려면 아래 continue 활성화
            # if str(g).startswith("E.V") or str(g).startswith("daf-16"):
            #     continue
            mean = float(summ.loc[g, "mean"])
            sem = float(summ.loc[g, "sem"]) if np.isfinite(summ.loc[g, "sem"]) else np.nan
            n = int(summ.loc[g, "count"])
            percent_ctrl = (mean / mean_ctrl * 100.0) if mean_ctrl != 0 else np.nan
            recovery6 = ((mean - mean_6) / denom * 100.0) if denom != 0 else np.nan
            wt_rows.append({
                "group": g,
                "mean": mean,
                "sem": sem,
                "n": n,
                "PercentOfControl": percent_ctrl,
                "RecoveryFrom6": recovery6,
            })
    wt_recovery = pd.DataFrame(wt_rows)

    # RNAi recovery
    rnai_rows: List[Dict[str, object]] = []
    has_ev = ("E.V" in summ.index and "E.V(6)" in summ.index)
    has_daf = ("daf-16" in summ.index and "daf-16(6)" in summ.index)

    if has_ev and has_daf:
        mean_ev = float(summ.loc["E.V", "mean"])
        mean_ev6 = float(summ.loc["E.V(6)", "mean"])
        denom_ev = (mean_ev - mean_ev6)

        mean_daf = float(summ.loc["daf-16", "mean"])
        mean_daf6 = float(summ.loc["daf-16(6)", "mean"])
        denom_daf = (mean_daf - mean_daf6)

        def rec(mean_x: float, base: float, denom: float) -> float:
            if not np.isfinite(denom) or denom == 0:
                return np.nan
            return (mean_x - base) / denom * 100.0

        conditions = [
            ("Control", "E.V", "daf-16"),
            ("6-OHDA", "E.V(6)", "daf-16(6)"),
            ("Levodopa", "E.V(L)", "daf-16(L)"),
            ("Treatment", "E.V(Treat)", "daf-16(Treat)"),
        ]
        for label, evg, dafg in conditions:
            if evg not in summ.index or dafg not in summ.index:
                continue
            r_ev = rec(float(summ.loc[evg, "mean"]), mean_ev6, denom_ev)
            r_daf = rec(float(summ.loc[dafg, "mean"]), mean_daf6, denom_daf)
            rnai_rows.append({
                "condition": label,
                "Recovery_EV": r_ev,
                "Recovery_DAF": r_daf,
                "KD_effect": (r_daf - r_ev) if np.isfinite(r_ev) and np.isfinite(r_daf) else np.nan,
            })

    rnai_recovery = pd.DataFrame(rnai_rows)
    return wt_recovery, rnai_recovery


#### Module 6: 플롯 생성
# 박스플롯, 바플롯, 회복률 플롯 저장
def _group_color(group: str) -> str:
    g = str(group)
    if g in ("Control", "E.V", "daf-16"):
        return "#4E79A7"
    if g in ("6-OHDA", "E.V(6)", "daf-16(6)"):
        return "#E15759"
    if g in ("Levodopa", "E.V(L)", "daf-16(L)"):
        return "#59A14F"
    if g in ("Treatment", "E.V(Treat)", "daf-16(Treat)"):
        return "#F28E2B"
    return "#76B7B2"


def _save_percent_bar(
    labels: List[str],
    values: List[float],
    out_path: Path,
    title: str,
    groups: Optional[List[str]] = None,
    errors: Optional[List[float]] = None,
    p_map: Optional[Dict[str, float]] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(max(6.2, len(labels) * 1.05), 4.4))
    x = np.arange(len(labels))

    if len(labels) > 0:
        groups = groups or labels
        colors = [_group_color(g) for g in groups]
        yerr = errors if errors is not None and len(errors) == len(values) else None
        ax.bar(x, values, yerr=yerr, capsize=4, color=colors, edgecolor="#2A2A2A", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.axhline(100, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)

        tops = []
        for i, v in enumerate(values):
            if not np.isfinite(v):
                continue
            e = 0.0
            if yerr is not None and i < len(yerr) and np.isfinite(yerr[i]):
                e = float(yerr[i])
            tops.append(float(v) + e)
        vmax = max(tops) if tops else 100.0
        ypad = max(2.0, vmax * 0.04)
        upper = max(110.0, vmax + ypad * 2.2)
        ax.set_ylim(0, upper)

        if p_map:
            for i, g in enumerate(groups):
                p = p_map.get(g, np.nan)
                st = _star(p)
                if not (np.isfinite(p) and p <= 0.05 and st):
                    continue
                v = float(values[i]) if i < len(values) else 0.0
                e = 0.0
                if yerr is not None and i < len(yerr) and np.isfinite(yerr[i]):
                    e = float(yerr[i])
                ax.text(i, v + e + ypad, st, ha="center", va="bottom", fontsize=12)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])

    ax.set_ylabel("Percent (%)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def _save_plots(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    stats_df: pd.DataFrame,
    wt_recovery: pd.DataFrame,
    rnai_recovery: pd.DataFrame,
    out_dir: Path,
    mode: str,
) -> Dict[str, str]:
    _ensure_dir(out_dir)
    present = df["group"].unique().tolist()

    # RNAi 모드: 기존 박스플롯 + 랩실 계산식 3개 퍼센트 그래프
    # 1) E.V set (% of E.V), 2) daf-16 set (% of daf-16), 3) 8-group (% vs E.V)
    if mode == "rnai":
        # RNAi에서도 원래 보이던 분포 박스플롯 유지
        groups = [g for g in ORDERED_LABELS if g in present]
        groups += [g for g in sorted(present, key=_group_sort_key) if g not in groups]
        data = [df.loc[df["group"] == g, "corrected_intensity"].dropna().values for g in groups]
        baseline_p = _baseline_p_map(stats_df, present, mode)

        fig, ax = plt.subplots(figsize=(max(7, len(groups) * 1.05), 4.8))
        bp = ax.boxplot(data, labels=groups, showfliers=True, patch_artist=True)
        for patch, g in zip(bp["boxes"], groups):
            patch.set_facecolor(_group_color(g))
            patch.set_alpha(0.35)
            patch.set_edgecolor("#2A2A2A")
        for i, vals in enumerate(data, start=1):
            if len(vals) == 0:
                continue
            jitter = (np.random.rand(len(vals)) - 0.5) * 0.25
            ax.scatter(
                np.full_like(vals, i, dtype=float) + jitter,
                vals,
                s=11,
                color=_group_color(groups[i - 1]),
                alpha=0.8,
            )
        ax.set_ylabel("corrected_intensity")
        ax.set_title("Corrected intensity by group")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        p_box = out_dir / "boxplot.png"
        fig.savefig(p_box, dpi=250)
        plt.close(fig)

        summ = summary.set_index("group")
        gset = set(summary["group"].tolist())
        pct_map: Dict[str, float] = {}
        pct_sem_map: Dict[str, float] = {}
        ev_map: Dict[str, float] = {}
        ev_sem_map: Dict[str, float] = {}

        ev_mean = float(summ.loc["E.V", "mean"]) if "E.V" in summ.index else np.nan
        for g in summary["group"].tolist():
            mean = float(summ.loc[g, "mean"])
            sem = float(summ.loc[g, "sem"]) if np.isfinite(summ.loc[g, "sem"]) else np.nan

            ctrl = control_of(g, mode, gset)
            if ctrl and ctrl in summ.index:
                ctrl_mean = float(summ.loc[ctrl, "mean"])
                if ctrl_mean != 0:
                    pct_map[g] = mean / ctrl_mean * 100.0
                    pct_sem_map[g] = sem / ctrl_mean * 100.0 if np.isfinite(sem) else np.nan

            if np.isfinite(ev_mean) and ev_mean != 0:
                ev_map[g] = mean / ev_mean * 100.0
                ev_sem_map[g] = sem / ev_mean * 100.0 if np.isfinite(sem) else np.nan

        def _series(
            order: List[Tuple[str, str]],
            value_map: Dict[str, float],
            sem_map: Dict[str, float],
        ) -> Tuple[List[str], List[float], List[float], List[str]]:
            labels: List[str] = []
            values: List[float] = []
            sems: List[float] = []
            keys: List[str] = []
            for disp, key in order:
                if key in value_map and np.isfinite(value_map[key]):
                    labels.append(disp)
                    values.append(float(value_map[key]))
                    semv = sem_map.get(key, np.nan)
                    sems.append(float(semv) if np.isfinite(semv) else np.nan)
                    keys.append(key)
            return labels, values, sems, keys

        ev_order = [
            ("control", "E.V"),
            ("6-OHDA", "E.V(6)"),
            ("L-DOPA", "E.V(L)"),
            ("Treatment", "E.V(Treat)"),
        ]
        daf_order = [
            ("control", "daf-16"),
            ("6-OHDA", "daf-16(6)"),
            ("L-DOPA", "daf-16(L)"),
            ("Treatment", "daf-16(Treat)"),
        ]
        all8_order = [
            ("E.V", "E.V"),
            ("6-OHDA(E.V)", "E.V(6)"),
            ("L-DOPA(E.V)", "E.V(L)"),
            ("Treatment(E.V)", "E.V(Treat)"),
            ("RNAi daf-16", "daf-16"),
            ("6-OHDA(RNAi daf-16)", "daf-16(6)"),
            ("L-DOPA(RNAi daf-16)", "daf-16(L)"),
            ("Treatment(RNAi daf-16)", "daf-16(Treat)"),
        ]

        labels_ev, vals_ev, sem_ev, keys_ev = _series(ev_order, pct_map, pct_sem_map)
        labels_daf, vals_daf, sem_daf, keys_daf = _series(daf_order, pct_map, pct_sem_map)
        labels_8, vals_8, sem_8, keys_8 = _series(all8_order, ev_map, ev_sem_map)

        p_ev = out_dir / "bar_rnai_ev_set.png"
        p_daf = out_dir / "bar_rnai_daf_set.png"
        p_8 = out_dir / "bar_rnai_8group_evref.png"

        _save_percent_bar(
            labels_ev,
            vals_ev,
            p_ev,
            "RNAi PD - neuron (E.V set)",
            groups=keys_ev,
            errors=sem_ev,
            p_map=baseline_p,
        )
        _save_percent_bar(
            labels_daf,
            vals_daf,
            p_daf,
            "RNAi PD - neuron (daf-16 set)",
            groups=keys_daf,
            errors=sem_daf,
            p_map=baseline_p,
        )
        _save_percent_bar(
            labels_8,
            vals_8,
            p_8,
            "RNAi PD - neuron (E.V vs RNAi daf-16)",
            groups=keys_8,
            errors=sem_8,
            p_map=baseline_p,
        )

        # report 시트 A/H 배치 키에 4개 플롯 연결
        return {
            "boxplot": str(p_box),
            "bar_fluorescence": str(p_ev),
            "bar_recovery_wt": str(p_daf),
            "bar_recovery_rnai": str(p_8),
            "bar_rnai_ev_set": str(p_ev),
            "bar_rnai_daf_set": str(p_daf),
            "bar_rnai_8group_evref": str(p_8),
        }

    # 고정 라벨 우선 정렬 후 Other 추가
    groups = [g for g in ORDERED_LABELS if g in present]
    groups += [g for g in sorted(present, key=_group_sort_key) if g not in groups]

    data = [df.loc[df["group"] == g, "corrected_intensity"].dropna().values for g in groups]

    # 1) boxplot
    fig, ax = plt.subplots(figsize=(max(7, len(groups) * 1.05), 4.8))
    ax.boxplot(data, labels=groups, showfliers=True)
    for i, vals in enumerate(data, start=1):
        if len(vals) == 0:
            continue
        jitter = (np.random.rand(len(vals)) - 0.5) * 0.25
        ax.scatter(np.full_like(vals, i, dtype=float) + jitter, vals, s=10)
    ax.set_ylabel("corrected_intensity")
    ax.set_title("Corrected intensity by group")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    p_box = out_dir / "boxplot.png"
    fig.savefig(p_box, dpi=250)
    plt.close(fig)

    # 2) barplot mean ± SEM
    summ = summary.copy()
    summ["sort_key"] = summ["group"].map(lambda x: _group_sort_key(str(x)))
    summ = summ.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(max(6, len(summ) * 1.1), 5))
    x = np.arange(len(summ))

    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(summ))]
    ax.bar(x, summ["mean"].values, yerr=summ["sem"].values, capsize=4, color=colors)

    ax.set_xticks(x)
    ax.set_xticklabels(summ["group"].tolist(), rotation=30, ha="right")
    ax.set_ylabel("corrected_intensity")
    ax.set_title("Dopaminergic neuron fluorescence (Head − Background)")

    # 별표 표시: WT는 baseline, RNAi는 daf-16 쪽에 표시
    baseline_p = _baseline_p_map(stats_df, present, mode)
    ymax = float((summ["mean"] + summ["sem"].fillna(0)).max()) if len(summ) else 1.0
    ypad = ymax * 0.04 if np.isfinite(ymax) and ymax != 0 else 1.0

    for i, g in enumerate(summ["group"].tolist()):
        p = baseline_p.get(g, np.nan)
        st = _star(p)
        if np.isfinite(p) and p <= 0.05 and st:
            ax.text(
                i,
                float(summ.loc[i, "mean"]) + float(summ.loc[i, "sem"] or 0) + ypad,
                st,
                ha="center",
                va="bottom",
                fontsize=12,
            )

    fig.tight_layout()
    p_bar = out_dir / "bar_fluorescence.png"
    fig.savefig(p_bar, dpi=250)
    plt.close(fig)

    paths: Dict[str, str] = {
        "boxplot": str(p_box),
        "bar_fluorescence": str(p_bar),
    }

    # 3) WT recovery plot
    if wt_recovery is not None and not wt_recovery.empty:
        wt = wt_recovery.copy()
        wt["sort_key"] = wt["group"].map(lambda x: _group_sort_key(str(x)))
        wt = wt.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(max(7, len(wt) * 1.05), 4.2))
        x = np.arange(len(wt))
        ax.bar(x, wt["RecoveryFrom6"].values)
        ax.set_xticks(x)
        ax.set_xticklabels(wt["group"].tolist(), rotation=25, ha="right")
        ax.set_ylabel("Recovery index (%)")
        ax.set_title("Recovery index (Control = 100, 6-OHDA = 0)")
        fig.tight_layout()
        p_rec = out_dir / "bar_recovery_wt.png"
        fig.savefig(p_rec, dpi=250)
        plt.close(fig)
        paths["bar_recovery_wt"] = str(p_rec)

    # 4) RNAi recovery plot
    if rnai_recovery is not None and not rnai_recovery.empty:
        rr = rnai_recovery.copy().reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        x = np.arange(len(rr))
        width = 0.35
        ax.bar(x - width / 2, rr["Recovery_EV"].values, width=width, label="E.V")
        ax.bar(x + width / 2, rr["Recovery_DAF"].values, width=width, label="daf-16")
        ax.set_xticks(x)
        ax.set_xticklabels(rr["condition"].tolist(), rotation=0)
        ax.set_ylabel("Recovery (%)")
        ax.set_title("RNAi recovery (within-set baselines)")
        ax.legend()
        fig.tight_layout()
        p_rnai = out_dir / "bar_recovery_rnai.png"
        fig.savefig(p_rnai, dpi=250)
        plt.close(fig)
        paths["bar_recovery_rnai"] = str(p_rnai)

    return paths


#### Module 7: 엑셀 리포트
# per_image, summary, stats, recovery 시트 작성
def _write_excel(
    per_image: pd.DataFrame,
    summary: pd.DataFrame,
    stats_df: pd.DataFrame,
    wt_recovery: pd.DataFrame,
    rnai_recovery: pd.DataFrame,
    plot_paths: Dict[str, str],
    xlsx_path: Path,
    run_meta: dict,
    mode: str,
) -> None:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    header_font = Font(bold=True)
    header_fill = PatternFill("solid", fgColor="F2F2F2")
    wrap = Alignment(wrap_text=True, vertical="top")

    # lookup maps
    summary_map = summary.set_index("group")[["count", "mean", "std", "sem"]].to_dict(orient="index")
    present_groups = summary["group"].tolist()
    baseline_p = _baseline_p_map(stats_df, present_groups, mode)

    # ---------- Sheet1: per_image ----------
    ws = wb.create_sheet("per_image")
    headers = [
        "group", "idx", "filename", "roi_area_px",
        "head_intden", "bg_intden", "head_minus_bg",
        "mean", "std", "se", "t_test_pvalue", "sig",
    ]
    ws.append(headers)
    for c in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = header_font
        cell.fill = header_fill

    ws.freeze_panes = "A2"
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 6
    ws.column_dimensions["C"].width = 42
    ws.column_dimensions["D"].width = 12
    for col in "EFGHIJKL":
        ws.column_dimensions[col].width = 14

    per_sorted = per_image.copy().reset_index(drop=True)
    for i, r in per_sorted.iterrows():
        row = i + 2
        g = str(r.get("group", ""))

        head = r.get("head_intden", np.nan)
        bg = r.get("bg_intden", np.nan)
        corr = r.get("corrected_intensity", np.nan)

        sm = summary_map.get(g, {})
        mean = sm.get("mean", np.nan)
        std = sm.get("std", np.nan)
        se = sm.get("sem", np.nan)

        p = baseline_p.get(g, np.nan)
        sig = _star(p) if (np.isfinite(p) and p <= 0.05) else ""

        ws.cell(row=row, column=1, value=g)
        ws.cell(row=row, column=2, value=int(r.get("idx")))
        ws.cell(row=row, column=3, value=str(r.get("filename")))
        ws.cell(row=row, column=4, value=float(r.get("roi_area_px")) if pd.notna(r.get("roi_area_px")) else "")

        ws.cell(row=row, column=5, value=float(head) if pd.notna(head) else "")
        ws.cell(row=row, column=6, value=float(bg) if pd.notna(bg) else "")

        if pd.notna(head) and pd.notna(bg):
            ws.cell(row=row, column=7, value=float(head) - float(bg))
        else:
            ws.cell(row=row, column=7, value=float(corr) if pd.notna(corr) else "")

        ws.cell(row=row, column=8, value=float(mean) if np.isfinite(mean) else "")
        ws.cell(row=row, column=9, value=float(std) if np.isfinite(std) else "")
        ws.cell(row=row, column=10, value=float(se) if np.isfinite(se) else "")
        ws.cell(row=row, column=11, value=float(p) if np.isfinite(p) else "")
        ws.cell(row=row, column=12, value=sig)

    # ---------- Sheet2: report ----------
    wsr = wb.create_sheet("report")

    guide = (
        f"Calculation guide (mode={mode})\n\n"
        "1) head_minus_bg = head_intden - bg_intden\n"
        "2) corrected_intensity = head_minus_bg\n"
        "3) mean/std/se are computed in Python (Excel version independent)\n"
        "4) Student t-test (equal variance) p-values computed in Python\n"
        "5) Significance: * p<0.05, ** p<0.01, *** p<0.001\n"
        "6) PercentOfControl = mean(group) / mean(control_group) * 100\n"
        "7) E.V reference = mean(group) / mean(E.V) * 100 (if E.V exists)\n"
    )
    wsr["A1"] = guide
    wsr["A1"].alignment = wrap
    wsr.merge_cells("A1:G10")

    run_id = (run_meta or {}).get("run_id", "")
    wsr["A12"] = f"Run ID: {run_id}   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    wsr["A12"].font = header_font

    # Summary
    wsr["A14"] = "Summary"
    wsr["A14"].font = header_font
    summ_headers = ["group", "n", "mean", "std", "se"]
    for j, h in enumerate(summ_headers, start=1):
        cell = wsr.cell(row=15, column=j, value=h)
        cell.font = header_font
        cell.fill = header_fill

    summ2 = summary.copy()
    summ2["sort_key"] = summ2["group"].map(lambda x: _group_sort_key(str(x)))
    summ2 = summ2.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)

    for i, r in enumerate(summ2.to_dict("records"), start=16):
        wsr.cell(row=i, column=1, value=r.get("group"))
        wsr.cell(row=i, column=2, value=int(r.get("count")) if pd.notna(r.get("count")) else "")
        wsr.cell(row=i, column=3, value=float(r.get("mean")) if pd.notna(r.get("mean")) else "")
        wsr.cell(row=i, column=4, value=float(r.get("std")) if pd.notna(r.get("std")) else "")
        wsr.cell(row=i, column=5, value=float(r.get("sem")) if pd.notna(r.get("sem")) else "")

    # Stats
    wsr["H14"] = "Stats (Student t-test, equal variance)"
    wsr["H14"].font = header_font
    stats_headers = ["comparison", "group_a", "group_b", "t", "df", "p_value", "sig", "n_a", "n_b"]
    for j, h in enumerate(stats_headers, start=8):
        cell = wsr.cell(row=15, column=j, value=h)
        cell.font = header_font
        cell.fill = header_fill

    if stats_df is not None and not stats_df.empty:
        for i, r in enumerate(stats_df.to_dict("records"), start=16):
            p = r.get("p_value")
            p = float(p) if p is not None and np.isfinite(p) else np.nan
            wsr.cell(row=i, column=8, value=r.get("comparison"))
            wsr.cell(row=i, column=9, value=r.get("group_a"))
            wsr.cell(row=i, column=10, value=r.get("group_b"))
            wsr.cell(row=i, column=11, value=float(r.get("t")) if np.isfinite(r.get("t")) else "")
            wsr.cell(row=i, column=12, value=float(r.get("df")) if np.isfinite(r.get("df")) else "")
            wsr.cell(row=i, column=13, value=p if np.isfinite(p) else "")
            wsr.cell(row=i, column=14, value=_star(p))
            wsr.cell(row=i, column=15, value=int(r.get("n_a")) if pd.notna(r.get("n_a")) else "")
            wsr.cell(row=i, column=16, value=int(r.get("n_b")) if pd.notna(r.get("n_b")) else "")

    # Percent of control table (lab workbook style)
    pct_ctrl = _percent_of_control_table(summary, mode)
    wsr["A34"] = "Percent of control (%)"
    wsr["A34"].font = header_font
    pct_headers = ["group", "control_group", "baseline_group", "PercentOfControl"]
    for j, h in enumerate(pct_headers, start=1):
        cell = wsr.cell(row=35, column=j, value=h)
        cell.font = header_font
        cell.fill = header_fill

    if pct_ctrl is not None and not pct_ctrl.empty:
        pct2 = pct_ctrl.copy()
        pct2["sort_key"] = pct2["group"].map(lambda x: _group_sort_key(str(x)))
        pct2 = pct2.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)
        for i, r in enumerate(pct2.to_dict("records"), start=36):
            wsr.cell(row=i, column=1, value=r.get("group"))
            wsr.cell(row=i, column=2, value=r.get("control_group"))
            wsr.cell(row=i, column=3, value=r.get("baseline_group"))
            wsr.cell(row=i, column=4, value=float(r.get("PercentOfControl")) if pd.notna(r.get("PercentOfControl")) else "")

    # E.V reference table (if E.V exists)
    ev_ref = _ev_reference_table(summary)
    wsr["H34"] = "E.V reference (%)"
    wsr["H34"].font = header_font
    ev_headers = ["group", "PercentVsEV"]
    for j, h in enumerate(ev_headers, start=8):
        cell = wsr.cell(row=35, column=j, value=h)
        cell.font = header_font
        cell.fill = header_fill

    if ev_ref is not None and not ev_ref.empty:
        ev2 = ev_ref.copy()
        ev2["sort_key"] = ev2["group"].map(lambda x: _group_sort_key(str(x)))
        ev2 = ev2.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)
        for i, r in enumerate(ev2.to_dict("records"), start=36):
            wsr.cell(row=i, column=8, value=r.get("group"))
            wsr.cell(row=i, column=9, value=float(r.get("PercentVsEV")) if pd.notna(r.get("PercentVsEV")) else "")

    # Plots
    row_img = 52
    if "boxplot" in plot_paths and Path(plot_paths["boxplot"]).exists():
        wsr.add_image(XLImage(plot_paths["boxplot"]), f"A{row_img}")
    if "bar_fluorescence" in plot_paths and Path(plot_paths["bar_fluorescence"]).exists():
        wsr.add_image(XLImage(plot_paths["bar_fluorescence"]), f"H{row_img}")
    row_img += 22
    if "bar_recovery_wt" in plot_paths and Path(plot_paths["bar_recovery_wt"]).exists():
        wsr.add_image(XLImage(plot_paths["bar_recovery_wt"]), f"A{row_img}")
    if "bar_recovery_rnai" in plot_paths and Path(plot_paths["bar_recovery_rnai"]).exists():
        wsr.add_image(XLImage(plot_paths["bar_recovery_rnai"]), f"H{row_img}")

    wb.save(xlsx_path)


#### Module 8: QC 수집
# 오버레이 이미지 복사
def _collect_overlays(df: pd.DataFrame, qc_dir: Path, max_n: Optional[int] = None) -> List[Path]:
    overlay_cols = [c for c in ["overlay_path", "mask_path"] if c in df.columns]
    if not overlay_cols:
        return []
    out: List[Path] = []
    out_dir = qc_dir / "overlays"
    _ensure_dir(out_dir)
    for _, r in df.iterrows():
        for c in overlay_cols:
            p = r.get(c)
            if not p:
                continue
            src = Path(str(p))
            if not src.exists():
                continue
            dst = out_dir / src.name
            if not dst.exists():
                shutil.copyfile(src, dst)
            out.append(dst)
            if max_n is not None and len(out) >= max_n:
                return out
    return out


#### Module 9: 리포트 생성 API
# 결과 폴더/파일 생성 및 메타 정리
def make_report(df: pd.DataFrame, out_root: str, run_meta: dict) -> dict:
    if scipy_stats is None:
        raise RuntimeError("scipy is required. Install scipy to compute p-values and stars.")

    if "group" not in df.columns:
        raise ValueError("df must contain 'group'")

    df = df.copy()
    df["group"] = df["group"].map(_canonical_group)
    if df["group"].isna().any() or (df["group"].astype(str).str.strip() == "").any():
        raise ValueError("group value is empty after canonicalization")

    # corrected_intensity 컬럼 보정
    if "corrected_intensity" not in df.columns:
        raw = None
        bg = None
        for c in ("head_intden", "raw_intensity"):
            if c in df.columns:
                raw = c
                break
        for c in ("bg_intden", "bg_intensity"):
            if c in df.columns:
                bg = c
                break
        if raw and bg:
            df["corrected_intensity"] = df[raw] - df[bg]
        else:
            raise ValueError(
                "df must contain corrected_intensity or (head_intden/raw_intensity) and (bg_intden/bg_intensity)"
            )

    id_col = _id_col(df)

    # mode 판정
    mode = detect_mode(df["group"].unique().tolist())

    # per_image 테이블 구성
    per = df.copy()
    per = per.sort_values(
        by=["group", id_col],
        key=lambda s: s.map(_group_sort_key) if s.name == "group" else s,
    ).reset_index(drop=True)
    per["idx"] = np.arange(1, len(per) + 1)

    # 컬럼 정리
    per["filename"] = per.get("filename", per.get("image_id"))
    per["head_intden"] = per.get("head_intden", per.get("raw_intensity"))
    per["bg_intden"] = per.get("bg_intden", per.get("bg_intensity"))
    per["roi_area_px"] = per.get("roi_area_px", per.get("roi_area"))

    per_image_xlsx = per[
        ["group", "idx", "filename", "roi_area_px", "head_intden", "bg_intden", "corrected_intensity"]
    ].copy()

    # summary / stats / recovery
    summary = _summary_table(per)
    stats_df = _stats_table(per, mode)
    wt_recovery, rnai_recovery = _recovery_tables(summary, mode)
    percent_control = _percent_of_control_table(summary, mode)
    ev_reference = _ev_reference_table(summary)

    # output dirs
    out_dir = _unique_result_dir(out_root)
    _ensure_dir(out_dir)

    plots_dir = out_dir / "plots"
    plot_paths = _save_plots(per, summary, stats_df, wt_recovery, rnai_recovery, plots_dir, mode)

    # required plots (최소 2개는 항상)
    if "bar_fluorescence" not in plot_paths or not Path(plot_paths["bar_fluorescence"]).exists():
        raise ValueError("bar_fluorescence plot missing")
    if "boxplot" not in plot_paths or not Path(plot_paths["boxplot"]).exists():
        raise ValueError("boxplot missing")

    qc_dir = out_dir / "qc"
    _ensure_dir(qc_dir)

    # csv exports
    per_csv = qc_dir / "per_image.csv"
    stats_csv = qc_dir / "stats.csv"
    wt_csv = qc_dir / "recovery_wt.csv"
    rnai_csv = qc_dir / "recovery_rnai.csv"
    pct_csv = qc_dir / "percent_control.csv"
    ev_csv = qc_dir / "percent_vs_ev.csv"

    per_csv_df = per_image_xlsx.copy()
    per_csv_df["head_minus_bg"] = per_csv_df["head_intden"] - per_csv_df["bg_intden"]
    per_csv_df.to_csv(per_csv, index=False)

    stats_df.to_csv(stats_csv, index=False)
    wt_recovery.to_csv(wt_csv, index=False)
    rnai_recovery.to_csv(rnai_csv, index=False)
    percent_control.to_csv(pct_csv, index=False)
    ev_reference.to_csv(ev_csv, index=False)

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "n_rows": int(len(df)),
        "groups": summary["group"].tolist(),
        "group_counts": summary.set_index("group")["count"].to_dict(),
        "settings": (run_meta or {}).get("settings", {}),
        "run_id": (run_meta or {}).get("run_id"),
        "code_version": CODE_VERSION,
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": plt.matplotlib.__version__,
        },
        "run_meta": run_meta or {},
    }
    (qc_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    _collect_overlays(per, qc_dir)

    # excel
    date_tag = datetime.now().strftime("%Y-%m-%d")
    xlsx_path = out_dir / f"result_{date_tag}.xlsx"
    _write_excel(per_image_xlsx, summary, stats_df, wt_recovery, rnai_recovery, plot_paths, xlsx_path, run_meta, mode)

    # qc zip
    qc_zip_path = out_dir / f"qc_{date_tag}.zip"
    with zipfile.ZipFile(qc_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in plots_dir.glob("*.png"):
            zf.write(p, arcname=f"plots/{p.name}")
        for p in qc_dir.rglob("*"):
            if p.is_file() and p.name != "qc.zip":
                zf.write(p, arcname=f"qc/{p.relative_to(qc_dir)}")

    return {
        "out_dir": str(out_dir),
        "mode": mode,
        "xlsx_path": str(xlsx_path),
        "qc_zip_path": str(qc_zip_path),
        "plot_paths": plot_paths,
        "summary": summary,
        "stats": stats_df,
        "recovery_wt": wt_recovery,
        "recovery_rnai": rnai_recovery,
        "percent_control": percent_control,
        "ev_reference": ev_reference,
    }
