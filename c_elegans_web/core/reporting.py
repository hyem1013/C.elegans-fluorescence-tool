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


CODE_VERSION = "reporting_v3_auto_mode_other"

# 원하는 고정 라벨 순서
ORDERED_LABELS = [
    "Control", "6-OHDA", "Levodopa", "Treatment",
    "E.V", "E.V(6)", "E.V(L)", "E.V(Treat)",
    "daf-16", "daf-16(6)", "daf-16(L)", "daf-16(Treat)",
]
ORDER_IDX = {k: i for i, k in enumerate(ORDERED_LABELS)}


# -------------------------
# helpers
# -------------------------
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

    # WT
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

    # E.V 계열 (괄호 패턴 허용)
    # 예: ev, e.v, vehicle, emptyvector
    if low_compact in ("ev", "e.v", "e.v.", "vehicle", "emptyvector"):
        return "E.V"

    # ev( ... )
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

    # daf-16 계열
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

    # 이미 표준 이름으로 들어오는 경우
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

    # 그 외: Other(사용자 커스텀 라벨)로 그대로 둔다
    return s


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


def _welch_ttest(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    if scipy_stats is None:
        raise RuntimeError("scipy is required for p-value calculation. Please install scipy.")

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan

    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    na, nb = len(a), len(b)

    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return np.nan, np.nan, np.nan

    t = (ma - mb) / se
    df_num = (va / na + vb / nb) ** 2
    df_den = ((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1)
    df = df_num / (df_den + 1e-12)

    p = 2 * scipy_stats.t.sf(abs(t), df)
    return float(t), float(df), float(p)


def detect_mode(present_groups: List[str]) -> str:
    """
    자동 실험 판별:
    - E.V 또는 daf-16 계열이 하나라도 존재하면 RNAi 모드
    - 아니면 WT 모드(4그룹)
    """
    gset = set(present_groups)
    for g in gset:
        if str(g).startswith("E.V") or str(g).startswith("daf-16"):
            return "rnai"
    return "wt"


def baseline_of(group: str, mode: str) -> Optional[str]:
    """
    유의성(별표) 및 per_image p-value baseline 규칙.
    - WT 모드: Control/Levodopa/Treatment 및 Other(ORDERED_LABELS 외 그룹) -> 6-OHDA
    - RNAi 모드: E.V 쪽 -> E.V(6), daf-16 쪽 -> daf-16(6)
    """
    g = group

    if mode == "rnai":
        if g in ("E.V", "E.V(L)", "E.V(Treat)"):
            return "E.V(6)"
        if g in ("daf-16", "daf-16(L)", "daf-16(Treat)"):
            return "daf-16(6)"
        # RNAi 모드에서 WT 그룹이 섞여 들어와도, WT baseline은 유지(가능하면)
        if g in ("Control", "Levodopa", "Treatment") or (g not in ORDERED_LABELS and not g.startswith("E.V") and not g.startswith("daf-16")):
            return "6-OHDA"
        return None

    # WT 모드
    if g in ("Control", "Levodopa", "Treatment"):
        return "6-OHDA"

    # Other(커스텀 그룹)도 WT baseline에 포함
    if g not in ORDERED_LABELS:
        return "6-OHDA"

    return None


def _summary_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("group")["corrected_intensity"]
    out = g.agg(count="count", mean="mean", std="std").reset_index()
    out["sem"] = out["std"] / np.sqrt(out["count"].replace(0, np.nan))
    out = out.sort_values("group", key=lambda s: s.map(_group_sort_key)).reset_index(drop=True)
    return out


def _build_comparisons(present_groups: List[str], mode: str) -> List[Tuple[str, str, str]]:
    """
    네가 정리한 규칙 반영:
    - WT(Non-RNAi): 4그룹(및 Other 포함 가능)에서 유의성은 '각 그룹 vs 6-OHDA'만
    - RNAi: "E.V vs daf-16" 비교(조건별) + (선택) within-set baseline 비교는 recovery 계산에만 쓰고 stats는 옵션
      -> 여기서는 stats는 "E.V vs daf-16"만 만든다 (네가 말한 방식)
    """
    gset = set(present_groups)
    comps: List[Tuple[str, str, str]] = []

    if mode == "wt":
        # WT baseline 존재해야 함
        if "6-OHDA" in gset:
            # 고정 3개
            for a in ("Control", "Levodopa", "Treatment"):
                if a in gset:
                    comps.append((f"{a} vs 6-OHDA", a, "6-OHDA"))
            # Other 커스텀 그룹도 전부 6-OHDA 대비 p-value 뽑기
            for a in sorted(gset, key=_group_sort_key):
                if a in ORDERED_LABELS:
                    continue
                # RNAi 라벨은 제외
                if str(a).startswith("E.V") or str(a).startswith("daf-16"):
                    continue
                if a != "6-OHDA":
                    comps.append((f"{a} vs 6-OHDA", a, "6-OHDA"))
        return comps

    # RNAi mode: E.V vs daf-16만 비교 (조건별)
    pairs = [
        ("E.V", "daf-16"),
        ("E.V(6)", "daf-16(6)"),
        ("E.V(L)", "daf-16(L)"),
        ("E.V(Treat)", "daf-16(Treat)"),
    ]
    for a, b in pairs:
        if a in gset and b in gset:
            comps.append((f"{a} vs {b}", a, b))

    # RNAi 모드에서도 WT 그룹이 함께 들어오면 WT 비교도 추가(원하면 유지)
    # (원치 않으면 이 블록 통째로 삭제 가능)
    if "6-OHDA" in gset:
        for a in ("Control", "Levodopa", "Treatment"):
            if a in gset:
                comps.append((f"{a} vs 6-OHDA", a, "6-OHDA"))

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
        t, dfree, p = _welch_ttest(arr_a, arr_b)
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
    """
    per_image 및 barplot 별표 기준:
    group -> p_value (group vs its baseline)만 추출.
    - WT: group vs 6-OHDA (Other 포함)
    - RNAi: 별표는 기본적으로 "within baseline"이 아니라 "E.V vs daf-16" 비교라서
            별표를 어디에 붙일지 규칙이 필요함.
      -> 네가 원한 방식 유지:
         RNAi에서는 barplot 별표를 "E.V vs daf-16" 비교 결과로 붙인다.
         즉, E.V와 daf-16 막대 각각에 같은 p-value를 붙이면 보기 애매하니
         여기서는 'daf-16' 쪽 막대에 별표를 붙이도록(보편적) 처리한다.
    """
    p_map: Dict[str, float] = {}
    if stats_df is None or stats_df.empty:
        return p_map

    if mode == "wt":
        # WT: stats_df 자체가 이미 (X vs 6-OHDA)로 구성됨
        for r in stats_df.to_dict("records"):
            a = r.get("group_a")
            b = r.get("group_b")
            p = r.get("p_value")
            if not (isinstance(a, str) and isinstance(b, str)):
                continue
            if p is None or not np.isfinite(p):
                continue
            base = baseline_of(a, mode)
            if base and b == base:
                p_map[a] = float(p)
        return p_map

    # RNAi: E.V(X) vs daf-16(X) 비교 p-value를 daf-16(X)쪽에 매핑
    for r in stats_df.to_dict("records"):
        a = r.get("group_a")
        b = r.get("group_b")
        p = r.get("p_value")
        if not (isinstance(a, str) and isinstance(b, str)):
            continue
        if p is None or not np.isfinite(p):
            continue
        if a.startswith("E.V") and b.startswith("daf-16"):
            p_map[b] = float(p)
        elif a.startswith("daf-16") and b.startswith("E.V"):
            p_map[a] = float(p)

    # RNAi 모드에서 WT 비교도 포함시켰다면 WT 라벨에도 baseline p-value를 매핑
    for r in stats_df.to_dict("records"):
        a = r.get("group_a")
        b = r.get("group_b")
        p = r.get("p_value")
        if not (isinstance(a, str) and isinstance(b, str)):
            continue
        if p is None or not np.isfinite(p):
            continue
        if b == "6-OHDA" and a in ("Control", "Levodopa", "Treatment"):
            p_map[a] = float(p)

    return p_map


def _recovery_tables(summary: pd.DataFrame, mode: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    회복률 계산은 네가 말한 기존 방식 유지:
    - WT RecoveryFrom6: Control=100, 6-OHDA=0
    - RNAi Recovery: EV set / DAF set 각각 within-set baseline으로 Recovery 계산 + KD_effect
    """
    summ = summary.set_index("group")

    # WT recovery: 존재하는 모든 WT/Other 그룹에 대해 계산(6-OHDA & Control 있어야)
    wt_rows: List[Dict[str, object]] = []
    if "Control" in summ.index and "6-OHDA" in summ.index:
        mean_ctrl = float(summ.loc["Control", "mean"])
        mean_6 = float(summ.loc["6-OHDA", "mean"])
        denom = (mean_ctrl - mean_6)

        for g in summary["group"].tolist():
            # RNAi 라벨은 WT 회복률 표에서 빼고 싶으면 아래 continue 활성화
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


# -------------------------
# plotting
# -------------------------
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

    # stable group order: 고정 라벨 먼저, 그 다음 Other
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

    # 2) barplot mean ± SEM (색상 그룹별)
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

    # 별표 표시(p<=0.05): WT는 그룹별 baseline, RNAi는 daf-16쪽에 E.V vs daf-16 p-value 표시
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


# -------------------------
# Excel writing
# -------------------------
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

    # maps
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
        "4) Welch t-test p-values computed in Python\n"
        "5) Significance: * p<0.05, ** p<0.01, *** p<0.001\n"
        "6) WT RecoveryFrom6 = (mean(group)-mean(6-OHDA)) / (mean(Control)-mean(6-OHDA)) * 100\n"
        "7) RNAi Recovery\n"
        "   - EV: (mean(E.V(X))-mean(E.V(6))) / (mean(E.V)-mean(E.V(6))) * 100\n"
        "   - DAF: (mean(daf-16(X))-mean(daf-16(6))) / (mean(daf-16)-mean(daf-16(6))) * 100\n"
        "   - KD_effect = Recovery_DAF - Recovery_EV\n"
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
    wsr["H14"] = "Stats (Welch t-test)"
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

    # WT Recovery
    wsr["A34"] = "WT Recovery (Control=100, 6-OHDA=0)"
    wsr["A34"].font = header_font
    rec_headers = ["group", "PercentOfControl", "RecoveryFrom6"]
    for j, h in enumerate(rec_headers, start=1):
        cell = wsr.cell(row=35, column=j, value=h)
        cell.font = header_font
        cell.fill = header_fill

    if wt_recovery is not None and not wt_recovery.empty:
        wt2 = wt_recovery.copy()
        wt2["sort_key"] = wt2["group"].map(lambda x: _group_sort_key(str(x)))
        wt2 = wt2.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)
        for i, r in enumerate(wt2.to_dict("records"), start=36):
            wsr.cell(row=i, column=1, value=r.get("group"))
            wsr.cell(row=i, column=2, value=float(r.get("PercentOfControl")) if pd.notna(r.get("PercentOfControl")) else "")
            wsr.cell(row=i, column=3, value=float(r.get("RecoveryFrom6")) if pd.notna(r.get("RecoveryFrom6")) else "")

    # RNAi Recovery
    wsr["H34"] = "RNAi Recovery"
    wsr["H34"].font = header_font
    rn_headers = ["condition", "Recovery_EV", "Recovery_DAF", "KD_effect"]
    for j, h in enumerate(rn_headers, start=8):
        cell = wsr.cell(row=35, column=j, value=h)
        cell.font = header_font
        cell.fill = header_fill

    if rnai_recovery is not None and not rnai_recovery.empty:
        for i, r in enumerate(rnai_recovery.to_dict("records"), start=36):
            wsr.cell(row=i, column=8, value=r.get("condition"))
            wsr.cell(row=i, column=9, value=float(r.get("Recovery_EV")) if pd.notna(r.get("Recovery_EV")) else "")
            wsr.cell(row=i, column=10, value=float(r.get("Recovery_DAF")) if pd.notna(r.get("Recovery_DAF")) else "")
            wsr.cell(row=i, column=11, value=float(r.get("KD_effect")) if pd.notna(r.get("KD_effect")) else "")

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


# -------------------------
# QC collection
# -------------------------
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


# -------------------------
# public API
# -------------------------
def make_report(df: pd.DataFrame, out_root: str, run_meta: dict) -> dict:
    if scipy_stats is None:
        raise RuntimeError("scipy is required. Install scipy to compute p-values and stars.")

    if "group" not in df.columns:
        raise ValueError("df must contain 'group'")

    df = df.copy()
    df["group"] = df["group"].map(_canonical_group)
    if df["group"].isna().any() or (df["group"].astype(str).str.strip() == "").any():
        raise ValueError("group value is empty after canonicalization")

    # corrected_intensity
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

    # mode detect
    mode = detect_mode(df["group"].unique().tolist())

    # build per_image table
    per = df.copy()
    per = per.sort_values(
        by=["group", id_col],
        key=lambda s: s.map(_group_sort_key) if s.name == "group" else s,
    ).reset_index(drop=True)
    per["idx"] = np.arange(1, len(per) + 1)

    # fill columns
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

    per_csv_df = per_image_xlsx.copy()
    per_csv_df["head_minus_bg"] = per_csv_df["head_intden"] - per_csv_df["bg_intden"]
    per_csv_df.to_csv(per_csv, index=False)

    stats_df.to_csv(stats_csv, index=False)
    wt_recovery.to_csv(wt_csv, index=False)
    rnai_recovery.to_csv(rnai_csv, index=False)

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

    if stats_df.empty:
        raise ValueError("stats_df is empty; cannot display t-test results (need >=2 samples per group)")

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
    }

