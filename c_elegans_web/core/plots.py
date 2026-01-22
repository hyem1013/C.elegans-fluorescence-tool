# c_elegans_web/core/plots.py
from __future__ import annotations
import math
from pathlib import Path
from typing import Optional, Dict, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

#### Module 1: 통계 유틸
# 유의성 표시와 Welch t-test 계산
def p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

#### Module 2: Welch t-test
# 표본 2개 간 유의성 계산
def welch_ttest(a: np.ndarray, b: np.ndarray) -> Tuple[float,float,float]:
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    na, nb = len(a), len(b)
    se = math.sqrt(va/na + vb/nb)
    if se == 0:
        return np.nan, np.nan, np.nan
    t = (ma-mb)/se
    df_num = (va/na + vb/nb)**2
    df_den = ((va/na)**2)/(na-1) + ((vb/nb)**2)/(nb-1)
    df = df_num/(df_den + 1e-12)

    try:
        from scipy import stats
        p = 2*stats.t.sf(abs(t), df)
    except Exception:
        # scipy 없으면 정규근사 (대략)
        from math import erf, sqrt
        z = abs(t)
        p = 2.0 * (1.0 - 0.5 * (1.0 + erf(z / sqrt(2.0))))
    return float(t), float(df), float(p)

#### Module 3: 바+스캐터 플롯
# baseline 대비 유의성 별표 표시
def plot_bar_scatter_with_stars(
    per_df: pd.DataFrame,
    out_png: str,
    baseline: Optional[str],
    title: str = "Head IntDen - BG IntDen"
) -> Dict:
    groups = sorted(per_df["group"].unique().tolist())
    if baseline and baseline in groups:
        groups.remove(baseline)
        groups = [baseline] + groups
    elif baseline is None:
        baseline = groups[0]

    stats = per_df.groupby("group")["head_minus_bg"].agg(["count","mean","std"]).reindex(groups)
    stats["se"] = stats["std"] / np.sqrt(stats["count"].replace(0, np.nan))

    fig_w = max(7, len(groups) * 1.2)
    plt.figure(figsize=(fig_w, 5))
    x = np.arange(len(groups))

    plt.bar(x, stats["mean"].values, yerr=stats["se"].values, capsize=5)

    # points
    for i, g in enumerate(groups):
        vals = per_df.loc[per_df["group"]==g, "head_minus_bg"].dropna().values
        if len(vals)==0:
            continue
        jitter = (np.random.rand(len(vals)) - 0.5) * 0.22
        plt.scatter(np.full(len(vals), i) + jitter, vals, s=18)

    plt.xticks(x, groups, rotation=25, ha="right")
    plt.ylabel("Head IntDen - BG IntDen")
    plt.title(title)

    # stars vs baseline
    star_table = []
    base_vals = per_df.loc[per_df["group"]==baseline, "head_minus_bg"].dropna().values
    y_max = np.nanmax(per_df["head_minus_bg"].values)
    y_star = y_max * 1.05 if np.isfinite(y_max) else 1.0

    for i, g in enumerate(groups):
        if g == baseline:
            continue
        vals = per_df.loc[per_df["group"]==g, "head_minus_bg"].dropna().values
        t, df, p = welch_ttest(vals, base_vals)
        stars = p_to_stars(p)
        plt.text(i, y_star, stars, ha="center", va="bottom", fontsize=12)
        star_table.append({"comparison": f"{g} vs {baseline}", "t": t, "df": df, "p": p, "stars": stars})

    plt.ylim(top=y_star * 1.15)
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=220)
    plt.close()

    return {"baseline": baseline, "stars": star_table}
