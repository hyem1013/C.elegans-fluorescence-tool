from __future__ import annotations

import argparse
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from openpyxl import load_workbook


CONTROL_GROUP = "Control"
WT_BASELINE = "6-OHDA"


def canonical_group(name: object) -> str:
    text = str(name or "").strip()
    if not text:
        return ""

    low = text.lower()
    compact = re.sub(r"[\s._()-]+", "", low)

    mapping = {
        "control": "Control",
        "ctrl": "Control",
        "6ohda": "6-OHDA",
        "6": "6-OHDA",
        "levo": "Levodopa",
        "levodopa": "Levodopa",
        "ldopa": "Levodopa",
        "treat": "Treatment",
        "treatment": "Treatment",
        "icon8": "Treatment",
        "icon": "Treatment",
        "ev": "E.V",
        "emptyvector": "E.V",
        "vehicle": "E.V",
        "daf16": "daf-16",
    }
    if compact in mapping:
        return mapping[compact]

    if compact.startswith("ev6"):
        return "E.V(6)"
    if compact.startswith("evl") or compact.startswith("evldopa") or compact.startswith("evlevodopa"):
        return "E.V(L)"
    if compact.startswith("evtreat") or compact.startswith("evtreatment") or compact.startswith("evicon8"):
        return "E.V(Treat)"
    if compact.startswith("daf166"):
        return "daf-16(6)"
    if compact.startswith("daf16l") or compact.startswith("daf16ldopa") or compact.startswith("daf16levodopa"):
        return "daf-16(L)"
    if compact.startswith("daf16treat") or compact.startswith("daf16treatment") or compact.startswith("daf16icon8"):
        return "daf-16(Treat)"

    return text


def as_float(value: object) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out):
        return None
    return out


@dataclass
class WorkbookSummary:
    path: Path
    source_type: str
    mean_by_group: Dict[str, float]
    percent_by_group: Dict[str, float]
    pvalue_by_group: Dict[str, float]


@dataclass
class MetricResult:
    name: str
    agree: int
    total: int

    @property
    def ratio(self) -> float:
        if self.total == 0:
            return float("nan")
        return self.agree / self.total


def load_summary(path: Path) -> WorkbookSummary:
    workbook = load_workbook(path, data_only=True)

    if "report" in workbook.sheetnames:
        return load_tool_report(path, workbook["report"])
    if "Results" in workbook.sheetnames:
        return load_manual_results(path, workbook["Results"])

    raise ValueError(f"Unsupported workbook format: {path}")


def load_manual_results(path: Path, worksheet) -> WorkbookSummary:
    values_by_group: Dict[str, List[float]] = {}
    pvalue_by_group: Dict[str, float] = {}

    for row in range(5, worksheet.max_row + 1):
        group = canonical_group(worksheet[f"B{row}"].value)
        if not group:
            continue

        corrected = as_float(worksheet[f"M{row}"].value)
        if corrected is not None:
            values_by_group.setdefault(group, []).append(corrected)

        pvalue = as_float(worksheet[f"R{row}"].value)
        if pvalue is not None:
            pvalue_by_group[group] = pvalue

    mean_by_group = {
        group: statistics.fmean(values)
        for group, values in values_by_group.items()
        if values
    }
    percent_by_group = build_percent_of_control(mean_by_group)

    return WorkbookSummary(
        path=path,
        source_type="manual_results",
        mean_by_group=mean_by_group,
        percent_by_group=percent_by_group,
        pvalue_by_group=pvalue_by_group,
    )


def load_tool_report(path: Path, worksheet) -> WorkbookSummary:
    mean_by_group: Dict[str, float] = {}
    percent_by_group: Dict[str, float] = {}
    pvalue_by_group: Dict[str, float] = {}

    row = 16
    while row <= worksheet.max_row:
        group = canonical_group(worksheet[f"A{row}"].value)
        if not group:
            break
        mean_value = as_float(worksheet[f"C{row}"].value)
        if mean_value is not None:
            mean_by_group[group] = mean_value
        row += 1

    row = 36
    while row <= worksheet.max_row:
        group = canonical_group(worksheet[f"A{row}"].value)
        if not group:
            break
        percent_value = as_float(worksheet[f"D{row}"].value)
        if percent_value is not None:
            percent_by_group[group] = percent_value
        row += 1

    row = 16
    while row <= worksheet.max_row:
        group_a = canonical_group(worksheet[f"I{row}"].value)
        if not group_a:
            if row > 16 and not worksheet[f"H{row}"].value:
                break
            row += 1
            continue
        pvalue = as_float(worksheet[f"M{row}"].value)
        if pvalue is not None:
            pvalue_by_group[group_a] = pvalue
        row += 1

    if not percent_by_group:
        percent_by_group = build_percent_of_control(mean_by_group)

    return WorkbookSummary(
        path=path,
        source_type="tool_report",
        mean_by_group=mean_by_group,
        percent_by_group=percent_by_group,
        pvalue_by_group=pvalue_by_group,
    )


def build_percent_of_control(mean_by_group: Dict[str, float]) -> Dict[str, float]:
    control_mean = mean_by_group.get(CONTROL_GROUP)
    if control_mean is None or control_mean == 0:
        return {}

    return {
        group: mean_value / control_mean * 100.0
        for group, mean_value in mean_by_group.items()
    }


def sign_of(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def shared_groups(
    reference: WorkbookSummary,
    tool: WorkbookSummary,
    *,
    exclude: Optional[Iterable[str]] = None,
) -> List[str]:
    excluded = set(exclude or [])
    groups = sorted(set(reference.percent_by_group) & set(tool.percent_by_group))
    return [group for group in groups if group not in excluded]


def direction_vs_control_metric(reference: WorkbookSummary, tool: WorkbookSummary) -> MetricResult:
    groups = shared_groups(reference, tool, exclude=[CONTROL_GROUP])
    agree = 0
    total = 0
    for group in groups:
        ref_sign = sign_of(reference.percent_by_group[group] - 100.0)
        tool_sign = sign_of(tool.percent_by_group[group] - 100.0)
        agree += int(ref_sign == tool_sign)
        total += 1
    return MetricResult("direction_vs_control", agree, total)


def rescue_direction_metric(reference: WorkbookSummary, tool: WorkbookSummary) -> MetricResult:
    if WT_BASELINE not in reference.percent_by_group or WT_BASELINE not in tool.percent_by_group:
        return MetricResult("rescue_direction_vs_6OHDA", 0, 0)

    groups = shared_groups(reference, tool, exclude=[CONTROL_GROUP, WT_BASELINE])
    agree = 0
    total = 0
    ref_base = reference.percent_by_group[WT_BASELINE]
    tool_base = tool.percent_by_group[WT_BASELINE]

    for group in groups:
        ref_sign = sign_of(reference.percent_by_group[group] - ref_base)
        tool_sign = sign_of(tool.percent_by_group[group] - tool_base)
        agree += int(ref_sign == tool_sign)
        total += 1
    return MetricResult("rescue_direction_vs_6OHDA", agree, total)


def pairwise_rank_metric(reference: WorkbookSummary, tool: WorkbookSummary) -> MetricResult:
    groups = shared_groups(reference, tool, exclude=[CONTROL_GROUP])
    agree = 0
    total = 0

    for index, left in enumerate(groups):
        for right in groups[index + 1 :]:
            ref_delta = reference.percent_by_group[left] - reference.percent_by_group[right]
            tool_delta = tool.percent_by_group[left] - tool.percent_by_group[right]
            if sign_of(ref_delta) == 0 or sign_of(tool_delta) == 0:
                continue
            agree += int(sign_of(ref_delta) == sign_of(tool_delta))
            total += 1

    return MetricResult("pairwise_rank", agree, total)


def significance_metric(reference: WorkbookSummary, tool: WorkbookSummary, threshold: float = 0.05) -> MetricResult:
    groups = sorted(set(reference.pvalue_by_group) & set(tool.pvalue_by_group))
    agree = 0
    total = 0
    for group in groups:
        ref_sig = reference.pvalue_by_group[group] < threshold
        tool_sig = tool.pvalue_by_group[group] < threshold
        agree += int(ref_sig == tool_sig)
        total += 1
    return MetricResult("significance", agree, total)


def mean_absolute_percent_gap(reference: WorkbookSummary, tool: WorkbookSummary) -> Optional[float]:
    groups = shared_groups(reference, tool)
    if not groups:
        return None
    gaps = [
        abs(reference.percent_by_group[group] - tool.percent_by_group[group])
        for group in groups
    ]
    return statistics.fmean(gaps)


def print_pair_report(reference: WorkbookSummary, tool: WorkbookSummary) -> Tuple[List[MetricResult], Optional[float]]:
    metrics = [
        direction_vs_control_metric(reference, tool),
        rescue_direction_metric(reference, tool),
        pairwise_rank_metric(reference, tool),
        significance_metric(reference, tool),
    ]
    gap = mean_absolute_percent_gap(reference, tool)

    print(f"Reference: {reference.path}")
    print(f"Tool:      {tool.path}")
    print("Shared PercentOfControl values:")
    for group in shared_groups(reference, tool):
        ref_value = reference.percent_by_group[group]
        tool_value = tool.percent_by_group[group]
        print(f"  {group:12s} ref={ref_value:8.3f}  tool={tool_value:8.3f}")

    print("Metrics:")
    for metric in metrics:
        if metric.total == 0:
            print(f"  {metric.name}: n/a")
            continue
        print(f"  {metric.name}: {metric.agree}/{metric.total} = {metric.ratio * 100.0:.1f}%")

    if gap is not None:
        print(f"  mean_abs_percent_gap: {gap:.3f}")
    print()

    return metrics, gap


def merge_metric_lists(metric_lists: Sequence[List[MetricResult]]) -> List[MetricResult]:
    merged: Dict[str, MetricResult] = {}
    for items in metric_lists:
        for item in items:
            current = merged.get(item.name)
            if current is None:
                merged[item.name] = MetricResult(item.name, item.agree, item.total)
            else:
                current.agree += item.agree
                current.total += item.total
    return list(merged.values())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="수동 정량 엑셀과 툴 결과 엑셀을 비교합니다."
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        metavar=("REFERENCE_XLSX", "TOOL_XLSX"),
        required=True,
        help="기준 엑셀 경로와 대응되는 툴 결과 엑셀 경로를 순서대로 넣습니다.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    all_metrics: List[List[MetricResult]] = []
    gaps: List[float] = []

    for ref_raw, tool_raw in args.pair:
        reference = load_summary(Path(ref_raw))
        tool = load_summary(Path(tool_raw))
        metrics, gap = print_pair_report(reference, tool)
        all_metrics.append(metrics)
        if gap is not None:
            gaps.append(gap)

    print("전체 요약:")
    for metric in merge_metric_lists(all_metrics):
        if metric.total == 0:
            print(f"  {metric.name}: n/a")
            continue
        print(f"  {metric.name}: {metric.agree}/{metric.total} = {metric.ratio * 100.0:.1f}%")
    if gaps:
        print(f"  mean_abs_percent_gap: {statistics.fmean(gaps):.3f}")


if __name__ == "__main__":
    main()
