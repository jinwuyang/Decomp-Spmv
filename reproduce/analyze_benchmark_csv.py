#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import html
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


NUMERIC_COLUMNS = (
    "nrows",
    "ncols",
    "nnz",
    "measured_runs",
    "kernel_total_s",
    "kernel_avg_ms",
    "speedup_vs_CSR",
    "size_bytes",
    "size_MB",
    "compression_vs_CSR",
    "rank_base_128b_ops",
    "rank_escape_128b_ops",
    "rank_total_128b_est",
    "compress_s",
)


@dataclass
class BenchmarkRow:
    matrix: str
    algorithm: str
    success: bool
    raw: Dict[str, str]
    values: Dict[str, Optional[float]]

    def value(self, name: str) -> Optional[float]:
        return self.values.get(name)


def parse_float(value: str) -> Optional[float]:
    value = (value or "").strip()
    if not value or value.upper() in {"N/A", "NA", "NAN"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def format_float(value: Optional[float], digits: int = 4) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    if value == 0:
        return "0"
    if abs(value) >= 10000 or abs(value) < 0.001:
        return f"{value:.{digits}e}"
    return f"{value:.{digits}f}"


def algorithm_sort_key(name: str) -> Tuple[int, int, str]:
    if name == "CSR":
        return (0, 0, name)
    if name == "CSR-dtANS":
        return (1, 0, name)
    match = re.search(r"RANK(\d+)", name)
    if match:
        return (2, int(match.group(1)), name)
    return (3, 0, name)


def read_rows(csv_path: Path, include_failures: bool) -> List[BenchmarkRow]:
    rows: List[BenchmarkRow] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            success = raw.get("success", "").strip().upper() == "SUCCESS"
            if not success and not include_failures:
                continue
            values = {name: parse_float(raw.get(name, "")) for name in NUMERIC_COLUMNS}
            rows.append(
                BenchmarkRow(
                    matrix=raw.get("matrix", "").strip(),
                    algorithm=raw.get("algorithm", "").strip(),
                    success=success,
                    raw=raw,
                    values=values,
                )
            )
    return rows


def filter_rows(
    rows: Sequence[BenchmarkRow],
    exclude_vectors: bool,
    min_nnz: Optional[float],
    min_csr_avg_ms: Optional[float],
) -> Tuple[List[BenchmarkRow], List[str]]:
    matrix_meta: Dict[str, Tuple[Optional[float], Optional[float], Optional[float]]] = {}
    csr_avg_ms: Dict[str, Optional[float]] = {}
    for row in rows:
        if row.matrix not in matrix_meta:
            matrix_meta[row.matrix] = (row.value("nrows"), row.value("ncols"), row.value("nnz"))
        if row.algorithm == "CSR":
            csr_avg_ms[row.matrix] = row.value("kernel_avg_ms")

    excluded = set()
    notes: List[str] = []
    if exclude_vectors:
        vectors = {
            matrix
            for matrix, (nrows, ncols, _) in matrix_meta.items()
            if nrows == 1 or ncols == 1
        }
        excluded |= vectors
        notes.append(f"Excluded vector-like matrices (nrows==1 or ncols==1): {len(vectors)}")

    if min_nnz is not None:
        small = {
            matrix
            for matrix, (_, _, nnz) in matrix_meta.items()
            if nnz is not None and nnz < min_nnz
        }
        excluded |= small
        notes.append(f"Excluded matrices with nnz < {format_float(min_nnz)}: {len(small)}")

    if min_csr_avg_ms is not None:
        fast = {
            matrix
            for matrix, avg_ms in csr_avg_ms.items()
            if avg_ms is not None and avg_ms < min_csr_avg_ms
        }
        excluded |= fast
        notes.append(f"Excluded matrices with CSR kernel_avg_ms < {format_float(min_csr_avg_ms)}: {len(fast)}")

    if not excluded:
        return list(rows), notes

    return [row for row in rows if row.matrix not in excluded], notes


def positive(values: Iterable[Optional[float]]) -> List[float]:
    return [value for value in values if value is not None and value > 0 and math.isfinite(value)]


def finite(values: Iterable[Optional[float]]) -> List[float]:
    return [value for value in values if value is not None and math.isfinite(value)]


def mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def geometric_mean(values: Sequence[float]) -> Optional[float]:
    values = [value for value in values if value > 0 and math.isfinite(value)]
    if not values:
        return None
    return math.exp(sum(math.log(value) for value in values) / len(values))


def percentile(sorted_values: Sequence[float], pct: float) -> Optional[float]:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * pct / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var == 0 or y_var == 0:
        return None
    return cov / math.sqrt(x_var * y_var)


def grouped_by_algorithm(rows: Sequence[BenchmarkRow]) -> Dict[str, List[BenchmarkRow]]:
    grouped: Dict[str, List[BenchmarkRow]] = defaultdict(list)
    for row in rows:
        grouped[row.algorithm].append(row)
    return dict(sorted(grouped.items(), key=lambda item: algorithm_sort_key(item[0])))


def log_domain(values: Sequence[float], include_one: bool = True) -> Tuple[float, float]:
    clean = [math.log10(value) for value in values if value > 0 and math.isfinite(value)]
    if include_one:
        clean.append(0.0)
    if not clean:
        clean = [-1.0, 1.0]
    lo = min(clean)
    hi = max(clean)
    if lo == hi:
        lo -= 0.5
        hi += 0.5
    pad = max(0.08, 0.06 * (hi - lo))
    return lo - pad, hi + pad


def log_ticks(lo: float, hi: float) -> List[float]:
    start = math.floor(lo)
    end = math.ceil(hi)
    return [10.0 ** exponent for exponent in range(start, end + 1)]


def svg_text(x: float, y: float, text: str, size: int = 12, anchor: str = "middle", **attrs: str) -> str:
    attr = " ".join(f'{key.replace("_", "-")}="{html.escape(str(value))}"' for key, value in attrs.items())
    if attr:
        attr = " " + attr
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}"{attr}>{html.escape(text)}</text>'


def write_svg(path: Path, width: int, height: int, body: List[str]) -> None:
    header = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222} .grid{stroke:#ddd;stroke-width:1} .axis{stroke:#333;stroke-width:1.2}</style>',
    ]
    path.write_text("\n".join(header + body + ["</svg>\n"]), encoding="utf-8")


def make_speedup_boxplot(rows: Sequence[BenchmarkRow], path: Path) -> None:
    grouped = grouped_by_algorithm(rows)
    algorithms = [name for name in grouped if positive(row.value("speedup_vs_CSR") for row in grouped[name])]
    non_csr = [name for name in algorithms if name != "CSR"]
    if non_csr:
        algorithms = non_csr

    if not algorithms:
        write_svg(path, 900, 360, [svg_text(450, 180, "No speedup_vs_CSR data", 20)])
        return

    all_speedups = []
    stats = {}
    for algorithm in algorithms:
        values = sorted(positive(row.value("speedup_vs_CSR") for row in grouped[algorithm]))
        all_speedups.extend(values)
        stats[algorithm] = {
            "p05": percentile(values, 5),
            "q1": percentile(values, 25),
            "median": percentile(values, 50),
            "q3": percentile(values, 75),
            "p95": percentile(values, 95),
            "n": len(values),
        }

    width = max(980, 135 * len(algorithms) + 180)
    height = 650
    left, right, top, bottom = 90, 40, 60, 140
    plot_w = width - left - right
    plot_h = height - top - bottom
    lo, hi = log_domain(all_speedups)

    def y_of(value: float) -> float:
        return top + (hi - math.log10(value)) / (hi - lo) * plot_h

    body: List[str] = []
    body.append(svg_text(width / 2, 30, "speedup_vs_CSR distribution by algorithm", 22))
    body.append(svg_text(width / 2, 52, "log scale; box=25/50/75%, whisker=5/95%", 12, fill="#555"))

    for tick in log_ticks(lo, hi):
        y = y_of(tick)
        if top <= y <= top + plot_h:
            body.append(f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}"/>')
            body.append(svg_text(left - 10, y + 4, format_float(tick, 3), 11, "end", fill="#555"))
    y_one = y_of(1.0)
    if top <= y_one <= top + plot_h:
        body.append(f'<line x1="{left}" y1="{y_one:.2f}" x2="{width-right}" y2="{y_one:.2f}" stroke="#d33" stroke-width="1.5" stroke-dasharray="5,4"/>')
        body.append(svg_text(width - right, y_one - 6, "CSR baseline", 11, "end", fill="#b22"))

    body.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}"/>')
    body.append(f'<line class="axis" x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}"/>')
    body.append(svg_text(24, top + plot_h / 2, "speedup_vs_CSR", 13, "middle", transform=f"rotate(-90 24 {top + plot_h / 2})"))

    step = plot_w / len(algorithms)
    box_w = min(52, step * 0.48)
    for idx, algorithm in enumerate(algorithms):
        x = left + step * (idx + 0.5)
        item = stats[algorithm]
        p05 = item["p05"]
        q1 = item["q1"]
        med = item["median"]
        q3 = item["q3"]
        p95 = item["p95"]
        if None in {p05, q1, med, q3, p95}:
            continue
        yp05, yq1, ymed, yq3, yp95 = (y_of(v) for v in (p05, q1, med, q3, p95))
        body.append(f'<line x1="{x:.2f}" y1="{yp95:.2f}" x2="{x:.2f}" y2="{yp05:.2f}" stroke="#444" stroke-width="1.4"/>')
        body.append(f'<line x1="{x-box_w*0.28:.2f}" y1="{yp95:.2f}" x2="{x+box_w*0.28:.2f}" y2="{yp95:.2f}" stroke="#444" stroke-width="1.4"/>')
        body.append(f'<line x1="{x-box_w*0.28:.2f}" y1="{yp05:.2f}" x2="{x+box_w*0.28:.2f}" y2="{yp05:.2f}" stroke="#444" stroke-width="1.4"/>')
        body.append(f'<rect x="{x-box_w/2:.2f}" y="{yq3:.2f}" width="{box_w:.2f}" height="{max(1.0, yq1-yq3):.2f}" fill="#8bb6ff" stroke="#275caa" stroke-width="1.4"/>')
        body.append(f'<line x1="{x-box_w/2:.2f}" y1="{ymed:.2f}" x2="{x+box_w/2:.2f}" y2="{ymed:.2f}" stroke="#111" stroke-width="2"/>')
        body.append(svg_text(x, top + plot_h + 18, f"n={item['n']}", 10, fill="#666"))
        body.append(svg_text(x, top + plot_h + 48, algorithm, 11, "end", transform=f"rotate(-35 {x:.2f} {top + plot_h + 48:.2f})"))

    write_svg(path, width, height, body)


def color_palette() -> List[str]:
    return [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]


def make_speedup_compression_scatter(rows: Sequence[BenchmarkRow], path: Path, max_points: int, seed: int) -> None:
    points = [
        row
        for row in rows
        if row.algorithm != "CSR"
        and row.value("speedup_vs_CSR") is not None
        and row.value("compression_vs_CSR") is not None
        and row.value("speedup_vs_CSR") > 0
        and row.value("compression_vs_CSR") > 0
    ]
    if len(points) > max_points:
        rng = random.Random(seed)
        points = rng.sample(points, max_points)

    if not points:
        write_svg(path, 900, 360, [svg_text(450, 180, "No speedup/compression data", 20)])
        return

    width, height = 1050, 720
    left, right, top, bottom = 95, 210, 65, 80
    plot_w = width - left - right
    plot_h = height - top - bottom

    compressions = [row.value("compression_vs_CSR") for row in points]
    speedups = [row.value("speedup_vs_CSR") for row in points]
    xlo, xhi = log_domain([value for value in compressions if value is not None])
    ylo, yhi = log_domain([value for value in speedups if value is not None])

    def x_of(value: float) -> float:
        return left + (math.log10(value) - xlo) / (xhi - xlo) * plot_w

    def y_of(value: float) -> float:
        return top + (yhi - math.log10(value)) / (yhi - ylo) * plot_h

    algorithms = sorted({row.algorithm for row in points}, key=algorithm_sort_key)
    colors = {algorithm: color_palette()[idx % len(color_palette())] for idx, algorithm in enumerate(algorithms)}

    body: List[str] = []
    body.append(svg_text(width / 2, 30, "speedup_vs_CSR vs compression_vs_CSR", 22))
    body.append(svg_text(width / 2, 52, "log-log scatter; each point is one matrix/algorithm result", 12, fill="#555"))

    for tick in log_ticks(xlo, xhi):
        x = x_of(tick)
        if left <= x <= left + plot_w:
            body.append(f'<line class="grid" x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+plot_h}"/>')
            body.append(svg_text(x, top + plot_h + 22, format_float(tick, 3), 11, fill="#555"))
    for tick in log_ticks(ylo, yhi):
        y = y_of(tick)
        if top <= y <= top + plot_h:
            body.append(f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{left+plot_w}" y2="{y:.2f}"/>')
            body.append(svg_text(left - 10, y + 4, format_float(tick, 3), 11, "end", fill="#555"))

    x_one = x_of(1.0)
    if left <= x_one <= left + plot_w:
        body.append(f'<line x1="{x_one:.2f}" y1="{top}" x2="{x_one:.2f}" y2="{top+plot_h}" stroke="#d33" stroke-width="1.5" stroke-dasharray="5,4"/>')
    y_one = y_of(1.0)
    if top <= y_one <= top + plot_h:
        body.append(f'<line x1="{left}" y1="{y_one:.2f}" x2="{left+plot_w}" y2="{y_one:.2f}" stroke="#d33" stroke-width="1.5" stroke-dasharray="5,4"/>')

    body.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}"/>')
    body.append(f'<line class="axis" x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}"/>')
    body.append(svg_text(left + plot_w / 2, height - 25, "compression_vs_CSR", 13))
    body.append(svg_text(26, top + plot_h / 2, "speedup_vs_CSR", 13, "middle", transform=f"rotate(-90 26 {top + plot_h / 2})"))

    for row in points:
        speedup = row.value("speedup_vs_CSR")
        compression = row.value("compression_vs_CSR")
        if speedup is None or compression is None:
            continue
        body.append(
            f'<circle cx="{x_of(compression):.2f}" cy="{y_of(speedup):.2f}" r="3.2" '
            f'fill="{colors[row.algorithm]}" fill-opacity="0.42" stroke="none">'
            f'<title>{html.escape(Path(row.matrix).name)} | {html.escape(row.algorithm)} | speedup={format_float(speedup)} | compression={format_float(compression)}</title></circle>'
        )

    legend_x = left + plot_w + 25
    legend_y = top + 10
    body.append(svg_text(legend_x, legend_y, "algorithm", 13, "start", font_weight="bold"))
    for idx, algorithm in enumerate(algorithms):
        y = legend_y + 24 + idx * 20
        body.append(f'<rect x="{legend_x:.2f}" y="{y-10:.2f}" width="12" height="12" fill="{colors[algorithm]}"/>')
        body.append(svg_text(legend_x + 18, y, algorithm, 11, "start"))

    write_svg(path, width, height, body)


def summarize_algorithm(rows: Sequence[BenchmarkRow]) -> List[Dict[str, object]]:
    summaries: List[Dict[str, object]] = []
    for algorithm, group in grouped_by_algorithm(rows).items():
        speedups = positive(row.value("speedup_vs_CSR") for row in group)
        compressions = positive(row.value("compression_vs_CSR") for row in group)
        avg_ms = positive(row.value("kernel_avg_ms") for row in group)
        size_mb = positive(row.value("size_MB") for row in group)
        compress_s = positive(row.value("compress_s") for row in group)
        compressed = [value for value in compressions if value > 1.0]
        speedup_wins = [value for value in speedups if value > 1.0]
        summaries.append(
            {
                "algorithm": algorithm,
                "count": len(group),
                "speedup_gmean": geometric_mean(speedups),
                "speedup_median": median(speedups) if speedups else None,
                "speedup_mean": mean(speedups),
                "speedup_win_pct": 100.0 * len(speedup_wins) / len(speedups) if speedups else None,
                "compression_gmean": geometric_mean(compressions),
                "compression_median": median(compressions) if compressions else None,
                "compression_mean": mean(compressions),
                "compressed_pct": 100.0 * len(compressed) / len(compressions) if compressions else None,
                "size_MB_median": median(size_mb) if size_mb else None,
                "kernel_avg_ms_median": median(avg_ms) if avg_ms else None,
                "compress_s_median": median(compress_s) if compress_s else None,
            }
        )
    return summaries


def consistency_checks(rows: Sequence[BenchmarkRow]) -> Tuple[Dict[str, object], Dict[str, object]]:
    csr_by_matrix = {
        row.matrix: row
        for row in rows
        if row.algorithm == "CSR" and row.value("size_bytes") and row.value("kernel_avg_ms")
    }

    compression_errors = []
    speedup_errors = []
    for row in rows:
        csr = csr_by_matrix.get(row.matrix)
        if csr is None:
            continue
        size = row.value("size_bytes")
        compression = row.value("compression_vs_CSR")
        csr_size = csr.value("size_bytes")
        if size and compression and csr_size:
            expected = csr_size / size
            rel = abs(expected - compression) / max(abs(expected), 1e-30)
            compression_errors.append((rel, row, expected, compression))
        avg_ms = row.value("kernel_avg_ms")
        speedup = row.value("speedup_vs_CSR")
        csr_avg_ms = csr.value("kernel_avg_ms")
        if avg_ms and speedup and csr_avg_ms:
            expected = csr_avg_ms / avg_ms
            rel = abs(expected - speedup) / max(abs(expected), 1e-30)
            speedup_errors.append((rel, row, expected, speedup))

    def pack(errors: List[Tuple[float, BenchmarkRow, float, float]]) -> Dict[str, object]:
        mismatches = [item for item in errors if item[0] > 1e-6]
        worst = max(errors, key=lambda item: item[0]) if errors else None
        return {
            "checked": len(errors),
            "mismatches": len(mismatches),
            "max_rel_error": worst[0] if worst else None,
            "worst": worst,
        }

    return pack(speedup_errors), pack(compression_errors)


def write_summary_csv(path: Path, summaries: Sequence[Dict[str, object]]) -> None:
    fieldnames = [
        "algorithm",
        "count",
        "speedup_gmean",
        "speedup_median",
        "speedup_mean",
        "speedup_win_pct",
        "compression_gmean",
        "compression_median",
        "compression_mean",
        "compressed_pct",
        "size_MB_median",
        "kernel_avg_ms_median",
        "compress_s_median",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)


def write_analysis_txt(path: Path, rows: Sequence[BenchmarkRow], summaries: Sequence[Dict[str, object]], outputs: Sequence[Path]) -> None:
    matrices = sorted({row.matrix for row in rows})
    algorithms = sorted({row.algorithm for row in rows}, key=algorithm_sort_key)
    speedup_check, compression_check = consistency_checks(rows)

    non_csr = [row for row in rows if row.algorithm != "CSR"]
    speedups = positive(row.value("speedup_vs_CSR") for row in non_csr)
    compressions = positive(row.value("compression_vs_CSR") for row in non_csr)
    corr_rows = [
        row
        for row in non_csr
        if row.value("speedup_vs_CSR") and row.value("compression_vs_CSR") and row.value("speedup_vs_CSR") > 0 and row.value("compression_vs_CSR") > 0
    ]
    corr = pearson(
        [math.log(row.value("compression_vs_CSR")) for row in corr_rows],
        [math.log(row.value("speedup_vs_CSR")) for row in corr_rows],
    )

    best_compression = Counter()
    best_speedup = Counter()
    by_matrix: Dict[str, List[BenchmarkRow]] = defaultdict(list)
    for row in non_csr:
        by_matrix[row.matrix].append(row)
    for matrix, group in by_matrix.items():
        comp_candidates = [row for row in group if row.value("compression_vs_CSR") is not None]
        speed_candidates = [row for row in group if row.value("speedup_vs_CSR") is not None]
        if comp_candidates:
            best_compression[max(comp_candidates, key=lambda row: row.value("compression_vs_CSR") or -math.inf).algorithm] += 1
        if speed_candidates:
            best_speedup[max(speed_candidates, key=lambda row: row.value("speedup_vs_CSR") or -math.inf).algorithm] += 1

    high_compression_slow = [
        row
        for row in non_csr
        if row.value("compression_vs_CSR") is not None
        and row.value("speedup_vs_CSR") is not None
        and row.value("compression_vs_CSR") >= 1.2
        and row.value("speedup_vs_CSR") < 1.0
    ]
    high_compression_slow.sort(key=lambda row: (row.value("speedup_vs_CSR") or math.inf, -(row.value("compression_vs_CSR") or 0)))

    no_compression_fast = [
        row
        for row in non_csr
        if row.value("compression_vs_CSR") is not None
        and row.value("speedup_vs_CSR") is not None
        and row.value("compression_vs_CSR") < 1.0
        and row.value("speedup_vs_CSR") > 1.0
    ]
    no_compression_fast.sort(key=lambda row: (-(row.value("speedup_vs_CSR") or 0), row.value("compression_vs_CSR") or math.inf))
    vector_like = 0
    tiny_csr = 0
    csr_avg_ms_by_matrix = {
        row.matrix: row.value("kernel_avg_ms")
        for row in rows
        if row.algorithm == "CSR"
    }
    for row in no_compression_fast:
        nrows = row.value("nrows")
        ncols = row.value("ncols")
        if nrows == 1 or ncols == 1:
            vector_like += 1
        csr_avg = csr_avg_ms_by_matrix.get(row.matrix)
        if csr_avg is not None and csr_avg < 0.05:
            tiny_csr += 1

    lines: List[str] = []
    lines.append("Benchmark CSV analysis")
    lines.append("=" * 80)
    lines.append(f"Rows used: {len(rows)}")
    lines.append(f"Matrices: {len(matrices)}")
    lines.append(f"Algorithms: {', '.join(algorithms)}")
    lines.append("")
    lines.append("Generated files:")
    for output in outputs:
        lines.append(f"  - {output}")
    lines.append("")

    lines.append("Metric consistency checks")
    lines.append("-" * 80)
    for name, check in (("speedup_vs_CSR", speedup_check), ("compression_vs_CSR", compression_check)):
        lines.append(
            f"{name}: checked={check['checked']}, mismatches(>1e-6 rel)={check['mismatches']}, "
            f"max_rel_error={format_float(check['max_rel_error'], 6)}"
        )
        worst = check["worst"]
        if worst is not None:
            rel, row, expected, actual = worst
            lines.append(
                f"  worst: matrix={Path(row.matrix).name}, algorithm={row.algorithm}, "
                f"expected={format_float(expected, 8)}, csv={format_float(actual, 8)}, rel={format_float(rel, 6)}"
            )
    lines.append("")

    lines.append("Algorithm summary")
    lines.append("-" * 80)
    lines.append(
        "algorithm\tcount\tspeedup_gmean\tspeedup_median\tspeedup>1_%\t"
        "compression_gmean\tcompression_median\tcompression>1_%\tmedian_kernel_ms\tmedian_size_MB\tmedian_compress_s"
    )
    for item in summaries:
        lines.append(
            f"{item['algorithm']}\t{item['count']}\t"
            f"{format_float(item['speedup_gmean'])}\t{format_float(item['speedup_median'])}\t{format_float(item['speedup_win_pct'])}\t"
            f"{format_float(item['compression_gmean'])}\t{format_float(item['compression_median'])}\t{format_float(item['compressed_pct'])}\t"
            f"{format_float(item['kernel_avg_ms_median'])}\t{format_float(item['size_MB_median'])}\t{format_float(item['compress_s_median'])}"
        )
    lines.append("")

    lines.append("Compression analysis")
    lines.append("-" * 80)
    lines.append("compression_vs_CSR > 1 means smaller than CSR; < 1 means larger than CSR.")
    lines.append(f"Non-CSR compression geometric mean: {format_float(geometric_mean(compressions))}")
    lines.append(f"Non-CSR compression median: {format_float(median(compressions) if compressions else None)}")
    lines.append(f"Non-CSR speedup geometric mean: {format_float(geometric_mean(speedups))}")
    lines.append(f"Non-CSR speedup median: {format_float(median(speedups) if speedups else None)}")
    lines.append(f"log(compression) vs log(speedup) Pearson correlation: {format_float(corr)}")
    lines.append("")
    lines.append("Best compression count by matrix:")
    for algorithm, count in best_compression.most_common():
        lines.append(f"  {algorithm}: {count}")
    lines.append("")
    lines.append("Best speedup count by matrix:")
    for algorithm, count in best_speedup.most_common():
        lines.append(f"  {algorithm}: {count}")
    lines.append("")
    lines.append(f"High compression but slow cases (compression>=1.2 and speedup<1): {len(high_compression_slow)}")
    for row in high_compression_slow[:20]:
        lines.append(
            f"  {Path(row.matrix).name}\t{row.algorithm}\t"
            f"speedup={format_float(row.value('speedup_vs_CSR'))}\t"
            f"compression={format_float(row.value('compression_vs_CSR'))}\t"
            f"avg_ms={format_float(row.value('kernel_avg_ms'))}\t"
            f"size_MB={format_float(row.value('size_MB'))}"
        )
    lines.append("")
    lines.append(f"No-compression but faster cases (compression<1 and speedup>1): {len(no_compression_fast)}")
    lines.append(f"  vector-like rows among them: {vector_like}")
    lines.append(f"  rows whose CSR kernel_avg_ms < 0.05 ms among them: {tiny_csr}")
    lines.append("  These cases are usually overhead-bound, RHS/vector-like .mtx files, or very tiny matrices.")
    for row in no_compression_fast[:20]:
        lines.append(
            f"  {Path(row.matrix).name}\t{row.algorithm}\t"
            f"nrows={format_float(row.value('nrows'), 0)}\t"
            f"ncols={format_float(row.value('ncols'), 0)}\t"
            f"nnz={format_float(row.value('nnz'), 0)}\t"
            f"speedup={format_float(row.value('speedup_vs_CSR'))}\t"
            f"compression={format_float(row.value('compression_vs_CSR'))}\t"
            f"avg_ms={format_float(row.value('kernel_avg_ms'))}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze CSR-dtANS benchmark CSV files and generate speedup plots plus a text report."
    )
    parser.add_argument("csv_path", type=Path, help="Path to benchmark CSV, e.g. all_mtx_benchmark_results.csv")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory. Default: CSV parent directory.")
    parser.add_argument("--prefix", default=None, help="Output filename prefix. Default: CSV stem.")
    parser.add_argument("--include-failures", action="store_true", help="Include rows whose success column is not SUCCESS.")
    parser.add_argument("--exclude-vectors", action="store_true", help="Exclude vector-like matrices where nrows==1 or ncols==1.")
    parser.add_argument("--min-nnz", type=float, default=None, help="Exclude whole matrices whose nnz is smaller than this threshold.")
    parser.add_argument("--min-csr-avg-ms", type=float, default=None, help="Exclude whole matrices whose CSR kernel_avg_ms is smaller than this threshold.")
    parser.add_argument("--max-scatter-points", type=int, default=6000, help="Maximum points in the scatter SVG.")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed for large scatter plots.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    csv_path = args.csv_path.expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    out_dir = (args.out_dir.expanduser().resolve() if args.out_dir else csv_path.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or csv_path.stem

    rows = read_rows(csv_path, include_failures=args.include_failures)
    rows, filter_notes = filter_rows(rows, args.exclude_vectors, args.min_nnz, args.min_csr_avg_ms)
    if not rows:
        raise RuntimeError("No usable rows found in CSV.")
    for note in filter_notes:
        print(note)

    boxplot_path = out_dir / f"{prefix}_speedup_boxplot.svg"
    scatter_path = out_dir / f"{prefix}_speedup_vs_compression.svg"
    summary_csv_path = out_dir / f"{prefix}_algorithm_summary.csv"
    analysis_path = out_dir / f"{prefix}_analysis.txt"

    make_speedup_boxplot(rows, boxplot_path)
    make_speedup_compression_scatter(rows, scatter_path, args.max_scatter_points, args.seed)
    summaries = summarize_algorithm(rows)
    write_summary_csv(summary_csv_path, summaries)
    write_analysis_txt(analysis_path, rows, summaries, [boxplot_path, scatter_path, summary_csv_path, analysis_path])

    print(f"Wrote {boxplot_path}")
    print(f"Wrote {scatter_path}")
    print(f"Wrote {summary_csv_path}")
    print(f"Wrote {analysis_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
