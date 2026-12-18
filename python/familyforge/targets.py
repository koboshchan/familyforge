"""Main baseline.csv loader and structural target prioritizer.

Identifies the highest-leverage `n` values where `main` is structurally vulnerable:
  - Tier A (`single_angle`): n >= 100 stuck in a single tilt angle (n_angles == 1) with L - sqrt(n) > 0.49
  - Tier B (`near_integer_wall`): pure zero-tilt L == k near k(k-1) where twin-band/trapezoid can crack L < k
  - Tier C (`k2_plus_1_bump`): k^2 + 1 .. k^2 + 3 excess spikes with huge local bump over neighbors
  - Tier D (`high_n_excess`): largest absolute L - sqrt(n) for n >= 300 (multi-domain structural headroom)
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .certify import DEFAULT_BASELINE_CSV
from .close_cpu import extent


def load_main_layouts(
    merged_csv: Path = DEFAULT_BASELINE_CSV,
    n_subset: Optional[set[int]] = None,
) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
    """Stream `baseline.csv` into `{n: (n, 3) float64}` and `{n: L_main}` with minimal RAM."""
    buckets: Dict[int, List[Tuple[int, float, float, float]]] = {}
    with merged_csv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:6] != ["id", "n", "square_id", "x", "y", "angle"]:
            raise ValueError(f"Unexpected baseline.csv header: {header}")
        for row in reader:
            n = int(row[1])
            if n_subset is not None and n not in n_subset:
                continue
            buckets.setdefault(n, []).append((int(row[2]), float(row[3]), float(row[4]), float(row[5])))

    layouts: Dict[int, np.ndarray] = {}
    sides: Dict[int, float] = {}
    for n, items in buckets.items():
        items.sort(key=lambda t: t[0])
        arr = np.array([[t[1], t[2], t[3]] for t in items], dtype=np.float64)
        layouts[n] = arr
        sides[n] = extent(arr)
    return layouts, sides


def rank_structural_targets(
    layouts: Dict[int, np.ndarray],
    sides: Dict[int, float],
    max_targets: int = 80,
) -> List[Dict[str, object]]:
    """Classify and prioritize `n` targets with matched recommended families."""
    records = []
    for n in sorted(layouts):
        if n < 30:
            continue
        arr = layouts[n]
        L = sides[n]
        sqn = math.sqrt(n)
        gap = L - sqn
        excess = L / sqn - 1.0
        ang = np.abs(((arr[:, 2] + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0)
        ntilt = int((ang > 0.01).sum())
        uniq_a = len(np.unique(np.round(np.rad2deg(ang[ang > 0.01]), 0))) if ntilt else 0
        k = math.ceil(sqn)
        deficit = k * k - n

        tier = "general"
        priority = excess * 100.0 + gap * 10.0
        rec_families = ["mixed_angle_main_graft", "interior_grain_junction", "kinked_corrugated_strip"]

        if ntilt == 0 and deficit >= max(7, int(0.8 * k)):
            tier = "near_integer_wall"
            priority = 90.0 + (deficit / k) * 20.0 + gap * 15.0
            rec_families = ["mitered_twin_band_junction", "bui_mcclenagan_trapezoid", "interior_grain_junction"]
        elif n >= 100 and uniq_a == 1 and gap >= 0.495:
            tier = "single_angle_stuck"
            priority = 100.0 + gap * 30.0 + excess * 40.0
            rec_families = ["interior_grain_junction", "kinked_corrugated_strip", "mixed_angle_main_graft", "bui_mcclenagan_trapezoid"]
        elif n >= 100 and (n - (k - 1) ** 2) in (1, 2, 3) and gap >= 0.48:
            tier = "k2_plus_1_bump"
            priority = 95.0 + gap * 25.0 + excess * 50.0
            rec_families = ["mitered_twin_band_junction", "bui_mcclenagan_trapezoid", "mixed_angle_main_graft"]
        elif n >= 300 and gap >= 0.495:
            tier = "high_n_excess"
            priority = 88.0 + gap * 25.0 + excess * 30.0
            rec_families = ["mixed_angle_main_graft", "kinked_corrugated_strip", "bui_mcclenagan_trapezoid", "interior_grain_junction"]

        records.append({
            "n": n,
            "L_main": round(L, 12),
            "gap": round(gap, 6),
            "excess": round(excess, 6),
            "ntilt": ntilt,
            "n_angles": uniq_a,
            "deficit": deficit,
            "tier": tier,
            "priority": round(priority, 4),
            "families": rec_families,
        })

    records.sort(key=lambda r: r["priority"], reverse=True)
    return records[:max_targets]
