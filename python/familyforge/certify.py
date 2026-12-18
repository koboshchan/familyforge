"""Standalone high-precision dual-transport (literal decimal + pandas roundtrip) SAT certifier."""
from __future__ import annotations

import csv
from decimal import Decimal
import io
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mpmath as mp
import numpy as np
import pandas as pd

DEFAULT_BASELINE_CSV = Path(os.environ.get("FAMILYFORGE_BASELINE_CSV", "baseline.csv"))


def _strip_s(val: str) -> str:
    return val[1:] if val.startswith("s") else val


def format_final_csv(groups_p: Dict[int, np.ndarray], safety_scale: float = 1.0) -> str:
    """Format `{n: arr(n, 3)}` (angles in radians) into `id,x,y,deg` with `s`-prefixed decimals."""
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["id", "x", "y", "deg"])
    with mp.workdps(95):
        for n in sorted(groups_p):
            arr = np.asarray(groups_p[n], dtype=np.float64)
            if arr.shape != (n, 3):
                raise ValueError(f"Expected shape ({n}, 3), got {arr.shape}")
            scale_mp = mp.mpf(repr(float(safety_scale)))
            for sid in range(n):
                x = mp.mpf(repr(float(arr[sid, 0]))) * scale_mp
                y = mp.mpf(repr(float(arr[sid, 1]))) * scale_mp
                deg = mp.mpf(repr(float(arr[sid, 2]))) * 180 / mp.pi
                writer.writerow([
                    f"{n:03d}_{sid}",
                    "s" + mp.nstr(x, 30),
                    "s" + mp.nstr(y, 30),
                    "s" + mp.nstr(deg, 75),
                ])
    return out.getvalue()


def _certify_csv_group_mp(n: int, rows: List[Tuple[str, str, str]]) -> Tuple[bool, str]:
    """Exact 80-digit mpmath SAT non-overlap & bounding-square evaluation."""
    if len(rows) != n:
        return False, f"wrong_count:{len(rows)}"
    with mp.workdps(80):
        xs, ys, cs, ss = [], [], [], []
        lo_x = mp.mpf("inf")
        hi_x = mp.mpf("-inf")
        lo_y = mp.mpf("inf")
        hi_y = mp.mpf("-inf")
        half = mp.mpf("0.5")
        for xv, yv, dv in rows:
            x = mp.mpf(_strip_s(xv))
            y = mp.mpf(_strip_s(yv))
            ang = mp.mpf(_strip_s(dv)) * mp.pi / 180
            c = mp.cos(ang)
            s = mp.sin(ang)
            h = half * (abs(c) + abs(s))
            lo_x = min(lo_x, x - h)
            hi_x = max(hi_x, x + h)
            lo_y = min(lo_y, y - h)
            hi_y = max(hi_y, y + h)
            xs.append(x); ys.append(y); cs.append(c); ss.append(s)

        for i in range(n):
            for j in range(i + 1, n):
                dx = xs[i] - xs[j]
                dy = ys[i] - ys[j]
                if dx * dx + dy * dy > mp.mpf("2.0001"):
                    continue
                co = cs[i] * cs[j] + ss[i] * ss[j]
                so = ss[i] * cs[j] - cs[i] * ss[j]
                r = half * (1 + abs(co) + abs(so))
                sep = max(
                    abs(dx * cs[i] + dy * ss[i]),
                    abs(-dx * ss[i] + dy * cs[i]),
                    abs(dx * cs[j] + dy * ss[j]),
                    abs(-dx * ss[j] + dy * cs[j]),
                )
                if sep < r - mp.mpf("1e-24"):
                    return False, f"overlap_{i}_{j}"
        side = max(hi_x - lo_x, hi_y - lo_y)
        return True, mp.nstr(side, 50)


def _parse_group_rows(csv_txt: str, n: int) -> List[Tuple[str, str, str]]:
    reader = csv.DictReader(io.StringIO(csv_txt))
    out: List[Tuple[int, str, str, str]] = []
    for row in reader:
        n_str, sid_str = row["id"].split("_")
        if int(n_str) == n:
            out.append((int(sid_str), row["x"], row["y"], row["deg"]))
    out.sort(key=lambda t: t[0])
    return [(t[1], t[2], t[3]) for t in out]


def measure_main_limits(n: int, merged_csv: Path = DEFAULT_BASELINE_CSV) -> Tuple[Decimal, Decimal]:
    """Measure baseline literal & pandas side lengths for `n` from an optional baseline CSV."""
    buckets: List[Tuple[int, float, float, float]] = []
    with merged_csv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:6] != ["id", "n", "square_id", "x", "y", "angle"]:
            raise ValueError(f"Unexpected baseline CSV header: {header}")
        for row in reader:
            if int(row[1]) == n:
                buckets.append((int(row[2]), float(row[3]), float(row[4]), float(row[5])))
    if len(buckets) != n:
        raise ValueError(f"Baseline n={n} incomplete ({len(buckets)}/{n})")
    buckets.sort(key=lambda t: t[0])
    arr = np.array([[t[1], t[2], t[3]] for t in buckets], dtype=np.float64)
    csv_txt = format_final_csv({n: arr}, safety_scale=1.0)
    trans_txt = pd.read_csv(io.StringIO(csv_txt)).to_csv(index=False)
    ok_l, s_l = _certify_csv_group_mp(n, _parse_group_rows(csv_txt, n))
    ok_p, s_p = _certify_csv_group_mp(n, _parse_group_rows(trans_txt, n))
    if not (ok_l and ok_p):
        raise ValueError(f"Baseline n={n} failed certification: {s_l}, {s_p}")
    return Decimal(s_l), Decimal(s_p)


def certify_single_candidate(
    n: int,
    p: np.ndarray,
    merged_csv: Optional[Path] = DEFAULT_BASELINE_CSV,
    main_limits: Optional[Tuple[Decimal, Decimal]] = None,
    safety_factors: Tuple[float, ...] = (1.0, 1.0 + 1e-11, 1.0 + 1e-9, 1.0 + 1e-7),
) -> Dict[str, object]:
    """Certify a candidate layout `(n, 3)` in both literal-decimal and pandas-roundtrip modes."""
    if main_limits is None and merged_csv is not None and merged_csv.exists():
        main_limits = measure_main_limits(n, merged_csv)

    last_err = ""
    for sf in safety_factors:
        csv_txt = format_final_csv({n: p}, safety_scale=sf)
        trans_txt = pd.read_csv(io.StringIO(csv_txt)).to_csv(index=False)
        ok_l, s_l = _certify_csv_group_mp(n, _parse_group_rows(csv_txt, n))
        if not ok_l:
            last_err = s_l
            continue
        ok_p, s_p = _certify_csv_group_mp(n, _parse_group_rows(trans_txt, n))
        if not ok_p:
            last_err = s_p
            continue

        L_lit = Decimal(s_l)
        L_pd = Decimal(s_p)
        beats_main = False
        delta_lit = None
        delta_pd = None
        if main_limits is not None:
            beats_main = (L_lit < main_limits[0]) and (L_pd < main_limits[1])
            delta_lit = float(main_limits[0] - L_lit)
            delta_pd = float(main_limits[1] - L_pd)

        return {
            "n": n,
            "certified": True,
            "safety_factor": sf,
            "L_literal": str(L_lit),
            "L_pandas": str(L_pd),
            "beats_main": beats_main,
            "delta_L_literal": delta_lit,
            "delta_L_pandas": delta_pd,
            "delta_mm": (min(delta_lit, delta_pd) * 1000.0) if (delta_lit is not None and delta_pd is not None) else None,
            "is_dust": (min(delta_lit, delta_pd) < 1e-6) if (delta_lit is not None and delta_pd is not None) else False,
            "csv_text": csv_txt,
        }

    return {"n": n, "certified": False, "beats_main": False, "error": last_err or "certification_failed"}
