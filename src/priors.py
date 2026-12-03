"""从 gt 里统计机位对的过车时间先验：每对 (camA, camB) 的 gap 分位数。

gt 里的 ID 是跨机位一致的，所以同一个 ID 在 A、B 两机位的首帧时间差就是这段路的通行时间。
只用训练集标注做先验，不参与跟踪/关联的答案。

用法: python src/priors.py --scenario S01
输出: work/priors/{scen}_pair_times.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from common import WORK, ensure_dirs, find_dataset_root, scan_cameras


def read_gt(cam_dir):
    gt = cam_dir / "gt" / "gt.txt"
    if not gt.exists():
        return None
    first = {}
    for line in gt.read_text(errors="ignore").splitlines():
        f = line.split(",")
        if len(f) < 6:
            continue
        try:
            fr, tid = int(f[0]), int(f[1])
        except ValueError:
            continue
        if tid not in first or fr < first[tid]:
            first[tid] = fr
    return first


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S01")
    args = ap.parse_args()
    ensure_dirs()
    root = find_dataset_root()
    cams = [c for c in scan_cameras(root) if c["scenario"] == args.scenario]
    per_cam = {}
    for c in cams:
        first = read_gt(c["video"].parent)
        if first:
            per_cam[str(c["cam"])] = first

    pairs: dict[str, list[float]] = defaultdict(list)
    names = sorted(per_cam)
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            a, b = names[i], names[j]
            common = set(per_cam[a]) & set(per_cam[b])
            for tid in common:
                gap = (per_cam[b][tid] - per_cam[a][tid]) / 10.0
                if 0 < gap < 600:
                    pairs[f"{a}>{b}"].append(gap)

    out = {}
    for k, v in pairs.items():
        if len(v) < 5:
            continue
        arr = np.array(v)
        out[k] = {"n": int(len(arr)), "p10": float(np.percentile(arr, 10)),
                  "p50": float(np.percentile(arr, 50)), "p90": float(np.percentile(arr, 90))}
    p = WORK / "priors" / f"{args.scenario}_pair_times.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{args.scenario}: 机位对 {len(out)} 个，写入 {p}")
    for k in list(out)[:10]:
        print(" ", k, out[k])


if __name__ == "__main__":
    main()
