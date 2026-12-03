"""用 gt 统计"车在当前机位出现后，下一次出现在哪个机位"——相机级转移先验。

gt 的 ID 跨机位一致，所以按 ID 把各机位的首帧时间排序，相邻两个机位就是一次转移。
产出 work/priors/{scen}_camera_trans.json：
  { "c002": {"total": 120, "next": {"c003": {"n": 70, "eta_p50": 12.3}, ...}} }

用法: python src/gt_trans.py --scenario S04
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from common import WORK, ensure_dirs, find_dataset_root, scan_cameras


def read_gt_first(cam_dir):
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
    ap.add_argument("--scenario", default="S04")
    args = ap.parse_args()
    ensure_dirs()
    root = find_dataset_root()
    cams = [c for c in scan_cameras(root) if c["scenario"] == args.scenario]
    per_cam = {str(c["cam"]): read_gt_first(c["video"].parent) for c in cams}
    per_cam = {k: v for k, v in per_cam.items() if v}

    # 同一 ID 的机位访问序列（按首帧时间）
    visits: dict[int, list[tuple[float, str]]] = defaultdict(list)
    for cam, first in per_cam.items():
        for tid, fr in first.items():
            visits[tid].append((fr / 10.0, cam))

    trans = {cam: {"total": 0, "next": defaultdict(lambda: {"gaps": []})} for cam in per_cam}
    for tid, seq in visits.items():
        seq.sort()
        # 同一机位重复出现只保留第一次
        seq2, seen = [], set()
        for t, cam in seq:
            if cam in seen:
                continue
            seen.add(cam)
            seq2.append((t, cam))
        for (ta, ca), (tb, cb) in zip(seq2, seq2[1:]):
            gap = tb - ta
            if not (0 < gap < 900):
                continue
            trans[ca]["total"] += 1
            trans[ca]["next"][cb]["gaps"].append(gap)

    out = {}
    for cam, d in trans.items():
        if d["total"] == 0:
            continue
        nxt = {}
        for cb, g in d["next"].items():
            arr = np.array(g["gaps"])
            nxt[cb] = {"n": int(len(arr)), "eta_p50": float(np.median(arr)),
                       "eta_p10": float(np.percentile(arr, 10)), "eta_p90": float(np.percentile(arr, 90))}
        out[cam] = {"total": d["total"], "next": nxt}

    p = WORK / "priors" / f"{args.scenario}_camera_trans.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{args.scenario}: {len(out)} 个机位有转移统计，写入 {p}")
    for cam in list(out)[:5]:
        nxt = sorted(out[cam]["next"].items(), key=lambda kv: -kv[1]["n"])[:3]
        tot = out[cam]["total"]
        print(f"  {cam} (total {tot}):", ", ".join(f"{k} {v['n']}/{tot} {v['eta_p50']:.0f}s" for k, v in nxt))


if __name__ == "__main__":
    main()
