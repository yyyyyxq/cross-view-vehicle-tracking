"""挑一个适合做 demo 的链：跨机位、gt 纯净、时长合适。

用法: python src/pick_demo.py --scenario S03 [--top 8]
输出候选列表 + 可直接跑的 render_multi 命令。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import WORK, find_dataset_root, scan_cameras


def load_gt(root, scen):
    g = {}
    for c in scan_cameras(root):
        if c["scenario"] != scen:
            continue
        gtf = c["video"].parent / "gt" / "gt.txt"
        if not gtf.exists():
            continue
        per = g.setdefault(c["cam"], {})
        for line in gtf.read_text(errors="ignore").splitlines():
            f = line.split(",")
            if len(f) < 6:
                continue
            per.setdefault(int(f[0]), []).append((int(f[1]), *map(float, f[2:6])))
    return g


def gtid_of(row, tracks, gt):
    t = tracks[row.cam]
    g = t[t.tid == row.tid]
    votes: dict[int, int] = {}
    for rr in g.itertuples():
        for gtid, x, y, w, h in gt.get(row.cam, {}).get(int(rr.frame), []):
            ix1, iy1 = max(rr.x1, x), max(rr.y1, y)
            ix2, iy2 = min(rr.x2, x + w), min(rr.y2, y + h)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            if iw * ih <= 0:
                continue
            iou = iw * ih / ((rr.x2 - rr.x1) * (rr.y2 - rr.y1) + w * h - iw * ih)
            if iou > 0.5:
                votes[gtid] = votes.get(gtid, 0) + 1
    return max(votes, key=votes.get) if votes else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--min-visits", type=int, default=3)
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()

    root = find_dataset_root()
    assoc = WORK / "assoc" / f"{args.scenario}_tracklets.parquet"
    if not assoc.exists():
        raise SystemExit(f"没有 {assoc}，先跑 associate.py")
    a = pd.read_parquet(assoc)
    gt = load_gt(root, args.scenario)
    tracks = {}
    for cam in a["cam"].unique():
        p = None
        for f in (WORK / "tracks").glob(f"*_{args.scenario}_{cam}.parquet"):
            p = f
        if p:
            tracks[cam] = pd.read_parquet(p)

    cache: dict[tuple[str, int], int | None] = {}

    def gid_for(r):
        k = (r.cam, int(r.tid))
        if k not in cache:
            cache[k] = gtid_of(r, tracks, gt)
        return cache[k]

    out = []
    for g, ch in a.groupby("gid"):
        if len(ch) < args.min_visits:
            continue
        ids = {gid_for(r) for r in ch.itertuples()}
        ids.discard(None)
        if len(ids) != 1:
            continue
        ch = ch.sort_values("t0")
        span = float(ch["t1"].max() - ch["t0"].min())
        out.append({
            "gid": int(g), "gt": int(list(ids)[0]), "visits": len(ch), "span": round(span, 1),
            "cams": "→".join(ch["cam"]), "t0": round(float(ch["t0"].iloc[0]), 1),
            "t1": round(float(ch["t1"].max()), 1),
        })
    out.sort(key=lambda x: (-x["visits"], -x["span"]))
    if not out:
        print(f"{args.scenario}: 没有 ≥{args.min_visits} 次访问且 gt 纯净的链")
        return
    print(f"{args.scenario}: {len(out)} 条候选")
    for o in out[: args.top]:
        print(f"  gid {o['gid']:4d}  gt {o['gt']:4d}  {o['visits']} 次  {o['span']:6.1f}s  "
              f"{o['t0']:6.1f}–{o['t1']:6.1f}  {o['cams']}")
    top = out[0]
    print(f"\n渲染: python src/render_multi.py --scenario {args.scenario} --gid {top['gid']} "
          f"--t0 {max(0, top['t0'] - 4):.0f} --t1 {top['t1'] + 4:.0f}")


if __name__ == "__main__":
    main()
