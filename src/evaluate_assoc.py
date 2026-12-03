"""内部质检：用 gt 的跨机位 ID 检查关联链纯度（只做自检，不参与 demo 流水线）。

用法: python src/evaluate_assoc.py --scenario S01
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from common import WORK, find_dataset_root, scan_cameras


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(root, scen):
    """(cam, frame) -> list of (gt_id, box)"""
    idx = defaultdict(list)
    for c in scan_cameras(root):
        if c["scenario"] != scen:
            continue
        gt = c["video"].parent / "gt" / "gt.txt"
        if not gt.exists():
            continue
        for line in gt.read_text(errors="ignore").splitlines():
            f = line.split(",")
            if len(f) < 6:
                continue
            try:
                fr, gid = int(f[0]), int(f[1])
                x, y, w, h = (float(v) for v in f[2:6])
            except ValueError:
                continue
            idx[(c["cam"], fr)].append((gid, (x, y, x + w, y + h)))
    return idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S01")
    args = ap.parse_args()
    root = find_dataset_root()
    gt = load_gt(root, args.scenario)
    df = pd.read_parquet(WORK / "assoc" / f"{args.scenario}_tracklets.parquet")

    # tracklet -> gt id（逐帧 IoU 多数投票）：tracklet 的框在 work/tracks 里
    boxes = defaultdict(list)
    for tp in (WORK / "tracks").glob(f"*_{args.scenario}_*.parquet"):
        t = pd.read_parquet(tp)
        for (cam, tid), g in t.groupby(["cam", "tid"]):
            for _, r in g.iloc[:: max(1, len(g) // 6)].iterrows():
                boxes[(cam, int(tid))].append((int(r.frame), (r.x1, r.y1, r.x2, r.y2)))
    votes: dict[tuple[str, int], Counter] = defaultdict(Counter)
    for (cam, tid), items in boxes.items():
        for fr, box in items:
            best = (0.0, None)
            for gid, gbox in gt.get((cam, fr), []):
                v = iou(box, gbox)
                if v > best[0]:
                    best = (v, gid)
            if best[0] > 0.5:
                votes[(cam, tid)][best[1]] += 1

    def gid_of(cam, tid):
        c = votes.get((cam, int(tid)))
        return c.most_common(1)[0][0] if c else None

    df["gtid"] = [gid_of(c, t) for c, t in zip(df["cam"], df["tid"])]

    # 链纯度
    chains: dict[int, list] = defaultdict(list)
    for _, r in df.iterrows():
        chains[int(r.gid)].append(r)
    multi = {g: rows for g, rows in chains.items() if len({r.cam for r in rows}) > 1}
    purity, n_pure, n_eval = [], 0, 0
    for g, rows in multi.items():
        ids = [r.gtid for r in rows if r.gtid is not None]
        if not ids:
            continue
        c = Counter(ids)
        n_eval += 1
        p = c.most_common(1)[0][1] / len(ids)
        purity.append(p)
        if p == 1.0:
            n_pure += 1

    # 跨机位 pair 精度/召回（同一链内不同机位的 tracklet 对）
    tp = fp = 0
    for g, rows in multi.items():
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if a.cam == b.cam or a.gtid is None or b.gtid is None:
                    continue
                if a.gtid == b.gtid:
                    tp += 1
                else:
                    fp += 1
    # 召回：gt 里同车跨机位的 tracklet 对总数（近似：每个 gt id 在多少不同机位出现）
    by_gt = defaultdict(set)
    for (cam, tid), c in votes.items():
        if c:
            by_gt[c.most_common(1)[0][0]].add(cam)
    pos_pairs = sum(len(cams) * (len(cams) - 1) // 2 for cams in by_gt.values())
    # 我方每个 tracklet 只算一次，理想召回近似：每对机位组合最多一对，偏乐观；仅作参考
    print(f"{args.scenario}: tracklets={len(df)}, 有gt的={int(df['gtid'].notna().sum())}")
    print(f"链数={len(chains)}, 跨机位链={len(multi)}, 可评估={n_eval}, 全纯链={n_pure}")
    if purity:
        print(f"链纯度 mean={np.mean(purity):.3f} median={np.median(purity):.3f} >=0.8 的比例={np.mean(np.array(purity)>=0.8):.3f}")
    print(f"链内跨机位对: 同gt={tp}, 异gt={fp}, precision={tp/max(tp+fp,1):.3f}")

    # 每个 gt id 被拆成几条链（过分割指标）
    chains_of_gt = defaultdict(set)
    for _, r in df.iterrows():
        if r.gtid is not None:
            chains_of_gt[r.gtid].add(int(r.gid))
    frag = [len(v) for v in chains_of_gt.values()]
    print(f"gt id 覆盖={len(chains_of_gt)}, 平均每条车被切成的链数={np.mean(frag):.2f}, 最长链={max(frag)}")


if __name__ == "__main__":
    main()
