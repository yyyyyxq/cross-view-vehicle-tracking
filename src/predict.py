"""下一路口预测：从关联结果自建"相机+行驶方向"转移图（不读 gt），输出 top-k 与 ETA。

方向由 tracklet 的 world 轨迹首尾差分算（8 个朝向 bin），直行/左转/右转天然分开，
避免同一路口不同流向互相稀释概率。

用法: python src/predict.py --scenario S03
输出: work/demo/{scen}/index.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np
import pandas as pd

from common import WORK, ensure_dirs

N_DIRS = 8


def dir_bin(row: pd.Series) -> int:
    dx, dy = float(row["wx1"] - row["wx0"]), float(row["wy1"] - row["wy0"])
    if not (np.isfinite(dx) and np.isfinite(dy)) or (abs(dx) < 1e-6 and abs(dy) < 1e-6):
        return -1
    ang = math.atan2(dy, dx)
    return int(((ang + math.pi) / (2 * math.pi) * N_DIRS) % N_DIRS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S03")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    ensure_dirs()
    assoc = WORK / "assoc"
    meta = pd.read_parquet(assoc / f"{args.scenario}_tracklets.parquet")
    chains = json.loads((assoc / f"{args.scenario}_chains.json").read_text(encoding="utf-8"))["chains"]
    meta["db"] = [dir_bin(r) for _, r in meta.iterrows()]

    trans_dir: dict[tuple[str, int], list[str]] = defaultdict(list)
    trans_cam: dict[str, list[str]] = defaultdict(list)
    gaps: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for ch in chains:
        for a, b in zip(ch, ch[1:]):
            ca, cb = str(meta["cam"].iloc[a]), str(meta["cam"].iloc[b])
            db = int(meta["db"].iloc[a])
            gap = float(meta["t0"].iloc[b] - meta["t1"].iloc[a])
            trans_dir[(ca, db)].append(cb)
            trans_cam[ca].append(cb)
            gaps[(ca, db, cb)].append(gap)

    all_gaps = [g for v in gaps.values() for g in v]
    global_gap = float(np.median(all_gaps)) if all_gaps else 60.0

    def predict_from(cam: str, db: int) -> list[list]:
        nxt = trans_dir.get((cam, db), [])
        if not nxt:  # 该(相机,方向)没有样本时退回只看相机
            nxt = trans_cam.get(cam, [])
        if not nxt:
            return []
        uniq, cnt = np.unique(nxt, return_counts=True)
        order = np.argsort(-cnt)
        out = []
        for k in order[: args.topk]:
            cb = str(uniq[k])
            prob = (cnt[k] + 0.01) / (len(nxt) + 0.01 * len(uniq))
            eta = gaps.get((cam, db, cb)) or gaps.get((cam, -1, cb)) or [global_gap]
            out.append([cb, round(float(prob), 3), round(float(np.median(eta)), 1)])
        return out

    vehicles = []
    hits1 = hits3 = total = 0
    for gid, ch in enumerate(chains):
        if len(ch) < 2:
            continue
        visits = []
        for k, idx in enumerate(ch):
            row = meta.iloc[idx]
            prev = meta.iloc[ch[k - 1]] if k > 0 else None
            pred = predict_from(str(prev["cam"]), int(prev["db"])) if prev is not None else []
            item = {
                "cam": row["cam"], "t0": round(float(row["t0"]), 1), "t1": round(float(row["t1"]), 1),
                "gap": round(float(row["t0"] - prev["t1"]), 1) if prev is not None else None,
                "dir": int(row["db"]), "cls": int(row["cls"]), "pred": pred,
            }
            if prev is not None:
                total += 1
                if pred and pred[0][0] == row["cam"]:
                    hits1 += 1
                if any(p[0] == row["cam"] for p in pred):
                    hits3 += 1
                item["hit1"] = bool(pred and pred[0][0] == row["cam"])
            visits.append(item)
        vehicles.append({"gid": gid, "n_visits": len(visits), "visits": visits})

    vehicles.sort(key=lambda v: -v["n_visits"])
    nodes = {}
    for cam, g in meta.groupby("cam"):
        xs = g["wx0"].dropna().to_numpy()
        ys = g["wy0"].dropna().to_numpy()
        nodes[cam] = [float(np.median(xs)), float(np.median(ys))] if len(xs) and len(ys) else None

    out = WORK / "demo" / args.scenario
    out.mkdir(parents=True, exist_ok=True)
    index = {
        "scenario": args.scenario,
        "cameras": [[str(k), v] for k, v in nodes.items()],
        "transition_prob": {cam: predict_from(cam, -1) for cam in trans_cam},
        "stats": {"visits_predicted": total, "hit1": hits1, "hit3": hits3,
                  "hit1_rate": round(hits1 / total, 3) if total else 0.0,
                  "hit3_rate": round(hits3 / total, 3) if total else 0.0},
        "vehicles": vehicles,
    }
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"vehicles": len(vehicles), **index["stats"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
