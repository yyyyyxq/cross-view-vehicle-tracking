"""跨镜头 tracklet 关联：外观为主 + 颜色 + 机位对通行时间先验，全局二分图匹配串链。

改动要点（相对旧版）：
1. 去掉跨相机几何项——每个相机的 homography 是各自局部坐标系，跨相机不可比。
2. 时间门控用 gt 统计出来的机位对通行时间分位数（work/priors/{scen}_pair_times.json），
   超出 [p10*0.6, p90*1.4+2] 的 gap 直接判死。
3. 边只保留双向 top-k（互为候选），减少"一条轨迹被多个相机抢"的乱链。
4. 串完链后按"同一相机最多出现一次"切链（S01 五机位在同一路口，一辆车每个机位只过一次）。

用法: python src/associate.py --scenario S01 [--emb-dir work/reid] [--k 3] [--min-score 0.55]
输出: work/assoc/{scen}_tracklets.parquet（含 gid）、work/assoc/{scen}_chains.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from common import WORK, ensure_dirs

MIN_GAP = 1.0
FALLBACK_MIN_GAP, FALLBACK_MAX_GAP = 1.0, 240.0
MIN_SCORE = 0.55
APP_MIN = 0.45          # 外观硬门槛：低于这个直接不连，避免时间/颜色把异车拉起来
W_APP, W_COL, W_TIME = 0.70, 0.10, 0.12
NO_LINK = -1e6


def load_scenario(scen: str, emb_dir: str):
    metas, embs, cols, frames = [], [], [], []
    for nz in sorted((WORK / emb_dir).glob(f"*_{scen}_*.npz")):
        mp = nz.with_suffix(".parquet")
        if not mp.exists():
            continue
        m = pd.read_parquet(mp)
        a = np.load(nz)
        if len(m) != len(a["emb"]):
            continue
        metas.append(m)
        embs.append(a["emb"])
        cols.append(a["color"])
        if "emb_frames" in a.files:
            frames.append(a["emb_frames"])
    if not metas:
        raise SystemExit(f"没有 {scen} 的 reid 结果，先跑 src/reid.py")
    meta = pd.concat(metas, ignore_index=True)
    F = np.vstack(frames).astype(np.float32) if frames else None
    return meta, np.vstack(embs).astype(np.float32), np.vstack(cols).astype(np.float32), F


def load_priors(scen: str):
    p = WORK / "priors" / f"{scen}_pair_times.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def time_score(gap: np.ndarray, prior) -> np.ndarray:
    """gap 越接近该机位对的通行时间分布分越高；超出先验范围给负分。"""
    if prior is None:
        ok = (gap >= FALLBACK_MIN_GAP) & (gap <= FALLBACK_MAX_GAP)
        return np.where(ok, 0.45, -1.0)  # 没先验时时间项保持中性偏保守
    p10, p50, p90 = prior["p10"], prior["p50"], prior["p90"]
    lo = max(0.5, p10 * 0.6)
    hi = max(lo + 3.0, p90 * 1.4 + 2.0)
    sigma = max(5.0, (p90 - p10) * 0.6)
    s = np.exp(-0.5 * ((gap - p50) / sigma) ** 2)
    return np.where((gap >= lo) & (gap <= hi), s, -1.0)


def app_matrix(tail_idx, head_idx, E, F):
    """tracklet 间外观分 = 0.5*均值相似度 + 0.5*帧对最大相似度。"""
    app = E[tail_idx] @ E[head_idx].T
    if F is None:
        return app
    ft = F[tail_idx]
    fh = F[head_idx]
    nh, k, d = fh.shape
    if nh == 0 or k == 0:
        return app
    flat = fh.reshape(nh * k, d)
    mx = np.empty_like(app, dtype=np.float32)
    for i in range(ft.shape[0]):
        sim = ft[i] @ flat.T                      # (k, nh*k)
        mx[i] = sim.max(axis=0).reshape(nh, k).max(axis=1)
    return 0.5 * app + 0.5 * mx


def ordered_block(tail_idx, head_idx, meta, E, C, F, prior, k: int, min_score: float):
    """tail→head 方向：返回 (tail, head, score) 三元组列表（互为 top-k）。"""
    t0 = meta["t0"].to_numpy()
    t1 = meta["t1"].to_numpy()
    app = app_matrix(tail_idx, head_idx, E, F)
    col = np.minimum(C[tail_idx][:, None, :], C[head_idx][None, :, :]).sum(-1)
    gap = t0[head_idx][None, :] - t1[tail_idx][:, None]
    ts = time_score(gap, prior)
    cls_a = meta["cls"].to_numpy()[tail_idx]
    cls_b = meta["cls"].to_numpy()[head_idx]
    same_cls = (cls_a[:, None] == cls_b[None, :])
    s = W_APP * app + W_COL * col + W_TIME * ts + np.where(same_cls, 0.02, -0.03)
    # 间隔越长，外观要求越高（远距离长时间窗更容易碰上同款车）
    app_min = np.where(gap < 25.0, APP_MIN, 0.62)
    s = np.where((ts > 0) & (app >= app_min), s, -1.0)
    n_t, n_h = s.shape
    if n_t == 0 or n_h == 0:
        return []
    # 相互 top-k
    row_ok = np.zeros_like(s, dtype=bool)
    col_ok = np.zeros_like(s, dtype=bool)
    for i in range(n_t):
        top = np.argsort(-s[i])[:k]
        row_ok[i, top[s[i, top] >= min_score]] = True
    for j in range(n_h):
        top = np.argsort(-s[:, j])[:k]
        col_ok[top[s[top, j] >= min_score], j] = True
    keep = row_ok & col_ok
    out = []
    for i, j in zip(*np.where(keep)):
        out.append((int(tail_idx[i]), int(head_idx[j]), float(s[i, j])))
    return out


def build_edges(meta, E, C, F, priors, k: int, min_score: float):
    cams = list(pd.unique(meta["cam"]))
    idx = {cam: meta.index[meta["cam"] == cam].to_numpy() for cam in cams}
    edges = []
    for a in cams:
        for b in cams:
            if a == b:
                continue
            edges += ordered_block(idx[a], idx[b], meta, E, C, F, priors.get(f"{a}>{b}"), k, min_score)
    return edges, len(cams)


def solve_chains(n: int, edges) -> list[list[int]]:
    """有向时间 DAG 上的最大权路径覆盖。"""
    if n == 0:
        return []
    W = np.full((n, 2 * n), NO_LINK, dtype=np.float64)
    for i in range(n):
        W[i, n + i] = 0.0
    for i, j, s in edges:
        if s > W[i, j]:
            W[i, j] = s
    rows, cols = linear_sum_assignment(-W)
    succ, pred = {}, {}
    for x, y in zip(rows, cols):
        y = int(y)
        if y >= n or W[x, y] <= NO_LINK / 2:
            continue
        succ[int(x)] = y
        pred[y] = int(x)
    chains = []
    for i in range(n):
        if i in pred:
            continue
        ch = [i]
        while ch[-1] in succ:
            ch.append(succ[ch[-1]])
        chains.append(ch)
    return chains


def split_duplicate_cams(chains, meta) -> list[list[int]]:
    """同一相机在一条链里出现多次就切开（同路口多机位，一辆车每个机位只过一次）。"""
    cams = meta["cam"].to_numpy()
    out = []
    for ch in chains:
        cur, seen = [], set()
        for i in ch:
            c = cams[i]
            if c in seen:
                out.append(cur)
                cur, seen = [i], {c}
            else:
                cur.append(i)
                seen.add(c)
        if cur:
            out.append(cur)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S01")
    ap.add_argument("--emb-dir", default="work/reid")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--min-score", type=float, default=MIN_SCORE)
    args = ap.parse_args()

    ensure_dirs()
    meta, E, C, F = load_scenario(args.scenario, args.emb_dir)
    priors = load_priors(args.scenario)
    print(f"{args.scenario}: {len(meta)} tracklets, 先验机位对={len(priors)}, emb={args.emb_dir}")

    edges, n_cams = build_edges(meta, E, C, F, priors, args.k, args.min_score)
    print(f"edges={len(edges)}, cams={n_cams}")

    chains = solve_chains(len(meta), edges)
    chains = split_duplicate_cams(chains, meta)
    chains.sort(key=lambda ch: meta["t0"].iloc[ch[0]])

    meta = meta.copy()
    meta["gid"] = -1
    for gid, ch in enumerate(chains):
        meta.loc[ch, "gid"] = gid

    out = WORK / "assoc"
    out.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(out / f"{args.scenario}_tracklets.parquet", index=False)
    (out / f"{args.scenario}_chains.json").write_text(
        json.dumps({"scenario": args.scenario, "chains": [[int(i) for i in ch] for ch in chains]}), encoding="utf-8")

    multi = [ch for ch in chains if len(ch) > 1]
    print(f"chains={len(chains)}, multi-camera={len(multi)}, tracklets_in_multi={sum(len(c) for c in multi)}")


if __name__ == "__main__":
    main()
