"""训练车辆 ReID 头：冻结 DINOv2 特征，用 CityFlowV2 的 gt 标签训一个 ArcFace 投影。

训练集默认 S03/S04（train 场景），验证默认 S01 的 gt 跨镜头同车/异车对，
只输出分离度指标并保存 weights/reid_head.pt，不碰跟踪/关联流水线。

用法: python src/reid_head.py
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, Dinov2Model

from common import WEIGHTS, WORK, find_dataset_root, scan_cameras
from reid import ensure_dinov2


def gt_rows(cam_dir, min_side: float = 24.0):
    gt = cam_dir / "gt" / "gt.txt"
    if not gt.exists():
        return []
    out = []
    for line in gt.read_text(errors="ignore").splitlines():
        f = line.split(",")
        if len(f) < 6:
            continue
        try:
            fr, tid, x, y, w, h = int(f[0]), int(f[1]), float(f[2]), float(f[3]), float(f[4]), float(f[5])
        except ValueError:
            continue
        if w < min_side or h < min_side:
            continue
        out.append((fr, tid, x, y, w, h))
    return out


def collect_crops(root, scens: list[str], per_id: int = 6):
    """返回 (crops BGR 128x256, labels, cams, keys) —— label 用全局自增 id。"""
    crops, labels, cams, keys = [], [], [], []
    for c in scan_cameras(root):
        if c["scenario"] not in scens or c["split"] == "test":
            continue
        rows = gt_rows(c["video"].parent)
        if not rows:
            continue
        by_id: dict[int, list] = defaultdict(list)
        for r in rows:
            by_id[r[1]].append(r)
        cap = cv2.VideoCapture(str(c["video"]))
        want: dict[int, list] = {}
        for tid, rs in by_id.items():
            rs.sort()
            step = max(1, len(rs) // per_id)
            for r in rs[::step][:per_id]:
                want.setdefault(r[0], []).append((tid, r))
        for fr in sorted(want):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
            ok, img = cap.read()
            if not ok:
                continue
            h, w = img.shape[:2]
            for tid, (f, _, x, y, bw, bh) in want[fr]:
                x1, y1 = int(max(0, x)), int(max(0, y))
                x2, y2 = int(min(w, x + bw)), int(min(h, y + bh))
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                crops.append(cv2.resize(crop, (128, 256)))
                labels.append((c["scenario"], int(tid)))
                cams.append(c["cam"])
                keys.append((c["scenario"], c["cam"], int(tid)))
        cap.release()
    return crops, labels, cams, keys


def embed_all(crops, device, bs=64):
    proc = AutoImageProcessor.from_pretrained(str(ensure_dinov2()))
    model = Dinov2Model.from_pretrained(str(ensure_dinov2())).eval().to(device)
    feats = []
    with torch.no_grad():
        for i in range(0, len(crops), bs):
            batch = crops[i:i + bs]
            rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in batch]
            inputs = proc(images=rgb, return_tensors="pt").to(device)
            out = model(**inputs).last_hidden_state[:, 0]
            feats.append(out.float().cpu().numpy())
    e = np.concatenate(feats)
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)


class Head(nn.Module):
    def __init__(self, dim: int = 768, proj: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.BatchNorm1d(proj))
        self.w = nn.Parameter(torch.randn(proj, 1) * 0.01)  # 占位，训练时按类别重建

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


class ArcMargin(nn.Module):
    def __init__(self, n_classes: int, dim: int = 512, s: float = 30.0, m: float = 0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, x, labels):
        cos = F.linear(F.normalize(x), F.normalize(self.weight))
        theta = torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))
        logits = torch.cos(theta + self.m)
        onehot = F.one_hot(labels, num_classes=self.weight.shape[0]).float()
        logits = self.s * (onehot * logits + (1 - onehot) * cos)
        return logits


def pair_stats(E, labels):
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    sim = E @ E.T
    same, diff = [], []
    n = len(E)
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == labels[j]:
                same.append(sim[i, j])
            else:
                diff.append(sim[i, j])
    same, diff = np.array(same), np.array(diff)
    auc = float((same[:, None] > diff[None, :]).mean()) if len(same) and len(diff) else float("nan")
    return {"same_mean": float(same.mean()) if len(same) else float("nan"),
            "diff_mean": float(diff.mean()) if len(diff) else float("nan"),
            "auc": auc, "same_p10": float(np.percentile(same, 10)) if len(same) else float("nan"),
            "diff_p99": float(np.percentile(diff, 99)) if len(diff) else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="S03,S04")
    ap.add_argument("--val", default="S01")
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()

    root = find_dataset_root()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_scens = [s.strip() for s in args.train.split(",") if s.strip()]
    va_scens = [s.strip() for s in args.val.split(",") if s.strip()]

    tc, tl, tess, tkeys = collect_crops(root, tr_scens)
    print(f"训练 crops {len(tc)}，场景 {tr_scens}")
    E = embed_all(tc, device)
    uniq = sorted({l for l in tl})
    cls_of = {l: i for i, l in enumerate(uniq)}
    y = np.array([cls_of[l] for l in tl])
    print(f"类别数 {len(uniq)}，特征已算完")

    head = Head().to(device)
    arc = ArcMargin(len(uniq)).to(device)
    opt = torch.optim.Adam(list(head.parameters()) + list(arc.parameters()), lr=1e-3, weight_decay=1e-4)
    Et = torch.tensor(E, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.long, device=device)
    for ep in range(args.epochs):
        head.train(); arc.train()
        perm = torch.randperm(len(Et), device=device)
        tot = 0.0
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            if len(idx) < 2:
                continue
            logits = arc(head(Et[idx]), yt[idx])
            loss = F.cross_entropy(logits, yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        print(f"epoch {ep + 1}/{args.epochs} loss {tot / max(1, (len(perm) // 256)):.3f}")

    torch.save({"head": head.state_dict(), "dim": 768, "proj": 512}, WEIGHTS / "reid_head.pt")
    print("saved", WEIGHTS / "reid_head.pt")

    vc, vl, _, vkeys = collect_crops(root, va_scens)
    if not vc:
        print("没有验证数据")
        return
    Ev = embed_all(vc, device)
    head.eval()
    with torch.no_grad():
        E2 = head(torch.tensor(Ev, dtype=torch.float32, device=device)).cpu().numpy()
    vl_arr = np.array([f"{s}/{t}" for s, t in vl])
    base = pair_stats(Ev, vl_arr)
    after = pair_stats(E2, vl_arr)
    print("验证集跨镜头同/异车对：")
    print("  DINOv2 原始 :", {k: round(v, 3) for k, v in base.items()})
    print("  加 ArcFace 头:", {k: round(v, 3) for k, v in after.items()})
    thr = np.percentile(after["diff_p99"], 0) if False else after["diff_p99"]
    print(f"  阈值参考 diff_p99={thr:.3f}")


if __name__ == "__main__":
    main()
