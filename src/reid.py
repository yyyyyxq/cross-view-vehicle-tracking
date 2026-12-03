"""tracklet 外观特征：DINOv2 CLS 向量 + HSV 颜色直方图。

用法: python src/reid.py --scenario S03 [--sample 8]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from common import WEIGHTS, WORK, ensure_dirs, find_dataset_root, scan_cameras

BATCH = 96
DINOV2_DIR = WEIGHTS / "dinov2-base"
THUMB_DIR = WORK / "reid" / "thumbs"


def ensure_dinov2() -> Path:
    """把下载的 dinov2-base-*.json / *.safetensors 组装成 transformers 目录。"""
    if (DINOV2_DIR / "config.json").exists() and (DINOV2_DIR / "model.safetensors").exists():
        return DINOV2_DIR
    DINOV2_DIR.mkdir(parents=True, exist_ok=True)
    for f in WEIGHTS.glob("dinov2-base-*"):
        if f.name == "dinov2-base-model.safetensors":
            shutil.copy(f, DINOV2_DIR / "model.safetensors")
        else:
            shutil.copy(f, DINOV2_DIR / f.name.replace("dinov2-base-", ""))
    if not (DINOV2_DIR / "model.safetensors").exists():
        raise SystemExit("缺 DINOv2 权重：weights/dinov2-base-model.safetensors")
    return DINOV2_DIR


def color_hist(crop: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256]).ravel().astype(np.float32)
    s = float(hist.sum())
    return hist / s if s > 0 else hist


def _pack_frames(frames: list[list[np.ndarray]]) -> np.ndarray:
    """把每条轨迹的帧级特征补零成 (n, k, d)，k = 最大帧数。"""
    if not frames:
        return np.zeros((0, 1, 1), dtype=np.float32)
    k = max(len(f) for f in frames) or 1
    d = next((f[0].shape[0] for f in frames if f), 1)
    out = np.zeros((len(frames), k, d), dtype=np.float32)
    for i, fs in enumerate(frames):
        for j, f in enumerate(fs):
            out[i, j] = f
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S03")
    ap.add_argument("--sample", type=int, default=8, help="每个 tracklet 采样帧数")
    ap.add_argument("--head", default="", help="可选的 ReID 投影头权重（weights/reid_head.pt）")
    ap.add_argument("--out-dir", default="work/reid", help="特征输出目录（相对工作区根）")
    args = ap.parse_args()

    ensure_dirs()
    root = find_dataset_root()
    if root is None:
        raise SystemExit("未找到数据集")
    cams = [c for c in scan_cameras(root) if c["scenario"] == args.scenario]
    out_dir = WORK / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoImageProcessor, Dinov2Model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(str(ensure_dinov2()))
    model = Dinov2Model.from_pretrained(str(ensure_dinov2())).eval().to(device)
    dim = model.config.hidden_size
    head = None
    if args.head:
        from reid_head import Head

        ck = torch.load(args.head, map_location=device)
        head = Head(ck.get("dim", dim), ck.get("proj", 512)).to(device).eval()
        head.load_state_dict(ck["head"])
        dim = ck.get("proj", 512)
        print(f"ReID 头已加载：{args.head} → {dim} 维")
    print(f"DINOv2 on {device}, dim={dim}")

    def embed(crops: list[np.ndarray]) -> np.ndarray:
        rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]
        inputs = proc(images=rgb, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs).last_hidden_state[:, 0]
            if head is not None:
                out = head(out)
        return out.float().cpu().numpy()

    for c in cams:
        tp = WORK / "tracks" / f"{c['split']}_{c['scenario']}_{c['cam']}.parquet"
        npz = out_dir / f"{c['split']}_{c['scenario']}_{c['cam']}.npz"
        mp = npz.with_suffix(".parquet")
        if not tp.exists() or npz.exists():
            continue
        df = pd.read_parquet(tp)
        if df.empty:
            continue

        targets: dict[int, dict[int, pd.Series]] = {}
        for tid, g in df.groupby("tid"):
            g = g.sort_values("frame").reset_index(drop=True)
            if len(g) < 5:  # 过短的碎片轨迹不进关联（会车遮挡时常见）
                continue
            sel = g.iloc[np.linspace(0, len(g) - 1, min(args.sample, len(g))).astype(int)]
            targets[int(tid)] = {int(r.frame): r for _, r in sel.iterrows()}
        tids = sorted(targets)
        row_of = {tid: i for i, tid in enumerate(tids)}
        best: dict[int, tuple[float, np.ndarray]] = {}

        emb_sum = np.zeros((len(tids), dim), dtype=np.float64)
        emb_cnt = np.zeros(len(tids), dtype=np.int64)
        emb_frames: list[list[np.ndarray]] = [[] for _ in range(len(tids))]
        col_sum = np.zeros((len(tids), 1024), dtype=np.float64)

        buf_crops: list[np.ndarray] = []
        buf_rows: list[int] = []

        def flush() -> None:
            nonlocal buf_crops, buf_rows
            if not buf_crops:
                return
            feats = embed(buf_crops)
            feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
            for feat, r in zip(feats, buf_rows):
                emb_sum[r] += feat
                emb_cnt[r] += 1
                if len(emb_frames[r]) < 12:  # 每 tracklet 留若干帧级特征，关联时取帧对最大相似度
                    emb_frames[r].append(feat.copy())
            buf_crops, buf_rows = [], []

        cap = cv2.VideoCapture(str(c["video"]))
        need = sorted({f for per_cam in targets.values() for f in per_cam})
        cur = -1
        missing = 0
        for fr in need:
            # 顺序推进，避免逐帧 seek（1080p 上 seek 是主要瓶颈）
            while cur < fr - 1:
                if not cap.grab():
                    break
                cur += 1
            ok, img = cap.read()
            cur = fr
            if not ok:
                missing += 1
                continue
            h, w = img.shape[:2]
            for tid, per_cam in targets.items():
                r = per_cam.get(fr)
                if r is None:
                    continue
                x1, y1, x2, y2 = (int(max(0, r.x1 - 4)), int(max(0, r.y1 - 4)), int(min(w, r.x2 + 4)), int(min(h, r.y2 + 4)))
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                crop = img[y1:y2, x1:x2]
                area = float((x2 - x1) * (y2 - y1))
                # 缩略图优先选完整入画（不贴边）且面积大的那一帧
                clipped = (r.x1 - 4 <= 1) or (r.y1 - 4 <= 1) or (r.x2 + 4 >= w - 1) or (r.y2 + 4 >= h - 1)
                score = area * (0.55 if clipped else 1.0)
                if score > best.get(tid, (0.0, None))[0]:
                    best[tid] = (score, crop.copy())  # 留一张最清楚的当"选目标"缩略图
                col_sum[row_of[tid]] += color_hist(crop)
                if emb_cnt[row_of[tid]] < args.sample * 2:
                    buf_crops.append(cv2.resize(crop, (128, 256)))
                    buf_rows.append(row_of[tid])
                if len(buf_crops) >= BATCH:
                    flush()
        flush()
        cap.release()

        emb = (emb_sum / np.maximum(emb_cnt, 1)[:, None]).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
        color = (col_sum / np.maximum(col_sum.sum(axis=1, keepdims=True), 1e-9)).astype(np.float32)

        meta = []
        THUMB_DIR.mkdir(parents=True, exist_ok=True)
        thumbs: dict[int, str] = {}
        for tid in tids:
            item = best.get(tid)
            if item is None or item[1] is None:
                thumbs[tid] = ""
                continue
            p = THUMB_DIR / f"{c['split']}_{c['scenario']}_{c['cam']}_tid{tid}.jpg"
            ok_enc, buf = cv2.imencode(".jpg", item[1])  # 中文路径下 cv2.imwrite 会静默失败
            if ok_enc:
                p.write_bytes(buf.tobytes())
            thumbs[tid] = str(p) if ok_enc else ""
        for tid in tids:
            g = df[df["tid"] == tid].sort_values("frame")
            meta.append({
                "cam": c["cam"], "scenario": c["scenario"], "split": c["split"], "tid": tid,
                "t0": float(g["time"].iloc[0]), "t1": float(g["time"].iloc[-1]),
                "frame0": int(g["frame"].iloc[0]), "frame1": int(g["frame"].iloc[-1]),
                "n": int(len(g)), "cls": int(g["cls"].mode().iloc[0]),
                "wx0": g["wx"].iloc[0], "wy0": g["wy"].iloc[0],
                "wx1": g["wx"].iloc[-1], "wy1": g["wy"].iloc[-1],
                "n_emb": int(emb_cnt[row_of[tid]]),
                "thumb": thumbs.get(tid, ""),
            })
        np.savez(npz, emb=emb, color=color, tid=np.asarray(tids, dtype=np.int64),
                 emb_frames=_pack_frames(emb_frames))
        pd.DataFrame(meta).to_parquet(mp, index=False)
        print(f"{c['scenario']}/{c['cam']}: {len(tids)} tracklets, missing_frames={missing}")


if __name__ == "__main__":
    main()
