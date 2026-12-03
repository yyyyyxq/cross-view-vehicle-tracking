"""按需验证：先选车 -> 预测下一个路口 -> 只在该路口的时间窗内做检测 + ReID 确认。

不做全量预处理：源机位的 tracklet 已经算好（只算你关注的那台相机），
目标路口只在预测的到达时间窗内解码视频，YOLO 检测 + DINOv2 外观比对，
不跑全量跟踪、不碰其它相机。

用法:
  python src/on_demand.py --scenario S01 --cam c002 --tid 12 --margin 40
"""
from __future__ import annotations

import argparse
import json
import math
import time

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, Dinov2Model
from ultralytics import YOLO

from common import WEIGHTS, WORK, ensure_dirs, find_dataset_root, load_timestamps, scan_cameras
from reid import color_hist, ensure_dinov2

VEHICLE_CLASSES = [2, 3, 5, 7]
CHUNK = 24


def dir_bin(row: pd.Series) -> int:
    dx = float(row["wx1"] - row["wx0"])
    dy = float(row["wy1"] - row["wy0"])
    if not (np.isfinite(dx) and np.isfinite(dy)) or (abs(dx) < 1e-6 and abs(dy) < 1e-6):
        return -1
    return int(((math.atan2(dy, dx) + math.pi) / (2 * math.pi) * 8) % 8)


def load_transitions(scen: str):
    meta = pd.read_parquet(WORK / "assoc" / f"{scen}_tracklets.parquet")
    chains = json.loads((WORK / "assoc" / f"{scen}_chains.json").read_text(encoding="utf-8"))["chains"]
    trans: dict[tuple[str, int], list[tuple[str, float]]] = {}
    for ch in chains:
        for a, b in zip(ch, ch[1:]):
            ra, rb = meta.iloc[a], meta.iloc[b]
            trans.setdefault((str(ra["cam"]), dir_bin(ra)), []).append((str(rb["cam"]), float(rb["t0"] - ra["t1"])))
    return meta, trans


def predict_next(trans, cam: str, db: int, topk: int = 3):
    rows = list(trans.get((cam, db)) or [])
    if not rows:
        for (a, _), v in trans.items():
            if a == cam:
                rows.extend(v)
    if not rows:
        return [], "no-history"
    agg: dict[str, list[float]] = {}
    for b, g in rows:
        agg.setdefault(b, []).append(g)
    out = [(b, len(v) / len(rows), float(np.median(v))) for b, v in agg.items()]
    out.sort(key=lambda x: -x[1])
    return out[:topk], "history"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S01")
    ap.add_argument("--cam", required=True)
    ap.add_argument("--tid", type=int, required=True)
    ap.add_argument("--margin", type=float, default=40.0, help="预测 ETA 前后各留多少秒")
    ap.add_argument("--step", type=int, default=3, help="目标相机解码步长（帧）")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    ensure_dirs()
    t_start = time.time()
    meta, trans = load_transitions(args.scenario)
    src_df = meta[(meta["cam"] == args.cam) & (meta["tid"] == args.tid)]
    if src_df.empty:
        raise SystemExit(f"{args.scenario}/{args.cam}/tid{args.tid} 不在关联结果里")
    src = src_df.iloc[0]
    db = dir_bin(src)
    preds, src_kind = predict_next(trans, args.cam, db, args.topk)
    if not preds:
        raise SystemExit("没有可用的转移统计")
    next_cam, prob, eta = preds[0]
    print(f"源: {args.cam}/tid{args.tid}  t={src['t0']:.1f}..{src['t1']:.1f}s  dir={db}  ({src_kind})")
    print(f"预测下一路口: {next_cam}  p={prob:.2f}  ETA={eta:.1f}s  top{len(preds)}: "
          + ", ".join(f"{c}:{p:.2f}/{e:.0f}s" for c, p, e in preds))

    root = find_dataset_root()
    ts = load_timestamps(root)
    cams = {c["cam"]: c for c in scan_cameras(root) if c["scenario"] == args.scenario}
    if next_cam not in cams:
        raise SystemExit(f"预测的 {next_cam} 在 {args.scenario} 里找不到相机目录")
    tgt = cams[next_cam]

    cap = cv2.VideoCapture(str(tgt["video"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    t0 = ts.get((args.scenario, next_cam), 0.0)
    t_lo = max(t0, src["t1"] + max(0.0, eta - args.margin))
    t_hi = src["t1"] + eta + args.margin
    f_lo = max(0, int(round((t_lo - t0) * fps)))
    f_hi = min(n_total - 1, int(round((t_hi - t0) * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_lo)
    print(f"目标相机 {next_cam}: 只处理 t={t_lo:.1f}..{t_hi:.1f}s  ({f_hi - f_lo + 1} 帧 / 全片 {n_total} 帧)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    yolo = YOLO(str(WEIGHTS / "yolo11m.pt"))
    dino_path = str(ensure_dinov2())
    proc = AutoImageProcessor.from_pretrained(dino_path)
    dino = Dinov2Model.from_pretrained(dino_path).eval().to(device)

    head = None
    head_path = WEIGHTS / "reid_head.pt"
    if head_path.exists():
        from reid_head import Head

        ck = torch.load(str(head_path), map_location=device)
        head = Head(ck.get("dim", 768), ck.get("proj", 512)).to(device).eval()
        head.load_state_dict(ck["head"])

    npz = WORK / "reid_head" / f"{src['split']}_{args.scenario}_{args.cam}.npz"
    if not npz.exists():
        npz = WORK / "reid" / f"{src['split']}_{args.scenario}_{args.cam}.npz"
    z = np.load(npz)
    idx = int(np.where(z["tid"] == args.tid)[0][0])
    e_src = z["emb"][idx][None, :].astype(np.float32)
    c_src = z["color"][idx].astype(np.float32)
    f_src = None
    if "emb_frames" in z.files:
        f_src = np.asarray(z["emb_frames"][idx], dtype=np.float32)
        f_src = f_src[np.linalg.norm(f_src, axis=1) > 1e-6]  # 去掉补零帧
        if len(f_src):
            f_src /= np.linalg.norm(f_src, axis=1, keepdims=True)
        else:
            f_src = None

    cands: list[dict] = []
    buf_imgs, buf_times = [], []
    processed = 0

    def flush() -> None:
        nonlocal cands
        if not buf_imgs:
            return
        res = yolo.predict(source=buf_imgs, imgsz=960, conf=0.25, classes=VEHICLE_CLASSES, verbose=False)
        crops, metas = [], []
        for t, img, rr in zip(buf_times, buf_imgs, res):
            b = rr.boxes
            if b is None or len(b) == 0:
                continue
            for k in range(len(b)):
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[k].cpu())
                w, h = x2 - x1, y2 - y1
                if w < 16 or h < 16:
                    continue
                crop = img[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
                if crop.size == 0:
                    continue
                crops.append(cv2.resize(crop, (128, 256)))
                metas.append({"time": t, "box": [x1, y1, x2, y2], "img": img, "crop": crop})
        if crops:
            rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]
            inputs = proc(images=rgb, return_tensors="pt").to(device)
            with torch.no_grad():
                emb = dino(**inputs).last_hidden_state[:, 0]
                if head is not None:
                    emb = head(emb)
            emb = emb.float().cpu().numpy()
            emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
            if f_src is not None:
                sims = (f_src @ emb.T).max(axis=0)  # 帧对最大相似度
            else:
                sims = (e_src @ emb.T)[0]
            for m, s in zip(metas, sims):
                col = float(np.minimum(c_src, color_hist(m["crop"])).sum())
                cands.append({"time": m["time"], "app": float(s), "color": col,
                              "score": 0.65 * float(s) + 0.35 * col, "bbox": m["box"]})
        buf_imgs.clear()
        buf_times.clear()

    f = f_lo
    while f <= f_hi:
        ok, img = cap.read()
        if not ok:
            break
        if (f - f_lo) % args.step == 0:
            buf_imgs.append(img)
            buf_times.append(t0 + f / fps)
            processed += 1
            if len(buf_imgs) >= CHUNK:
                flush()
        f += 1
    flush()
    cap.release()

    wall = round(time.time() - t_start, 1)
    out_dir = WORK / "on_demand"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not cands:
        print(f"窗口内没检测到车辆（处理 {processed} 帧，耗时 {wall}s）")
        return
    cands.sort(key=lambda x: -x["score"])
    best = cands[0]
    print(f"匹配: t={best['time']:.1f}s  score={best['score']:.3f}  app={best['app']:.3f}  color={best['color']:.3f}")
    for c in cands[1:6]:
        print(f"  备选 t={c['time']:.1f}s score={c['score']:.3f}")

    res = {
        "scenario": args.scenario,
        "source": {"cam": args.cam, "tid": args.tid, "t0": float(src["t0"]), "t1": float(src["t1"]), "dir": db},
        "prediction": {"cam": next_cam, "prob": float(prob), "eta": float(eta), "top": preds, "prior": src_kind},
        "match": {"time": float(best["time"]), "score": float(best["score"]),
                  "app": float(best["app"]), "color": float(best["color"]),
                  "bbox": [float(v) for v in best["bbox"]]},
        "cost": {"decoded_frames": processed, "camera_total_frames": n_total, "wall_seconds": wall},
        "device": device,
    }
    (out_dir / f"{args.scenario}_{args.cam}_tid{args.tid}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    cap = cv2.VideoCapture(str(tgt["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((best["time"] - t0) * fps)))
    ok, img = cap.read()
    cap.release()
    if ok:
        x1, y1, x2, y2 = [int(v) for v in best["bbox"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 230, 0), 3)
        cv2.putText(img, f"MATCH {next_cam} t={best['time']:.1f}s score={best['score']:.2f}",
                    (max(4, x1), max(30, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 230, 0), 2, cv2.LINE_AA)
        ok_enc, buf = cv2.imencode(".jpg", img)
        if ok_enc:
            p = out_dir / f"{args.scenario}_{args.cam}_tid{args.tid}_match.jpg"
            p.write_bytes(buf.tobytes())
            print("命中截图:", p)
    print(f"处理 {processed}/{n_total} 帧，耗时 {wall}s，结果 {out_dir / f'{args.scenario}_{args.cam}_tid{args.tid}.json'}")


if __name__ == "__main__":
    main()
