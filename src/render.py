"""demo 视频：原视频里把目标框出来（不放大裁剪）+ 相机拓扑动画。

用法: python src/render.py --scenario S01 --gid 12
"""
from __future__ import annotations

import argparse
import json
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

from common import WORK, ensure_dirs, find_dataset_root, scan_cameras

SIZE = (960, 540)


def to_h264(src, dst) -> None:
    """浏览器只认 H.264；cv2 写出来的是 mp4v，转一遍并加 faststart。"""
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)],
        check=True,
    )


def load_visits(scen: str, gid: int):
    meta = pd.read_parquet(WORK / "assoc" / f"{scen}_tracklets.parquet")
    chains = json.loads((WORK / "assoc" / f"{scen}_chains.json").read_text(encoding="utf-8"))["chains"]
    return meta, chains[gid]


def draw_box(frame: np.ndarray, box, label: str, color=(0, 230, 0), thick: int = 3) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
    ty = max(24, y1 - 10)
    cv2.putText(frame, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return frame


def full_video(meta, visits, scen: str, gid: int, dst) -> None:
    """原视频全画面，把目标用绿框标出来；开头先定格标一次目标。"""
    root = find_dataset_root()
    vmap = {c["cam"]: c["video"] for c in scan_cameras(root) if c["scenario"] == scen}
    writer = None
    first_drawn = False

    def emit(frame_bgr: np.ndarray) -> None:
        nonlocal writer, first_drawn
        f = cv2.resize(frame_bgr, SIZE)
        if writer is None:
            writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 15, SIZE)
        writer.write(f)
        first_drawn = True

    for k, idx in enumerate(visits):
        row = meta.iloc[idx]
        cam = str(row["cam"])
        if cam not in vmap:
            continue
        tp = WORK / "tracks" / f"{meta['split'].iloc[idx]}_{scen}_{cam}.parquet"
        if not tp.exists():
            continue
        tracks = pd.read_parquet(tp)
        frames = tracks[tracks["tid"] == row["tid"]].sort_values("frame")
        if frames.empty:
            continue
        cap = cv2.VideoCapture(str(vmap[cam]))
        # 第一个路口先定格 12 帧，标明"用户选的是这辆车"
        if not first_drawn:
            r0 = frames.iloc[0]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r0["frame"]))
            ok0, img0 = cap.read()
            if ok0:
                for _ in range(12):
                    f = img0.copy()
                    draw_box(f, (r0["x1"], r0["y1"], r0["x2"], r0["y2"]),
                             f"TARGET gid {gid}  {cam}  t={r0['time']:.1f}s", thick=4)
                    emit(f)
        for _, r in frames.iloc[::2].iterrows():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r["frame"]))
            ok, img = cap.read()
            if not ok:
                continue
            f = img.copy()
            draw_box(f, (r["x1"], r["y1"], r["x2"], r["y2"]),
                     f"{cam}  t={r['time']:.1f}s  gid {gid}", thick=3)
            cv2.putText(f, f"#{k + 1}/{len(visits)}", (max(6, SIZE[0] - 120), 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 230, 0), 2, cv2.LINE_AA)
            emit(f)
        cap.release()
    if writer is not None:
        writer.release()


def graph_video(meta, visits, scen: str, gid: int, dst, size=(900, 640)) -> None:
    idx = json.loads((WORK / "demo" / scen / "index.json").read_text(encoding="utf-8"))
    nodes = {c: p for c, p in idx["cameras"] if p is not None}
    cam_seq = [str(meta["cam"].iloc[i]) for i in visits]
    cam_seq = [c for c in cam_seq if c in nodes]
    if len(cam_seq) < 2:
        return
    pts = np.array(list(nodes.values()))
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1.0)

    def to_px(p):
        x = (p[0] - lo[0]) / span[0] * (size[0] - 160) + 80
        y = (p[1] - lo[1]) / span[1] * (size[1] - 140) + 70
        return int(x), int(y)

    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), 15, size)
    for k in range(len(cam_seq) - 1):
        a, b = cam_seq[k], cam_seq[k + 1]
        pa, pb = np.array(to_px(nodes[a])), np.array(to_px(nodes[b]))
        for step in range(16):
            frame = np.full((size[1], size[0], 3), 245, np.uint8)
            for cam, p in nodes.items():
                cv2.circle(frame, to_px(p), 9, (180, 180, 180), -1)
                cv2.putText(frame, cam, (to_px(p)[0] - 12, to_px(p)[1] + 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
            for i in range(k):
                cv2.line(frame, to_px(nodes[cam_seq[i]]), to_px(nodes[cam_seq[i + 1]]), (60, 160, 60), 3, cv2.LINE_AA)
            pos = pa + (pb - pa) * (step / 15.0)
            cv2.circle(frame, (int(pos[0]), int(pos[1])), 11, (0, 0, 220), -1)
            cv2.putText(frame, f"gid {gid}", (int(pos[0]) + 14, int(pos[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2, cv2.LINE_AA)
            writer.write(frame)
    writer.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S01")
    ap.add_argument("--gid", type=int, default=12)
    args = ap.parse_args()
    ensure_dirs()
    meta, visits = load_visits(args.scenario, args.gid)
    out = WORK / "demo" / args.scenario
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("track", full_video), ("graph", graph_video)):
        tmp = out / f"_tmp_gid{args.gid:04d}_{name}.mp4"
        dst = out / f"gid{args.gid:04d}_{name}.mp4"
        fn(meta, visits, args.scenario, args.gid, tmp)
        if tmp.exists() and tmp.stat().st_size > 1000:
            to_h264(tmp, dst)
            tmp.unlink(missing_ok=True)
        else:
            tmp.unlink(missing_ok=True)
            print(f"{name}: 没有可写的帧，跳过")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
