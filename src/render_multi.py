"""多视角连续跟踪 demo 视频：5 路相机同屏 + 路口拓扑 + 绿框/红框。

布局 1920x1080：
  上 720：3x2 画面（每格 640x360），前 5 格是相机，第 6 格是图例/时间
  下 360：左 960 路口拓扑（相机节点、已走路段、目标移动点），右 960 信息面板

框：绿框 = 该画面里检测到的所有车辆；红框（加粗）= 选中的目标车。

用法:
  python src/render_multi.py --scenario S01 --gid 350 --t0 150 --t1 187
输出: work/demo/{scen}/demo_multi_gid{gid}.mp4
"""
from __future__ import annotations

import argparse
import math

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from common import WORK, ensure_dirs, find_dataset_root, load_timestamps, scan_cameras
from render import to_h264

W, H = 1920, 1080
TILE_W, TILE_H = 640, 360
FPS_OUT = 10
GREEN = (80, 220, 80)
RED = (60, 60, 235)
ORANGE = (70, 150, 240)
GRAY = (150, 150, 150)
DARK = (30, 30, 34)
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
_FONTS: dict[int, ImageFont.FreeTypeFont] = {}


def font(size: int):
    if size not in _FONTS:
        _FONTS[size] = ImageFont.truetype(FONT_PATH, size)
    return _FONTS[size]


def put_texts(bgr: np.ndarray, items: list[tuple[str, tuple[int, int], int, tuple[int, int, int]]]) -> np.ndarray:
    """items: (文本, (x,y), 字号, BGR 颜色)。"""
    if not items:
        return bgr
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for text, xy, size, color in items:
        d.text(xy, text, font=font(size), fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def load_camera_data(root, scen):
    ts = load_timestamps(root)
    cams = []
    for c in scan_cameras(root):
        if c["scenario"] != scen:
            continue
        tp = WORK / "tracks" / f"{c['split']}_{scen}_{c['cam']}.parquet"
        if not tp.exists():
            continue
        df = pd.read_parquet(tp)
        per_frame: dict[int, list] = {}
        for r in df.itertuples():
            per_frame.setdefault(int(r.frame), []).append((int(r.tid), (r.x1, r.y1, r.x2, r.y2)))
        cap = cv2.VideoCapture(str(c["video"]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        cap.release()
        cams.append({"cam": str(c["cam"]), "video": str(c["video"]), "fps": fps, "frames": per_frame,
                     "t0": float(ts.get((scen, str(c["cam"])), 0.0))})
    return cams


def make_tile(frame, boxes, target_tid, label, t, last: dict | None = None):
    """last: {"tid","box","t"}，用于跟踪器换 ID 时靠 IoU 续上红框。"""
    img = frame.copy()
    cur_tid = target_tid
    cur_box = None
    for tid, (x1, y1, x2, y2) in boxes:
        if tid == target_tid:
            cur_box = (x1, y1, x2, y2)
    if cur_box is None and last is not None:
        lb = last.get("box")
        if lb is not None and t - last["t"] <= 4.0:
            best, best_iou = None, 0.12
            for tid, (x1, y1, x2, y2) in boxes:
                ix1, iy1 = max(x1, lb[0]), max(y1, lb[1])
                ix2, iy2 = min(x2, lb[2]), min(y2, lb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0:
                    continue
                ua = (x2 - x1) * (y2 - y1) + (lb[2] - lb[0]) * (lb[3] - lb[1]) - inter
                iou = inter / max(ua, 1e-6)
                if iou > best_iou:
                    best, best_iou, best_box = tid, iou, (x1, y1, x2, y2)
            if best is not None:
                cur_tid, cur_box = best, best_box
    if last is not None and cur_box is not None:
        last["box"], last["t"] = cur_box, t
    for tid, (x1, y1, x2, y2) in boxes:
        if tid == cur_tid:
            continue
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), GREEN, 2)
    if cur_box is not None:
        x1, y1, x2, y2 = cur_box
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), RED, 4)
    img = cv2.resize(img, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
    return put_texts(img, [(f"{label}   t={t:6.1f}s", (10, 8), 20, (245, 245, 245))])


def node_positions(cams):
    n = len(cams)
    cx, cy, r = 480, 178, 112
    pos = {}
    for i, c in enumerate(cams):
        ang = -math.pi / 2 + 2 * math.pi * i / n
        pos[c["cam"]] = (int(cx + r * math.cos(ang)), int(cy + r * math.sin(ang)))
    return pos


def draw_map_panel(cams, pos, visits, t, gid):
    panel = np.full((360, 960, 3), DARK, dtype=np.uint8)
    cv2.line(panel, (480, 46), (480, 330), (62, 62, 66), 26)
    cv2.line(panel, (340, 178), (620, 178), (62, 62, 66), 26)
    for a, b in zip(visits, visits[1:]):
        if a["t0"] <= t:
            cv2.line(panel, pos[a["cam"]], pos[b["cam"]], ORANGE, 3)
    for c in cams:
        p = pos[c["cam"]]
        active = any(v["cam"] == c["cam"] and v["t0"] <= t <= v["t1"] for v in visits)
        visited = any(v["cam"] == c["cam"] and v["t0"] <= t for v in visits)
        color = RED if active else (ORANGE if visited else (110, 110, 116))
        cv2.circle(panel, p, 14 if active else 10, color, -1)
    dot = None
    for i, v in enumerate(visits):
        if v["t0"] <= t <= v["t1"]:
            dot = pos[v["cam"]]
        elif i + 1 < len(visits) and v["t1"] < t < visits[i + 1]["t0"]:
            a, b = pos[v["cam"]], pos[visits[i + 1]["cam"]]
            k = (t - v["t1"]) / max(visits[i + 1]["t0"] - v["t1"], 1e-3)
            dot = (int(a[0] + (b[0] - a[0]) * k), int(a[1] + (b[1] - a[1]) * k))
    if dot:
        cv2.circle(panel, dot, 16, (210, 210, 255), 2)
        cv2.circle(panel, dot, 8, RED, -1)
    return put_texts(panel, [
        ("路口拓扑 / 目标轨迹", (14, 8), 22, GRAY),
        (f"目标 gid {gid}", (14, 322), 20, GRAY),
    ] + [(c["cam"], (pos[c["cam"]][0] - 18, pos[c["cam"]][1] + 16), 18, (205, 205, 210)) for c in cams])


def draw_info_panel(visits, t, gid):
    panel = np.full((360, 960, 3), DARK, dtype=np.uint8)
    y = 178
    for v in visits:
        done = t >= v["t0"]
        active = v["t0"] <= t <= v["t1"]
        color = RED if active else (ORANGE if done else (115, 115, 120))
        cv2.circle(panel, (30, y - 7), 7, color, -1)
        y += 44
    items = [
        ("跨视角连续跟踪", (20, 10), 32, (240, 240, 240)),
        (f"目标 gid {gid}   t = {t:6.1f}s", (20, 56), 20, GRAY),
        ("绿框 = 检测到的车辆     红框 = 选中的目标车", (20, 88), 18, GREEN),
    ]
    yy = 178
    for v in visits:
        items.append((f"{v['cam']}    {v['t0']:6.1f}s - {v['t1']:6.1f}s", (48, yy - 18), 20,
                      (230, 230, 230) if t >= v["t0"] else (135, 135, 140)))
        yy += 44
    if visits:
        a, b = visits[0]["t0"], visits[-1]["t1"]
        k = 0.0 if b <= a else min(max((t - a) / (b - a), 0.0), 1.0)
        cv2.rectangle(panel, (24, 326), (936, 334), (60, 60, 64), -1)
        cv2.rectangle(panel, (24, 326), (24 + int(912 * k), 334), RED, -1)
    return put_texts(panel, items)


def legend_tile(t, gid):
    tile = np.full((TILE_H, TILE_W, 3), DARK, dtype=np.uint8)
    cv2.rectangle(tile, (18, 76), (78, 116), GREEN, 2)
    cv2.rectangle(tile, (18, 136), (78, 176), RED, 4)
    return put_texts(tile, [
        ("5 路相机同步", (16, 16), 30, (238, 238, 238)),
        ("检测到的车辆", (92, 86), 22, (225, 225, 225)),
        ("选中的目标车", (92, 146), 22, (225, 225, 225)),
        ("同一辆车跨相机连续跟踪", (16, 216), 22, GRAY),
        (f"t = {t:6.1f}s", (16, 262), 26, (225, 225, 225)),
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S01")
    ap.add_argument("--gid", type=int, required=True)
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--lead", type=float, default=3.0)
    ap.add_argument("--tail", type=float, default=4.0)
    args = ap.parse_args()

    ensure_dirs()
    root = find_dataset_root()
    df = pd.read_parquet(WORK / "assoc" / f"{args.scenario}_tracklets.parquet")
    rows = df[df["gid"] == args.gid].sort_values("t0")
    if rows.empty:
        raise SystemExit(f"没有 gid {args.gid}")
    visits = [{"cam": str(r.cam), "tid": int(r.tid), "t0": float(r.t0), "t1": float(r.t1)} for r in rows.itertuples()]
    target_map = {v["cam"]: v["tid"] for v in visits}

    cams = load_camera_data(root, args.scenario)
    order = [v["cam"] for v in visits]
    cams.sort(key=lambda c: (order.index(c["cam"]) if c["cam"] in order else 99, c["cam"]))
    pos = node_positions(cams)

    t0 = args.t0 if args.t0 is not None else visits[0]["t0"] - args.lead
    t1 = args.t1 if args.t1 is not None else visits[-1]["t1"] + args.tail
    n_out = max(2, int((t1 - t0) * FPS_OUT))

    caps = {c["cam"]: cv2.VideoCapture(c["video"]) for c in cams}
    next_frame = {c["cam"]: 0 for c in cams}
    out_dir = WORK / "demo" / args.scenario
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"demo_multi_gid{args.gid}.mp4"
    tmp = out_dir / "_tmp_multi.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS_OUT, (W, H))
    last_states = {c["cam"]: {"box": None, "t": -1e9} for c in cams}

    for i in range(n_out):
        t = t0 + i / FPS_OUT
        canvas = np.full((H, W, 3), DARK, dtype=np.uint8)
        for idx, c in enumerate(cams[:5]):
            cap = caps[c["cam"]]
            want = int(round((t - c["t0"]) * c["fps"]))  # 相机各有起始偏移
            if want < 0:
                canvas[(idx // 3) * TILE_H:(idx // 3 + 1) * TILE_H,
                       (idx % 3) * TILE_W:(idx % 3 + 1) * TILE_W] = np.full((TILE_H, TILE_W, 3), 20, dtype=np.uint8)
                continue
            while next_frame[c["cam"]] < want:
                if not cap.grab():
                    break
                next_frame[c["cam"]] += 1
            ok, frame = cap.read()
            if ok and frame is not None:
                next_frame[c["cam"]] += 1
                vidx = next_frame[c["cam"]] - 1
                boxes = c["frames"].get(vidx, []) or c["frames"].get(vidx - 1, []) or c["frames"].get(vidx + 1, [])
                tcur = vidx / c["fps"] + c["t0"]
            else:
                frame = np.full((TILE_H, TILE_W, 3), 25, dtype=np.uint8)
                boxes, tcur = [], t
            tile = make_tile(frame, boxes, target_map.get(c["cam"], -1), c["cam"], tcur, last_states.get(c["cam"]))
            r, col = divmod(idx, 3)
            canvas[r * TILE_H:(r + 1) * TILE_H, col * TILE_W:(col + 1) * TILE_W] = tile

        legend_slot = len(cams) if len(cams) < 5 else 5
        lr, lc = divmod(legend_slot, 3)
        canvas[lr * TILE_H:(lr + 1) * TILE_H, lc * TILE_W:(lc + 1) * TILE_W] = legend_tile(t, args.gid)
        canvas[720:1080, 0:960] = draw_map_panel(cams, pos, visits, t, args.gid)
        canvas[720:1080, 960:1920] = draw_info_panel(visits, t, args.gid)

        vw.write(canvas)
        if i % 60 == 0:
            print(f"  frame {i}/{n_out} t={t:.1f}")

    vw.release()
    for cap in caps.values():
        cap.release()
    to_h264(tmp, dst)
    tmp.unlink(missing_ok=True)
    print(f"写好 {dst}  ({n_out} 帧, {n_out / FPS_OUT:.1f}s)")


if __name__ == "__main__":
    main()
