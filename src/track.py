"""逐相机 YOLO11 检测 + BoT-SORT 单镜头跟踪，输出轨迹片段 parquet。

用法:
  python src/track.py --scenario S03                # 该场景全部相机
  python src/track.py --scenario S03 --cams c001,c002
"""
from __future__ import annotations

import argparse

import cv2
import pandas as pd
from ultralytics import YOLO

from common import WEIGHTS, WORK, ensure_dirs, find_dataset_root, load_homography, load_timestamps, scan_cameras, to_world

VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck


def select_cams(cams: list[dict], spec: str) -> list[dict]:
    if not spec:
        return cams
    want = {x.strip() for x in spec.split(",") if x.strip()}
    return [c for c in cams if c["cam"] in want or c["scenario"] in want]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S03")
    ap.add_argument("--cams", default="", help="c001,c002 或场景名，留空=全部")
    ap.add_argument("--stride", type=int, default=2, help="跳帧，2 = 按 5fps 处理")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960)
    args = ap.parse_args()

    ensure_dirs()
    root = find_dataset_root()
    if root is None:
        raise SystemExit("未找到数据集：把解压后的 CityFlow 目录放到 data/（需含 list_cam.txt）")

    ts = load_timestamps(root)
    cams = select_cams([c for c in scan_cameras(root) if c["scenario"] == args.scenario], args.cams)
    if not cams:
        raise SystemExit(f"场景 {args.scenario} 下没有相机")

    out_dir = WORK / "tracks"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS / "yolo11m.pt"))

    for c in cams:
        dst = out_dir / f"{c['split']}_{c['scenario']}_{c['cam']}.parquet"
        if dst.exists():
            print(f"skip {dst.name}")
            continue
        cap = cv2.VideoCapture(str(c["video"]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        t0 = ts.get((c["scenario"], c["cam"]), 0.0)
        H = load_homography(c["calib"])

        rows = []
        results = model.track(
            source=str(c["video"]), stream=True, persist=False,
            classes=VEHICLE_CLASSES, conf=args.conf, imgsz=args.imgsz,
            vid_stride=args.stride, tracker="botsort.yaml", verbose=False,
        )
        idx = 0
        for r in results:
            idx += 1
            b = r.boxes
            if b is None or b.id is None or len(b) == 0:
                continue
            ids = b.id.cpu().numpy().astype(int)
            xyxy = b.xyxy.cpu().numpy()
            confs = b.conf.cpu().numpy()
            clss = b.cls.cpu().numpy().astype(int)
            frame = (idx - 1) * args.stride
            t = t0 + frame / fps
            for k in range(len(ids)):
                x1, y1, x2, y2 = (float(v) for v in xyxy[k])
                wpt = to_world(H, (x1 + x2) / 2.0, y2)
                rows.append({
                    "cam": c["cam"], "scenario": c["scenario"], "split": c["split"],
                    "frame": frame, "time": t, "tid": int(ids[k]),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "conf": float(confs[k]), "cls": int(clss[k]),
                    "wx": None if wpt is None else wpt[0],
                    "wy": None if wpt is None else wpt[1],
                })
        df = pd.DataFrame(rows)
        df.to_parquet(dst, index=False)
        print(f"{c['scenario']}/{c['cam']}: {len(df)} boxes, {df['tid'].nunique() if len(df) else 0} tracks, fps={fps:.1f}, frames={n_frames}")


if __name__ == "__main__":
    main()
