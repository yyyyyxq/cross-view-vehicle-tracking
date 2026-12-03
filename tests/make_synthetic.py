"""造一份假 CityFlow 数据，用来端到端验证管线（不需要真数据集）。

做法：从 ultralytics 自带的 bus.jpg 里裁公交车当 sprite（第二辆做色相旋转区分），
按世界坐标在 3 台虚拟相机的画面里按时序出现；标定文件给出图像->地面世界的单应变换。

用法: python tests/make_synthetic.py [--vehicles 2]
输出: data/synthetic/{train/S01/c00X/vdo.avi, calibration.txt}, cam_timestamp/, list_cam.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic"
IMG_W, IMG_H = 960, 540
PPM = IMG_W / 100.0
FPS = 10
DURATION = 33.0
N_FRAMES = int(FPS * DURATION)
GROUND_Y = IMG_H - 40
CAMS = [("c001", (60.0, 0.0)), ("c002", (300.0, 0.0)), ("c003", (540.0, 0.0))]
SPRITE_H = 110


def homography(cam_x: float, cam_y: float) -> np.ndarray:
    """图像像素 -> 地面世界坐标(m)。世界 y 越大表示离相机越远（图像中越靠上）。"""
    return np.array([
        [1.0 / PPM, 0.0, -IMG_W / 2.0 / PPM + cam_x],
        [0.0, -1.0 / PPM, GROUND_Y / PPM + cam_y],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def load_sprite() -> np.ndarray:
    import ultralytics
    from ultralytics import YOLO

    bus_jpg = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    model = YOLO(str(ROOT / "weights" / "yolo11m.pt"))
    r = model.predict(str(bus_jpg), classes=[5], conf=0.3, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        raise SystemExit("bus.jpg 里没检测到公交车")
    x1, y1, x2, y2 = (int(v) for v in r.boxes.xyxy.cpu().numpy()[0])
    img = cv2.imread(str(bus_jpg))
    crop = img[max(0, y1 - 4):min(img.shape[0], y2 + 4), max(0, x1 - 4):min(img.shape[1], x2 + 4)]
    h = SPRITE_H
    return cv2.resize(crop, (int(crop.shape[1] * h / crop.shape[0]), h))


def hue_rotate(sprite: np.ndarray, deg: int = 90) -> np.ndarray:
    hsv = cv2.cvtColor(sprite, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(np.int16) + deg) % 180
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def route_position(route, speed, t, t_offset=0.0):
    (x0, y0), (x1, y1) = route
    length = float(np.hypot(x1 - x0, y1 - y0))
    d = speed * (t - t_offset)
    if d < 0 or d > length:
        return None
    k = d / length
    return x0 + (x1 - x0) * k, y0 + (y1 - y0) * k


def world_to_img(cam_xy, wx, wy):
    Hi = np.linalg.inv(homography(*cam_xy))
    v = Hi @ np.array([wx, wy, 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def draw_frame(cam_xy, vehicles, t: float) -> np.ndarray:
    frame = np.full((IMG_H, IMG_W, 3), 70, np.uint8)
    cv2.rectangle(frame, (0, GROUND_Y - 90), (IMG_W, IMG_H), (95, 95, 95), -1)
    for x in range(0, IMG_W, 120):
        cv2.line(frame, (x, GROUND_Y + 25), (x + 60, GROUND_Y + 25), (200, 200, 200), 3)
    for sprite, route, speed, t_off in vehicles:
        p = route_position(route, speed, t, t_off)
        if p is None:
            continue
        u, v = world_to_img(cam_xy, *p)
        h, w = sprite.shape[:2]
        x0, y0 = int(u - w / 2), int(v - h)
        if x0 >= 0 and x0 + w <= IMG_W and y0 >= 0 and y0 + h <= IMG_H:
            frame[y0:y0 + h, x0:x0 + w] = sprite
    cv2.putText(frame, f"t={t:.2f}s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicles", type=int, default=2)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "cam_timestamp").mkdir(parents=True, exist_ok=True)
    (out / "cam_loc").mkdir(parents=True, exist_ok=True)
    (out / "list_cam.txt").write_text("\n".join(f"S01 {c}" for c, _ in CAMS) + "\n", encoding="utf-8")
    (out / "cam_timestamp" / "S01.txt").write_text("\n".join(f"{c} 0.0" for c, _ in CAMS) + "\n", encoding="utf-8")

    bus = load_sprite()
    vehicles = [(((-20.0, 0.0), (620.0, 0.0)), 20.0, 0.0, bus)]
    if args.vehicles >= 2:
        vehicles.append((((620.0, 14.0), (-20.0, 14.0)), 18.0, 0.0, hue_rotate(bus, 90)))
    # (route, speed, t_offset, sprite)
    vlist = [(s, r, sp, to) for r, sp, to, s in vehicles]

    for cam, cam_xy in CAMS:
        cam_dir = out / "train" / "S01" / cam
        cam_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(cam_dir / "calibration.txt", homography(*cam_xy), fmt="%.10f")
        writer = cv2.VideoWriter(str(cam_dir / "vdo.avi"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (IMG_W, IMG_H))
        for i in range(N_FRAMES):
            writer.write(draw_frame(cam_xy, vlist, i / FPS))
        writer.release()
        print("written", cam_dir / "vdo.avi")


if __name__ == "__main__":
    main()
