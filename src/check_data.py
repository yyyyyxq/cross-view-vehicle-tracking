"""数据体检：确认解压结构、标定、时间戳、视频信息。"""
from __future__ import annotations

import cv2

from common import find_dataset_root, load_homography, load_timestamps, scan_cameras


def main() -> None:
    root = find_dataset_root()
    if root is None:
        print("未找到数据集（data/ 下需有 list_cam.txt）")
        return
    print("dataset root:", root)
    cams = scan_cameras(root)
    print("cameras:", len(cams))
    ts = load_timestamps(root)
    print("timestamp entries:", len(ts))
    for c in cams[:3]:
        cap = cv2.VideoCapture(str(c["video"]))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        H = load_homography(c["calib"])
        print(f"{c['split']}/{c['scenario']}/{c['cam']}: {w}x{h} fps={fps:.1f} frames={n} duration={n / max(fps, 1):.1f}s "
              f"t0={ts.get((c['scenario'], c['cam']))} homography={'ok' if H is not None else 'missing'}")


if __name__ == "__main__":
    main()
