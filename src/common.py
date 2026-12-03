"""路径、数据集扫描、标定与时间同步工具。"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WORK = ROOT / "work"
WEIGHTS = ROOT / "weights"
VIDEO_EXTS = (".avi", ".mp4", ".mkv", ".mov")

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def ensure_dirs() -> None:
    for p in (DATA, WORK, WEIGHTS):
        p.mkdir(parents=True, exist_ok=True)


def find_dataset_root() -> Path | None:
    """data/ 下找含 list_cam.txt 的目录（解压后的 CityFlow 根）。"""
    if not DATA.exists():
        return None
    if (DATA / "list_cam.txt").exists():
        return DATA
    hits = sorted(DATA.rglob("list_cam.txt"))
    return hits[0].parent if hits else None


def scan_cameras(root: Path) -> list[dict]:
    """返回 [{split, scenario, cam, dir, video, calib}]，兼容 train/ test/ 顶层。"""
    cams: list[dict] = []
    root = Path(root)
    splits = [d for d in ("train", "validation", "test") if (root / d).is_dir()] or [""]
    for split in splits:
        base = root / split if split else root
        for scen_dir in sorted(d for d in base.iterdir() if d.is_dir() and re.fullmatch(r"S\d+", d.name)):
            for cam_dir in sorted(d for d in scen_dir.iterdir() if d.is_dir() and re.fullmatch(r"c\d+", d.name)):
                video = next((p for p in cam_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS), None)
                if video is None:
                    continue
                cams.append({
                    "split": split or "root",
                    "scenario": scen_dir.name,
                    "cam": cam_dir.name,
                    "dir": cam_dir,
                    "video": video,
                    "calib": cam_dir / "calibration.txt",
                })
    return cams


def load_timestamps(root: Path) -> dict[tuple[str, str], float]:
    """(scenario, cam) -> 视频起始时间偏移（秒）。"""
    out: dict[tuple[str, str], float] = {}
    tdir = Path(root) / "cam_timestamp"
    if not tdir.is_dir():
        return out
    for f in sorted(tdir.glob("*.txt")):
        scen = f.stem
        for line in f.read_text(errors="ignore").splitlines():
            parts = [p for p in re.split(r"[\s,;]+", line.strip()) if p]
            cams = [p for p in parts if re.fullmatch(r"c\d+", p)]
            nums = [p for p in parts if NUM_RE.fullmatch(p)]
            if cams and nums:
                try:
                    out[(scen, cams[0])] = float(nums[0])
                except ValueError:
                    continue
    return out


def load_homography(path: Path | str | None) -> np.ndarray | None:
    """calibration.txt -> 3x3 单应矩阵（图像坐标 -> 地面世界坐标）。"""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    nums = [float(x) for x in NUM_RE.findall(p.read_text(errors="ignore"))]
    if len(nums) < 9:
        return None
    H = np.asarray(nums[:9], dtype=np.float64).reshape(3, 3)
    if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        return None
    return H


def to_world(H: np.ndarray | None, x: float, y: float) -> tuple[float, float] | None:
    if H is None:
        return None
    v = H @ np.array([x, y, 1.0], dtype=np.float64)
    if abs(v[2]) < 1e-9:
        return None
    return float(v[0] / v[2]), float(v[1] / v[2])
