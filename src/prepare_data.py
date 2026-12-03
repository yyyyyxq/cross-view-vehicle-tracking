"""数据准备：找到 zip → 解压到 data/ → 数据体检。

用法:
  python src/prepare_data.py                 # 自动找 data/ 或 download/ 下的 zip
  python src/prepare_data.py --zip D:\...\cityflow.zip
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import zipfile
from pathlib import Path

from common import DATA, ROOT, ensure_dirs, find_dataset_root


def find_zip(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    for d in (DATA, ROOT / "download", ROOT / "downloads", ROOT):
        if not d.exists():
            continue
        for z in sorted(d.glob("*.zip"), key=lambda x: -x.stat().st_size):
            if z.stat().st_size > 1_000_000_000:
                return z
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=None)
    ap.add_argument("--force", action="store_true", help="即使 data/ 下已有 list_cam.txt 也强制解压")
    args = ap.parse_args()

    ensure_dirs()
    root = find_dataset_root()
    if root is not None and not args.force:
        print("数据集已就绪:", root)
        return

    z = find_zip(args.zip)
    if z is None:
        print("没找到 zip：把下载好的压缩包放到 data\\ 或 download\\ 下，或用 --zip 指定")
        sys.exit(1)
    print(f"zip: {z}  ({z.stat().st_size / 1e9:.2f} GB)")
    target = DATA / z.stem
    t0 = time.time()
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        print(f"members: {len(names)}")
        zf.extractall(target)
    print(f"解压完成 {time.time() - t0:.0f}s -> {target}")

    root = find_dataset_root()
    if root is None:
        # 有些包多套一层目录
        for p in sorted(DATA.rglob("list_cam.txt")):
            root = p.parent
            break
    if root is None:
        print("解压了但没找到 list_cam.txt，检查包内结构")
        sys.exit(1)
    print("dataset root:", root)
    import subprocess

    subprocess.run([sys.executable, str(ROOT / "src" / "check_data.py")], check=False)


if __name__ == "__main__":
    main()
