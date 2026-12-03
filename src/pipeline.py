"""一键跑通：检测跟踪 -> 外观特征 -> 跨镜头关联 -> 预测 -> demo 视频。

用法:
  python src/pipeline.py --scenario S03 --cams c001,c002,c010 --stride 2 --gid 0
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(mod: str, *args: str) -> None:
    cmd = [PY, str(ROOT / "src" / f"{mod}.py"), *args]
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S03")
    ap.add_argument("--cams", default="")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--gid", type=int, default=-1, help=">=0 时额外渲染该车 demo 视频")
    args = ap.parse_args()

    run("track", "--scenario", args.scenario, "--cams", args.cams, "--stride", str(args.stride))
    run("reid", "--scenario", args.scenario)
    run("associate", "--scenario", args.scenario)
    run("predict", "--scenario", args.scenario)
    if args.gid >= 0:
        run("render", "--scenario", args.scenario, "--gid", str(args.gid))
    print("\ndone -> work/demo/%s/index.json" % args.scenario)


if __name__ == "__main__":
    main()
