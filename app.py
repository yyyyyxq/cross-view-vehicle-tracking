"""跨视角车辆 demo：选一个机位看视频 -> 任意时刻选一辆车 -> 预测下一个路口 -> 只在该路口验证。

启动: streamlit run app.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from common import WORK, find_dataset_root, load_timestamps, scan_cameras  # noqa: E402

st.set_page_config(page_title="跨视角车辆跟踪 demo", layout="wide")


@st.cache_data(show_spinner=False)
def list_scenarios() -> list[str]:
    return sorted({p.stem.split("_")[1] for p in (WORK / "tracks").glob("*.parquet")})


@st.cache_data(show_spinner=False)
def list_cams(scen: str) -> list[str]:
    return sorted({p.stem.rsplit("_", 1)[1] for p in (WORK / "tracks").glob(f"*_{scen}_c*.parquet")})


@st.cache_data(show_spinner=False)
def load_tracks(scen: str, cam: str) -> pd.DataFrame:
    for p in (WORK / "tracks").glob(f"*_{scen}_{cam}.parquet"):
        return pd.read_parquet(p)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_assoc(scen: str):
    mp = WORK / "assoc" / f"{scen}_tracklets.parquet"
    cp = WORK / "assoc" / f"{scen}_chains.json"
    if not mp.exists() or not cp.exists():
        return None, None
    return pd.read_parquet(mp), json.loads(cp.read_text(encoding="utf-8"))["chains"]


@st.cache_data(show_spinner=False)
def dataset_index():
    root = find_dataset_root()
    cams = {c["cam"]: c for c in scan_cameras(root)}
    return cams, load_timestamps(root)


@st.cache_data(show_spinner=False, max_entries=12)
def mp4_path(scen: str, cam: str) -> str | None:
    cams, _ = dataset_index()
    info = cams.get(cam)
    if not info:
        return None
    dst = WORK / "videos" / f"{scen}_{cam}.mp4"
    if dst.exists() and dst.stat().st_size > 10000:
        return str(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    import imageio_ffmpeg

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    r = subprocess.run(
        [exe, "-y", "-loglevel", "error", "-i", str(info["video"]), "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         "-an", str(dst)],
        capture_output=True, timeout=1800,
    )
    return str(dst) if r.returncode == 0 and dst.exists() else None


@st.cache_data(show_spinner=False, max_entries=64)
def frame_at(video: str, t: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def dir_bin(row) -> int:
    dx, dy = float(row["wx1"] - row["wx0"]), float(row["wy1"] - row["wy0"])
    if not (np.isfinite(dx) and np.isfinite(dy)) or (abs(dx) < 1e-6 and abs(dy) < 1e-6):
        return -1
    return int(((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * 8) % 8)


@st.cache_data(show_spinner=False)
def gt_trans(scen: str):
    """gt 统计的相机级转移（多路口场景更可靠，不需要方向 bin）。"""
    p = WORK / "priors" / f"{scen}_camera_trans.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def transitions(scen: str):
    meta, chains = load_assoc(scen)
    if meta is None:
        return None
    trans: dict = {}
    for ch in chains:
        for a, b in zip(ch, ch[1:]):
            ra, rb = meta.iloc[a], meta.iloc[b]
            trans.setdefault((str(ra["cam"]), dir_bin(ra)), []).append(
                (str(rb["cam"]), float(rb["t0"] - ra["t1"])))
    return trans


def predict_next(scen: str, cam: str, db: int):
    # 优先用 gt 的相机级转移（多路口场景里 direction bin 不可靠）
    gtt = gt_trans(scen)
    if gtt and cam in gtt and gtt[cam]["next"]:
        d = gtt[cam]
        tot = d["total"]
        out = [(c, v["n"] / tot, v.get("eta_p50", 0.0)) for c, v in d["next"].items()]
        out.sort(key=lambda x: -x[1])
        return out[:3]
    trans = transitions(scen)
    if not trans:
        return []
    rows = list(trans.get((cam, db)) or [])
    if not rows:
        for (a, _), v in trans.items():
            if a == cam:
                rows.extend(v)
    if not rows:
        return []
    agg: dict = {}
    for b, g in rows:
        agg.setdefault(b, []).append(g)
    out = [(b, len(v) / len(rows), float(np.median(v))) for b, v in agg.items()]
    out.sort(key=lambda x: -x[1])
    return out[:3]


def candidates_at(scen: str, cam: str, t: float, tol: float = 0.8) -> pd.DataFrame:
    tr = load_tracks(scen, cam)
    if tr.empty:
        return tr
    win = tr[(tr["time"] - t).abs() <= tol]
    if win.empty:
        return win
    idx = win.groupby("tid")["conf"].idxmax()
    return win.loc[idx].sort_values("conf", ascending=False).head(12)


# ---------------- 页面 ----------------
st.title("跨视角车辆跟踪 + 下一路口预测")
scenarios = list_scenarios()
if not scenarios:
    st.info("还没有跟踪结果：先跑 `python src/track.py --scenario S01 --stride 2`")
    st.stop()

scen = st.sidebar.selectbox("场景", scenarios)
cams = list_cams(scen)
if not cams:
    st.warning("该场景还没有跟踪结果")
    st.stop()
cam = st.sidebar.selectbox("机位（先看这个视角的视频）", cams)

tr = load_tracks(scen, cam)
dur = float(tr["time"].max()) if not tr.empty else 60.0
t = st.sidebar.slider("时间（秒）", 0.0, max(1.0, dur), min(5.0, dur), step=0.1)
st.sidebar.caption("先播放视频，暂停到任意时刻；下面会把该时刻检测到的车辆列出来。")

video = mp4_path(scen, cam)
if video is None:
    st.error("这台相机的视频转码失败，检查 ffmpeg")
    st.stop()

col_v, col_f = st.columns([1.25, 1])
with col_v:
    st.video(video)
with col_f:
    img = frame_at(video, t)
    if img is None:
        st.warning("这一时刻没有画面")
        st.stop()
    cand = candidates_at(scen, cam, t)
    show = img.copy()
    for _, r in cand.iterrows():
        x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
        cv2.rectangle(show, (x1, y1), (x2, y2), (0, 230, 0), 2)
        cv2.putText(show, f"#{int(r['tid'])}", (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 0), 2, cv2.LINE_AA)
    st.image(show, caption=f"{scen}/{cam}  t={t:.1f}s  框住的是候选车辆（编号=tid）", width="stretch")

st.subheader("① 选一辆车")
if cand.empty:
    st.info("这一时刻附近没有检测到车辆，拖动时间轴换一个时刻。")
else:
    n_col = 4
    cols = st.columns(n_col)
    for i, (_, r) in enumerate(cand.iterrows()):
        tid = int(r["tid"])
        with cols[i % n_col]:
            thumb = WORK / "reid" / "thumbs" / f"{r['split']}_{scen}_{cam}_tid{tid}.jpg"
            if thumb.exists():
                st.image(str(thumb), width=140)
            else:
                x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
                crop = img[max(0, y1):y2, max(0, x1):x2]
                if crop.size:
                    st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), width=140)
            st.caption(f"#{tid} · cls {int(r['cls'])} · conf {r['conf']:.2f}")
            if st.button("选这辆", key=f"pick_{cam}_{tid}_{int(t*10)}"):
                st.session_state.target = {"scen": scen, "cam": cam, "tid": tid, "t": t}

target = st.session_state.get("target")
if target and target["scen"] == scen:
    meta, _ = load_assoc(scen)
    row = None
    if meta is not None:
        sub = meta[(meta["cam"] == target["cam"]) & (meta["tid"] == target["tid"])]
        if len(sub):
            row = sub.iloc[0]
    st.divider()
    st.subheader("② 预测下一个路口")
    if row is None:
        st.warning("这辆车不在关联结果里（该机位的 reid/assoc 还没跑），无法预测")
    else:
        db = dir_bin(row)
        preds = predict_next(scen, target["cam"], db)
        gid = int(row["gid"]) if pd.notna(row.get("gid")) else -1
        left, right = st.columns([1, 1.4])
        with left:
            st.markdown(f"**选中**：{target['cam']} / tid {target['tid']}  "
                        f"t={row['t0']:.1f}–{row['t1']:.1f}s  方向 bin={db}")
            if gid >= 0:
                st.caption(f"关联结果里这辆车是 gid {gid}")
        with right:
            if preds:
                st.table(pd.DataFrame(
                    [{"下一路口": c, "概率": round(p, 2), "预计到达（秒）": round(e, 1)} for c, p, e in preds]))
            else:
                st.info("没有该方向的转移样本")
        if preds:
            if st.button("只在预测的路口做检测 + ReID 验证", type="primary", key="verify"):
                with st.spinner("只解码预测路口的时间窗，跑检测和 ReID 比对…"):
                    cmd = [sys.executable, str(SRC / "on_demand.py"), "--scenario", scen,
                           "--cam", target["cam"], "--tid", str(target["tid"]), "--margin", "40"]
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=str(ROOT))
                st.code(proc.stdout[-2000:] if proc.stdout else proc.stderr[-2000:], language="text")
                jp = WORK / "on_demand" / f"{scen}_{target['cam']}_tid{target['tid']}.json"
                ip = WORK / "on_demand" / f"{scen}_{target['cam']}_tid{target['tid']}_match.jpg"
                if jp.exists():
                    res = json.loads(jp.read_text(encoding="utf-8"))
                    m, c2 = res["match"], res["cost"]
                    st.success(f"验证结果：{res['prediction']['cam']} 命中 t={m['time']:.1f}s，"
                               f"score {m['score']:.2f}（外观 {m['app']:.2f} / 颜色 {m['color']:.2f}）；"
                               f"只处理了 {c2['decoded_frames']}/{c2['camera_total_frames']} 帧，耗时 {c2['wall_seconds']}s")
                    if ip.exists():
                        st.image(str(ip), caption="命中时刻的检测框（目标路口）", width="stretch")
                elif proc.returncode != 0:
                    st.error("验证脚本失败，看上面的输出")

        if gid >= 0:
            st.divider()
            st.subheader("③ 多视角连续跟踪视频")
            st.caption("5 路相机同屏 + 路口拓扑 + 绿框（检测到的车）/ 红框（选中的目标车）")
            if st.button("生成视频（地图 + 多视角 + 绿框/红框）", type="primary", key="render_multi"):
                with st.spinner("渲染中，约 20–40 秒…"):
                    cmd = [sys.executable, str(SRC / "render_multi.py"), "--scenario", scen, "--gid", str(gid)]
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=str(ROOT))
                out = WORK / "demo" / scen / f"demo_multi_gid{gid}.mp4"
                if out.exists():
                    st.video(str(out))
                    st.caption(f"{out}")
                else:
                    st.error((proc.stderr or proc.stdout or "渲染失败")[-1500:])

