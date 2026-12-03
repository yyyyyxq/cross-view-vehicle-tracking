# 跨视角车辆目标跟踪

在路口里选一辆车，然后在多台相机的同步视频里把它连续找出来：它的框是红的，其他检测框是绿的；下方地图画出它经过的机位和时刻，并给出它下一次会出现在哪个机位的预测。

流水线全部是真实检测和 ReID，不使用数据集提供的 gt 轨迹；预测只做相机级转移统计，不训练模型。

![demo](results/frames/verify_339_100.png)

演示视频：[results/demo_multi_gid339.mp4](results/demo_multi_gid339.mp4)（目标 c001 159.0s → c003 165.0s → c004 174.8s）。

## 方法

1. **检测 + 单镜头跟踪**：YOLO11m（COCO 权重）逐帧检测车辆，BoT-SORT 在单台相机内跟踪，按 `stride` 降采样以减少计算。
2. **ReID 特征**：DINOv2-base 提特征，再接一个自训的 ArcFace 投影头（输入是数据集 gt 裁剪图，输出 512 维），每个 tracklet 存「整段均匀采样的 8 帧均值」+「最多 12 个帧级特征」。
3. **跨镜头关联**：tracklet 两两打分——外观 0.70（0.5 均值 + 0.5 帧对最大）、颜色直方图 0.10、通行时间先验 0.12；外观低于阈值直接断，互为 top-k 才建边，串链后同相机重复就切链。
4. **通行时间先验**：按机位对统计 gt 的行程时间分位数，作为时间门控窗口。
5. **预测**：`P(下一机位 | 当前机位)` 的转移矩阵 + 行程时间中位数。
6. **可视化**：`src/render_multi.py` 出「地图 + 5 路同步 + 绿/红框」视频；`app.py` 是 Streamlit 交互界面（选机位视频、拖时间、框选车辆、查看预测、只在预测机位复核）。

## 结果

在 AI City / CityFlowV2 场景上（数据不在仓库内）：

| 场景 | 机位 | tracklet | 跨机位链 | 全纯链 | pair precision | 链纯度 mean |
|---|---|---|---|---|---|---|
| S01（train，开发） | 5 | 511 | 31 | 19 | 0.659 | 0.806 |
| S02（validation，留出） | 4 | 645 | 56 | 13 | 0.281 | 0.616 |

参数在 S01 上扫出来的：`--k 1`（互为 top-1）+ `--min-score 0.55`。早期用 `k=3, 0.45` 时 S01 是 precision 0.359 / 纯度 0.657，链多但混得多。

注意：ReID 头在 S01+S03 的 gt 裁剪图上训练，所以 S01 的指标是「见过」的，S02 才是留出。

## 快速开始

```powershell
pip install -r requirements.txt

# 1. 检查数据布局（data/ 下是 AI City / CityFlowV2 解压结果，见下）
python src/check_data.py

# 2. 单场景全流程：跟踪 → ReID → 关联
python src/track.py --scenario S01 --cams c001,c002,c003,c004,c005 --stride 2
python src/reid.py  --scenario S01 --head weights/reid_head.pt --out-dir reid_head
python src/associate.py --scenario S01

# 3. 用 gt 做关联质量审计
python src/evaluate_assoc.py --scenario S01

# 4. 出多视角演示视频
python src/render_multi.py --scenario S01 --gid 339

# 5. 交互界面
streamlit run app.py
```

## 数据与权重

数据和权重都太大，不放进仓库。

- 数据：AI City Challenge 2022 Track1 / CityFlowV2（[下载页](https://www.aicitychallenge.org/2022-track1-download/)）。期望解压成：

```
data/archive/
  list_cam.txt
  cam_timestamp/S01.txt ...
  train/S01/c001/{vdo.avi, calibration.txt, gt/gt.txt}
  validation/S02/c006/{vdo.avi, calibration.txt, gt/gt.txt}
```

- YOLO11m：ultralytics 首次运行自动下载 `yolo11m.pt`，也可手动放到 `weights/`。
- DINOv2：`transformers` 首次运行自动从 Hugging Face 拉 `facebook/dinov2-base`。
- ReID 头：本仓库不含 `weights/reid_head.pt`，用 `python src/reid_head.py` 在自己的数据上训练（需要 gt 裁剪图）。

## 目录

```
src/                检测/跟踪/ReID/关联/预测/渲染
  common.py         路径、数据扫描、标定与时间戳读取
  track.py          YOLO11m + BoT-SORT → work/tracks/*.parquet
  reid.py           DINOv2(+ArcFace 头) → work/reid*/*.npz
  reid_head.py      ArcFace 头训练
  associate.py      tracklet 关联 → work/assoc/*.parquet
  predict.py        相机转移预测
  priors.py         机位对通行时间分位
  gt_trans.py       相机级转移统计
  on_demand.py      选车后在预测机位的时间窗内按需复核
  evaluate_assoc.py gt 审计（链纯度 / pair precision）
  render.py         单机位跟踪视频
  render_multi.py   地图 + 多视角演示视频
app.py              Streamlit 界面
tests/              合成数据测试（造 3 机位小数据集跑通全流程）
results/            少量演示视频与截图
```

## 已知问题

- 关联质量受 tracklet 碎片影响大：S01 里 95 辆车被切成 511 段。
- 同一辆车在 60 秒以上的长间隔处，同款同色车容易串链。
- 每台相机的 homography 是各自局部坐标系，跨相机不能直接比地面坐标，所以关联只用了时间先验 + 外观，没用几何距离。
- 没有做车牌/文字识别，外观只靠 DINOv2 + 颜色。
- S01 是同一路口的 5 个视角；真正跨路口的是 S04（25 机位），但 gt 稀疏（71 个 ID）、全量推理成本高。
