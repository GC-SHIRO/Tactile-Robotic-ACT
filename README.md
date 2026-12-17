# Tactile-Robotic-ACT：只做"擦白板"的 ACT（MuJoCo 仿真，Mobman Kinova Gen3 + Robotiq 2F-85）

把 UMI 手持采集的擦白板示教裁成**只剩擦拭阶段**（去掉抓橡皮擦、放回橡皮擦），重定向到移动底盘上的 Kinova Gen3（底盘不动），在 MuJoCo 里执行并录成 LeRobot 数据集，训练 ACT，再在仿真里闭环回放。

<p align="center"><img src="docs/figures/sim_observations.png" width="720"><br>
<sub>策略的两路输入：固定前视相机（上）与腕部相机（下，D435i 安装位）。蓝点是要擦掉的墨迹。</sub></p>

## 结果一览

所有数字都来自仿真。验证集是 UMI 第 34–43 集，训练时从没见过；每集的起点和墨迹位置都取自该集。

| 指标 | 结果 |
|---|---|
| 裁切后的 UMI 数据集 | 43 集 / 6215 帧，保留 207 s / 570 s（`~/data/kinova_umi/lerobot/umi_wipe_only`） |
| 仿真训练数据集 | 108 集 / 39 009 帧（`~/data/kinova_umi/lerobot/sim_wipe_kinova`） |
| 单集专家回放（UMI 第 9 集，放慢 3.2 倍） | 擦掉 100%，板擦没掉，机器人本体未碰板，TCP 跟踪误差 p95 5.3 mm |
| ACT 训练 | 40k 步，batch 32，约 1 h 55 min（RTX 4080 Laptop）；训练 L1 0.043；held-out L1 约 0.27，最低 0.262（13k 步） |
| **ACT 闭环，验证集 10 集** | 平均擦掉 **85.5%**；8/10 集擦掉 ≥ 80%；9/10 集板擦没掉 |
| 去掉专家本身也失败的第 41 集（9 集） | 平均擦掉 **93.6%**，同样起点的专家回放为 99.4% |
| 只把墨迹平移 ±10 cm（起点不变） | +10 cm 擦掉 89%，−10 cm 擦掉 61% |

<p align="center"><img src="docs/figures/training_curves.png" width="900"></p>

**训练曲线怎么读**
- 学习率是 LeRobot ACT 的默认值：AdamW，lr 恒定 1e-5，没有调度。
- 左一的训练总损失是 L1 + 10 × KLD。训练 L1 用的是 CVAE 编码器看过真值动作后给出的 z；held-out 的 eval_loss 是 z = 0（推理模式）下的 L1。两者口径不同，不能直接相减。
- KLD 在 15k 步左右降到 0，即后验坍缩：z 基本不再携带信息，策略实际上等于确定性的 chunk 回归。
- 为了公平比较，`scripts/eval_checkpoints.py` 在 z = 0 下评估每个 checkpoint，分别算训练集（33 集未平移）和验证集的 L1：

<p align="center"><img src="docs/figures/checkpoint_l1.png" width="480"></p>

训练集 L1 从 0.127 一路降到 0.053，验证集一直在 0.265–0.274 之间不动。原因是"下一秒具体怎么擦"在每个人、每一集里都不一样：之字形、来回、绕圈都有，只看图像预测不出逐帧的路径，所以离线 L1 卡在一个下限上。但闭环里只要能把墨迹擦掉，走哪条路径都可以，所以下面的闭环擦除率才是任务指标。

<p align="center"><img src="results/rollout/rollout_coverage.png" width="640"></p>

**逐集情况**
- **第 34–40、42 集**：ACT 和专家回放的擦除率在 3 个百分点以内。
- **第 41 集**：这一集的专家回放自己也掉了板擦（只擦掉 49%），已从训练数据里剔除。人在这一集里的擦拭超出了机器人以这个白板摆位能稳定压住的范围，ACT 在这里同样失败。
- **第 43 集**：评估给每集的步数是"专家步数 + 60"，这一集的专家只有 131 步，ACT 动作比专家慢，6.4 s 时只擦掉 51–55%。把时间放宽到 19 s 后擦掉 100%，视频是 `results/rollout/umi43_act_longer_budget.mp4`。所以这一集的问题是**慢**，不是**不会擦**。
- **墨迹平移测试**：起点和手臂位置不变，只移动墨迹。+10 cm 时大多仍能找到墨迹；−10 cm 明显变差，有 3 集低于 60%。训练增强是起点和墨迹一起平移、且最多 ±8 cm，所以策略对"墨迹相对于手的位置"只学到了一部分。想让它更依赖视觉，下一步可以在增强里把起点和墨迹分开平移。

**视频**（`results/`）
- `replay/umi_ep09_cropped_umi_view.mp4`：裁切后的 UMI 原始数据（右腕鱼眼和两路触觉）
- `replay/umi_ep09_expert_replay.mp4`：放慢后的专家在 Kinova 上回放；`_human_speed` 是不放慢的版本，用来对比
- `rollout/umi34_act.mp4`、`umi38_act.mp4`：ACT 闭环，验证集，成功
- `rollout/umi41_act.mp4`：失败案例（专家也失败的那一集）
- `rollout/umi43_act.mp4`、`umi43_act_longer_budget.mp4`：时间不够 / 时间放宽
- `rollout/umi{34,38,41}_act_ink±0.10.mp4`：只移动墨迹的测试


## 数据与代码来源

| 内容 | 来源 | 本仓库里的用法 |
|---|---|---|
| 示教数据 | Hugging Face `ma2435/xtac-umi-whiteboard`（XTac UMI G1，LeRobot v3，44 集，30 Hz，右手拿板擦擦白板） | 只读右手 TCP、夹爪开度、右腕鱼眼和右手两路触觉。**数据集卡写明是私有录制、没有再分发许可：数据只放本地 / 训练机，不进 git，不上传 Hub。** |
| 机器人模型 | Mobman SDK fork `GC-SHIRO/Mobman_ROS2_SDK`：`mobman_init/urdf/robot.urdf.xacro`（真机 launch 用的同一份，`arm:=gen3 dof:=7`），子模块 `kiramint/kortex_ros2@7c8626e`（kortex_description）、`xwh1103/ros2_robotiq_gripper@8296e91`（robotiq_description）；底盘 `wheeltec_robot_urdf/flagship_mec_dl_robot.urdf` | `scripts/build_model.py` 展开 xacro、把 `.dae` 换成同名 STL、编译成 MuJoCo（`wipe_act/sim/assets/`，网格 27 MB，BSD 许可）。SDK 的 URDF 没有 FT300-S，仿真里补了 37.5 mm 圆柱。 |
| 白板 / 板擦几何、白板坐标系估计 | `marius788/TactilRobotics`（`sim/replay_objects.py`） | 移植了尺寸和"从擦拭轨迹估计白板平面"的做法（`kinova_umi/frames.py`）。 |
| 重定向、运动学、LeRobot 机器人插件 | 上一级项目 `Tactile-robotic/`（`kinova_umi/`、`lerobot_robot_mobman_umi/`、`sim_experiment/`） | `kinova_umi/` 原样拷入；`wipe_act/sim/scene.py` 来自 `sim_experiment/`。 |
| 训练框架 | LeRobot 0.7.1（`lerobot-train --policy.type=act`） | 动作 / 状态格式与真机插件 `mobman_umi` 完全一致（10 维 TCP）。 |

## Pipeline

```
UMI 44 集 ──► ① 裁切擦拭段 ──► 裁切数据集 umi_wipe_only（43 集，UMI 原始特征）
                   │
                   └► ② 重定向到 Kinova ──► ③ 接触规则 + 重新计时 ──► ④ MuJoCo 执行并录制 ──► 仿真数据集 sim_wipe_kinova
                                                                                         │
                                         ⑦ 闭环回放（held-out）◄── ⑥ ACT 训练（dobot GPU）◄┘
                                         ⑤ 单集专家回放
```

**① 裁切**（`wipe_act/segment.py`，`scripts/crop_umi.py`）
- 先用 `holding_span` 找出"拿起板擦 → 放回板擦"区间 [a, b]。
- 在区间内找**接触帧**：毡面（板擦中心沿白板法向 +19 mm）离板面 < 12 mm，且高于托盘 0.2 m（排除托盘上的接触）。
- 保留 [首个接触帧 − 10, 末个接触帧 + 5]，裁到 [a, b] 内。
- 第 30 集白板估计失败，排除；剩 43 集，保留 207 s / 570 s（6215 帧）。训练 0–33（33 集），验证 34–43（10 集）。

<p align="center"><img src="docs/figures/dataset_crop.png" width="900"></p>

**② 重定向**（`wipe_act/expert.py`）：右手 TCP（mirrored-v1）→ 每集自己的白板坐标系 → 机器人的白板位姿 `config/board_pose.yaml` → `base_link` 下的 TCP 目标；夹爪开度 → 开口宽度（m）。

**③ 机器人可执行化**
- **白板位置重新选**（`scripts/place_board.py`）：上一级项目为了让"去托盘取放"也够得着，把白板放在 0.87 m，擦拭时手臂几乎伸直、接近奇异。只擦板时可以放近：网格搜索选中**基座 +Y 方向 0.75 m、托盘高度 −0.30 m**（托盘不低于地面），可达率 100%。
- **工具轴对准白板法向**（`face_board`）：人手擦时工具倾斜约 30°，软手指让板擦自己贴平；Robotiq 夹得很硬，必须把工具轴转到法向，否则指尖先撞板。
- **压入限制**：板擦中心最多比接触位置深 3 mm。
- **重新计时**（`ExpertEpisode.retimed`）：人以约 1 m/s 擦板，IK 需要 3–15 rad/s 关节速度，Gen3 只有 1.2–1.4 rad/s。逐帧求放慢系数 max(1, q̇/1.0 rad/s, v/0.35 m/s)，平滑后按拉长的时间轴重采样到 30 Hz。**只改时间，不改路径**，每集慢 1.8–4.7 倍。

**④ 仿真执行与录制**（`wipe_act/env.py`，`scripts/make_sim_dataset.py`）
- 每集开始时板擦已夹在手里（抓取被裁掉），手臂在该段首帧位姿。
- 每步动作与真机插件相同：10 维 TCP 目标 → 单步限幅（0.04 m / 0.25 rad）→ DLS IK（以上一步为种子）→ 600 Hz 插值的关节位置伺服 → Robotiq 指节角。
- 记录：`observation.state`（实测 TCP + 宽度，10 维）、`observation.images.front` 与 `observation.images.wrist`（240×320）、`action`（10 维 TCP 目标）。
- 训练集每集再做 2 次**沿板面平移**（dy ±8 cm，dz ±5 cm，起点和墨迹一起平移）的数据增强。丢掉掉板擦或擦除率 < 80% 人手水平的执行：109 次执行里只丢了 1 次（第 41 集，验证集）。
- 结果：**108 集，39 009 帧**（训练 99 集，验证 9 集）。

**⑤ 单集专家回放**（`scripts/replay_episode.py`、`scripts/view_cropped.py`）：见 `results/replay/`。

**⑥ ACT 训练**（`scripts/train_act.sh`，在 `dobot@100.65.89.119` 的 RTX 4080 Laptop 上）：LeRobot 默认 ACT（ResNet-18、chunk 50、每次执行 25 步、KL 权重 10、AdamW lr 1e-5 常数）、batch 32、40k 步。验证集（UMI 34–43）由 `dataset.eval_split` 恰好留出，每 1000 步算一次 held-out loss。曲线由 `scripts/plot_training.py` 从训练日志画出。

**⑦ 闭环回放**（`scripts/rollout_policy.py`）：在验证集各集的起点和墨迹上只让策略控制，对比同一集的专家回放；另做"只移动墨迹、起点不变"的测试，看策略是不是在看图像。

## 复现

```bash
# 环境（Python 3.12）
pip install -r requirements.txt

# 数据（本地，不进 git）
python scripts/download_umi.py --tactile               # -> ~/data/kinova_umi/xtac-umi-whiteboard

# ① 裁切数据集  -> ~/data/kinova_umi/lerobot/umi_wipe_only
python scripts/crop_umi.py
python scripts/view_cropped.py --source-episode 9    # 看裁切结果（腕部 + 触觉）

# ③ 白板摆位（已写入 config/board_pose.yaml）
python scripts/place_board.py --save

# ⑤ 单集专家回放
python scripts/replay_episode.py --episode 9

# ④ 仿真数据集  -> ~/data/kinova_umi/lerobot/sim_wipe_kinova（无显示器的 Linux 自动用 EGL）
python scripts/make_sim_dataset.py --workers 24

# ⑥ 训练 + 曲线
bash scripts/train_act.sh
python scripts/plot_training.py outputs/train/act_wipe_sim/train.log --out docs/figures

# ⑦ 闭环回放
python scripts/rollout_policy.py --policy outputs/train/act_wipe_sim/checkpoints/last/pretrained_model \
    --ink-shifts 0.1,-0.1 --out results/rollout

python scripts/eval_checkpoints.py outputs/train/act_wipe_sim --out docs/figures   # z=0 的逐 checkpoint L1
python scripts/plot_dataset.py                                                     # 裁切 / 时长图

pytest -q
```

## 目录

```
kinova_umi/          坐标系、夹爪换算、运动学、重定向（来自上一级项目）
wipe_act/
  segment.py         擦拭段裁切
  expert.py          专家轨迹：重定向、face_board、压入限制、重新计时、墨迹网格与擦除判定
  env.py             WipeEnv：MuJoCo 擦板环境（动作 / 观测与真机插件一致）
  runner.py          跑一集（任意动作源），可录视频 / 写数据
  sim/scene.py       场景：SDK URDF 臂 + Robotiq + FT300 + 底盘 + 白板 + 板擦
  sim/assets/        由 SDK URDF 生成的 MuJoCo 模型和 STL
scripts/             crop_umi / view_cropped / place_board / replay_episode / make_sim_dataset /
                     train_act.sh / plot_training / eval_checkpoints / rollout_policy / plot_dataset /
                     download_umi / build_model
config/              board_pose.yaml（本仓库自己的白板摆位）、retarget.yaml、关节限位
docs/figures/        数据、训练曲线、回放统计图
results/             回放视频与 JSON
```

## 数据集位置

| 数据集 | 路径 | 内容 |
|---|---|---|
| 裁切后的 UMI 数据 | Mac：`~/data/kinova_umi/lerobot/umi_wipe_only` | 43 集 / 6215 帧，UMI 原始 29 维状态和动作、tracker 置信度、右腕鱼眼 1920×1080、右手两路触觉 700×400。`meta/wipe_segments.json` 记录每集对应的原始集号和帧区间。 |
| 仿真训练数据 | dobot：`~/data/kinova_umi/lerobot/sim_wipe_kinova`（Mac 上有同一份拷贝） | 108 集 / 39 009 帧。`meta/sim_episodes.json` 记录每集的来源、平移量、放慢倍数和执行统计。 |

## 局限与说明
- 这是**仿真**结果。墨迹是几何判定（毡面贴板时覆盖到的点被擦掉），没有模拟毡面柔性和真实擦除。
- 策略只看相机和本体状态，**触觉没有进策略**：MuJoCo 里没有 Xense 触觉渲染。裁切后的 UMI 数据里保留了触觉流，可以留给真机训练。
- 白板位置、`tcp_offset = 0.1815 m`（含 FT300）都是仿真设定；上真机前要用 `calibrate_board.py` 标定白板、实测 TCP。
- 重新计时让机器人比人慢 1.8–4.7 倍，这是 Gen3 关节速度限制决定的。
