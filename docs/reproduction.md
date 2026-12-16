# 工程实现与复现步骤

[返回项目首页](../README.md)

以下命令均在仓库根目录执行。

## 二、硬件配置与工程实现

| 组件 | 配置 |
|---|---|
| 机械臂 | SO-101 Follower（6 自由度：`shoulder_pan / shoulder_lift / elbow_flex / wrist_flex / wrist_roll / gripper`） |
| 双相机 | 侧视角 `side` + 腕部手眼 `eye_in_hand`，均为 `640×480 @ 30 Hz` RGB |
| 上位机 | macOS（USB 串口闭环控制 @ 30 Hz + SSH 隧道转发推理端口） |
| 云端训练/推理 | **智星云（Zhixingyun）RTX 4090 24 GB** |
| 基座与微调 | `lerobot/pi05_base`（PaliGemma-2B + Gemma-300M）+ `LoRA (r=16, alpha=32, dropout=0.05)` |

**关键工程实现**：
- **单机多 LoRA 热切 A/B 评测服务（`serving/multi_lora_ab_server.py`）**：为了在同一摆位下快速、公平地对比 `V0` 与新版本，在云端只加载一份 4B 基座，同时挂多个 LoRA 权重及各自独立的归一化器，通过 `/switch` 毫秒级切换；启动时自动核对权重张量、分位数与同种子可逆性，并在每次 `/infer` 回传 `adapter_sha256`，保证测试期间不会切串模型。
- **真机安全闭环脚本（`robot_eval/so101_closed_loop_harness.py`）**：集成上电前只读预检、折叠位偏差保护、单步超前与跟踪滞后自动刹停，以及每轮自动回折叠位和交互式打分记录。

```mermaid
flowchart LR
    A["本地遥操作原始数据<br/>Day1 143条 + Day2 60条"] --> B["curation/ 首尾去静与终帧质检<br/>裁剪 23.2% 静止冗余帧"]
    B --> C["training/ 智星云 4090 训练<br/>train-only q02/q98 + √四桶均衡"]
    C --> D["analysis/ 离线物理角度对比<br/>严格未见集 MAE 择优"]
    D --> E["serving/ 单机多LoRA热切服务<br/>同基座秒切 + SHA256核验"]
    E <-->|"SSH 隧道 HTTP /infer (~465ms)"| F["robot_eval/ macOS SO-101<br/>纯闭环安全执行与配对A/B"]
    F -->|"回看失败帧与关节日志"| A
```

---

## 五、仓库目录结构

```text
so101-pi05-datacentric-vla/
├── LICENSE                            # Apache-2.0 协议
├── curation/                          # 数据集首尾静止帧裁剪、视觉审计与跨日合并
│   ├── trim_and_audit_episodes.py     # 自动首尾去静、异常标注与终帧拼接检查
│   └── merge_v3_dataset.py            # 合并清洗生成 196 条 LeRobot v3.0 数据集（原始目录只读）
├── training/                          # 智星云 RTX 4090 训练脚本与配置生成
│   ├── prepare_v3_train_bundle.py     # 生成 train/eval 划分、train-only q02/q98 与温和 √ 采样配置
│   ├── train_pi05_lora_v3.py          # 基于 LeRobot lerobot_train.py 改造的训练入口
│   └── configs/
│       ├── v3_train_config.example.json
│       └── v3_ready_manifest.json     # 明确注明 q01/q99 键里实际存的是 train-only q02/q98
├── serving/                           # 单机多 LoRA 热切推理服务
│   ├── multi_lora_ab_server.py        # 共享 4B 基座、启动自检与毫秒级 /switch 热切
│   └── launch_dual_slot_server.sh     # 智星云双槽启动脚本模板
├── robot_eval/                        # macOS SO-101 真机纯闭环安全评测套件
│   ├── so101_closed_loop_harness.py   # 只读核验、安全熔断、交互式配对 A/B 打分与自由指令
│   └── summarize_ab_progress.py       # 实时统计四桶成功率、起步步数与发呆率
├── analysis/                          # 离线物理角度评测与出图
│   ├── offline_physical_mae_eval.py   # 严格零泄漏、同噪声种子物理角度 MAE 评测
│   ├── offline_eval_v0_v2_v3.json     # V0/V2/V3 离线实测数据
│   └── render_paper_figures.py        # 直接从评测日志生成本仓库 3 张图
├── docs/                              # V2 vs V0 与 V3 vs V0 详细对照报告
└── figures/                           # 真机演示四宫格 GIF、52s 遥测演示 MP4 与 3 张汇总图表
```

---

## 六、快速复现

### 1. 加载公开数据集
```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset("gloriaHM/so101-pi05-datacentric-v3")
print(ds.num_episodes, ds.num_frames)  # 196, 43904
```

### 2. 数据清洗与合并（本地）
```bash
python curation/trim_and_audit_episodes.py \
  --audit --src-dir ./datasets/day1_raw --review-dir ./datasets/day1_review

SO101_WORK_DIR=. python curation/merge_v3_dataset.py
```

### 3. 云端微调（智星云 RTX 4090）
```bash
python training/train_pi05_lora_v3.py --config_path=training/configs/v3_train_config.example.json
```
> **归一化小注**：LeRobot 的 `QUANTILES` 归一化器固定读取名为 `q01`/`q99` 的键；`V2`/`V3` 实际存进去的是**只用训练集算出来的 `q02`/`q98`**，在 `train_config.json`、`v3_ready_manifest.json` 和训练日志里都做了显式标注，避免以后看混。

### 4. 云端双槽热切推理（智星云）+ 真机闭环评测（macOS）
```bash
# 智星云端启动双槽服务
DATA_ROOT=/data/vla_runs bash serving/launch_dual_slot_server.sh

# 本地建立 SSH 隧道
ssh -CNg -L 6030:127.0.0.1:6030 root@<CLOUD_HOST> -p <SSH_PORT>

# 先做只读核验（不上力矩，看双摄画面与切换差异）
python robot_eval/so101_closed_loop_harness.py \
  --port /dev/cu.usbserial-XXXXX --side-cam 1 --eye-cam 0 \
  --url http://127.0.0.1:6030 --task-key both

# 正式纯闭环交互式 A/B（按 m 切模型、txt 输自定义指令）
python robot_eval/so101_closed_loop_harness.py \
  --port /dev/cu.usbserial-XXXXX --side-cam 1 --eye-cam 0 \
  --url http://127.0.0.1:6030 --task-key bear --layout std --eval-tag v3_vs_v0_cl \
  --move --allow-cold-torque --run-connect --return-folded --session \
  --rounds 25 --exec-steps 12 --save-round-frames
```

---

## 致谢

- 训练框架与基座模型基于开源 [HuggingFace LeRobot](https://github.com/huggingface/lerobot)（Apache-2.0）与 Physical Intelligence `π0.5`（`lerobot/pi05_base`）；`training/train_pi05_lora_v3.py` 在 LeRobot 官方训练脚本基础上增加了零泄漏分位数重算与四桶根号均衡采样逻辑。
- 初期 HTTP 推理通信方式参考了 SO-101 社区开源实践，其余数据清洗、多 LoRA 热切服务、macOS 真机安全闭环评测与离线分析脚本均为本项目独立编写。
