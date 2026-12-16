# so101-pi05-lora

**中文精炼版** | [原详细版 README](README.md) | [English](README_EN.md)

面向真实双摄 6-DoF 机械臂（SO-101）的 **`π0.5` VLA 端到端算法迭代项目**：从**真机失败诊断、数据清洗与定向补采**，到**语言骨干冻结机制消融**与**执行时域加权损失设计**，再到**单卡多 LoRA 零污染热切闭环评测与统计检验**，完整走通“发现真机瓶颈 → 提出假设 → 数据/模型改动 → 离线与真机双验证”的具身算法闭环。

> **196 条精修示范 · 254 轮真机纯闭环实测 · 单张 RTX 4090 (LoRA 30.3 MB) · 全量数据/权重/复现脚本开源**

[![SO-101 π0.5 真机双摄纯闭环四宫格演示](figures/v3_real_robot_4grid.gif)](figures/so101_pi05_showcase_52s.mp4)

<sub>纯闭环执行（<code>exec=12</code>，无开环预展开，4× 展示）· 点击查看 <a href="figures/so101_pi05_showcase_52s.mp4">52 秒双摄与 30 Hz 关节遥测完整视频</a> · <a href="figures/v3_real_robot_4grid.mp4">高清四宫格 MP4</a></sub>

| 公开资源 | 说明 |
|---|---|
| **精修数据集（LeRobot v3.0）** | [`gloriaHM/so101-pi05-datacentric-v3`](https://huggingface.co/datasets/gloriaHM/so101-pi05-datacentric-v3)（196 条示范，43,904 帧，裁剪 23.2% 首尾静止帧） |
| **最强权重 · `Exp 9 Temporal ×2`** | [`gloriaHM/so101-pi05-lora-v3-temporal12`](https://huggingface.co/gloriaHM/so101-pi05-lora-v3-temporal12)（`30.3 MB`，前 12 步加权 ×2，真机 68.2% 入盒） |
| **联合微调基线 · `V3`** | [`gloriaHM/so101-pi05-lora-v3`](https://huggingface.co/gloriaHM/so101-pi05-lora-v3)（`30.3 MB`，附零泄漏 `train-only q02/q98` 归一化器） |

---

## 一、核心亮点：问题驱动的五阶段算法闭环

整个项目不是“调通一次微调”，而是围绕真实物理机械臂暴露的具体失效模式，分**数据侧（①–③）**与**模型/算法侧（④–⑤）**逐层定位并验证：

| 阶段 | 真机暴露的问题 / 研究假设 | 算法与数据改动 | 离线 + 真机核心收益 |
|---|---|---|---|
| **① 评测口径纠偏**<br>（`Exp 1–3`） | 发现开环预展开（`unfold=50`）掩盖了 `V0` `26.1%` 概率起步长发呆（中位 `20` 步） | 统一切为**纯闭环评测（`exec=12`）**，建立单卡多 LoRA 毫秒热切 + SHA256 核验框架 | 消除测试混杂变量，建立可信真机基准（后续全部 200+ 轮统一口径） |
| **② 数据清洗 + 零泄漏归一化**<br>（`V0 → V2`） | 示范首尾 `23.2%` 静止帧导致起步犹豫；全量 `q01/q99` 引入验证泄漏且被离群点展宽 | 自动静止裁剪 + 终帧视觉质检 + 严格 episode 切分的 **`train-only q02/q98`** | **长发呆清零（`26.1% → 0%`, `p=0.022`）**，起步提速 **`2.5×`（`20 → 8` 步, `p<0.001`）** |
| **③ 失败归因 + 定向补采**<br>（`V2 → V3`） | `V2` 真机漏抓日志定位到 `wrist_roll` 大角度正旋腕样本稀疏、过度重采样伤分布 | 定向补采 **59 条大旋腕规范示范**（共 196 条）+ 温和根号 `√` 四场景均衡采样 | 离线旋腕误差 **`-24.4%`**；真机抓起 **`65.2% → 77.3%`**、入盒 **`52.2% → 63.6%`**，零样本改写 `4/4` 抓起 |
| **④ 模型结构消融：冻结 VLM**<br>（`Exp 8 · Frozen VLM`） | 仅微调动作专家（`-24.4%` 可训练参数）能否保住精度与跨物体语言选靶能力？ | 严格单变量控制：固定数据/种子，从基座重训并仅移除 36 个语言侧 LoRA | 揭示**运动恢复与语言条件化解耦**：动作误差恢复 85.7%，但转向区分度暴跌 **`-69.6%`**；真机入盒跌至 **`16.0%`（`p=0.0004`）**，且出现显著**多数类先验偏移**（熊猫 `13/13` vs 蜗牛 `7/12`, `p=0.015`） |
| **⑤ 训练目标改进：前 12 步加权**<br>（`Exp 9 · Temporal ×2`） | `π0.5` 预测 50 步但真机只执行前 12 步，均匀 Flow Matching 损失存在训推目标错配 | 设计掩码归一化时域加权损失：**前 12 步权重 `2×`、后 38 步 `1×`**（验证无权重） | 离线 **10/10 未见轨迹、4/4 场景、6/6 关节全线降误差**（`Chunk-50` 持平）；同期 22 vs 22 真机入盒 **`+22.7 pp`（`45.5% → 68.2%`，标准位 `91.7%`）**，抓起后入盒 **`100% (15/15)`** |

---

## 二、核心实验证据（数据侧 + 模型侧）

### 1. 数据侧迭代：清洗、零泄漏归一化与定向旋腕补采（`V0 → V2 → V3`）

![三代数据迭代：离线物理误差与 Exp 5 真机闭环对照](figures/fig1_v0_v2_v3_evolution.png)

**Exp 5 主对照（`V3 N=22` vs `V0 N=23`，纯闭环 `exec=12`）**：

| 指标 | V0 基线 (95% Wilson CI) | V3 精修 (95% Wilson CI) | 变化 (Bootstrap 95% CI) | 统计检验 | 结论 |
|---|---|---|---|---|---|
| **长发呆率 (`≥30` 步)** | 26.1% (6/23, `[12.6, 46.5]`) | **0.0%** (0/22, `[0.0, 14.9]`) | **-26.1 pp** (`[-43.5, -8.7]`) | **Fisher `p=0.022`** | **统计显著** |
| **起步中位步数** | 20.0 步 (IQR 11.0–31.5) | **8.0 步** (IQR 7.0–9.8) | **-60%（快 `2.5×`）** | **MWU `p=0.00004`** | **统计显著** |
| **抓起率 (`≥2` 分)** | 65.2% (15/23, `[44.9, 81.2]`) | **77.3%** (17/22, `[56.6, 89.9]`) | **+12.1 pp** (`[-14.6, +38.5]`) | Fisher `p=0.514` | 正向观测提升 |
| **入盒率 (`=3` 分)** | 52.2% (12/23, `[33.0, 70.8]`) | **63.6%** (14/22, `[43.0, 80.3]`) | **+11.5 pp** (`[-16.0, +38.5]`) | Fisher `p=0.550` | 正向观测提升 |
| **抓起后入盒 `P(入盒\|抓起)`** | 80.0% (12/15) | **82.4%** (14/17) | +2.4 pp | Fisher `p=1.000` | 收益主要来自起步与抓起 |

- **离线严格三方未见验证（10 条轨迹，586 帧）**：`Exec-12 MAE` 从 `V0 3.010° → V2 2.892° → V3 2.568° (-14.7%)`，抓取段 `wrist_roll` 降 **`-24.4%`**，`gripper` 降 **`-22.2%`**。
- **零样本语言与动态干扰边界（Exp 6，11 轮）**：仅用 2 条固定句微调的 V3，面对 4 条全新外观改写（如 *"Place the stuffed animal with black ears into the box"*）做到 **4/4 选对与抓起、3/4 入盒**；手拨移位动态干扰 **3/3 重新追踪**、训练包络内成功入盒。

<details>
<summary>展开查看起步轨迹图（Fig 2）、泛化与包络边界图（Fig 3）及前六阶段 176 轮索引</summary>

![起步展开轨迹与四场景成功率](figures/fig2_startup_and_buckets.png)

![零样本语言泛化与动态干扰包络边界](figures/fig3_generalization_and_boundary.png)

- 完整 6 阶段 176 轮记录与统计表：[docs/full_experiment_log.md](docs/full_experiment_log.md) · [benchmarks/ablation/exp5_statistical_summary.md](benchmarks/ablation/exp5_statistical_summary.md) · [docs/eval_report_v3_vs_v0.md](docs/eval_report_v3_vs_v0.md)

</details>

---

### 2. 模型侧迭代：冻结 VLM 消融与前 12 步加权损失（`Exp 8 & Exp 9`）

在完全相同的 V3 数据切分、归一化器、随机种子与 24,395 步预算下（视觉编码器始终冻结），我们在 2026-12-16 同一物理会话中进行**单卡三槽热切真机对照**（1,950 次云端推理 100% 通过 `adapter_sha256` 校验，0 次串槽）：

![Exp 8–9 模型微调对照：离线误差、四场景真机与语言机制](figures/fig4_exp8_9_three_models.png)

| 模型（`024395` Ep5.0） | 离线 `Exec-12` ↓ | 离线转向差 | 真机轮数 | 选对目标 | 抓起率 | **入盒率 (95% Wilson CI)** | 四场景宏平均 | `P(入盒\|抓起)` | 起步中位 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Exp 9 · Temporal ×2`**（前 12 步 ×2） | **2.511°** | 3.474° | 22 | **100%** (22/22) | **68.2%** (15/22) | **68.2%** (15/22, `[47.3, 83.6]`) | **65.8%** | **100%** (15/15) | 9.0 步 |
| `V3`（语言+动作联合 LoRA） | 2.568° | **3.580°** | 22 | **100%** (22/22) | 54.5% (12/22) | 45.5% (10/22, `[26.9, 65.3]`) | 44.2% | 83.3% (10/12) | **8.0 步** |
| `Exp 8 · Frozen VLM`（仅动作 LoRA） | 2.843° | 1.087° | 25 | 80.0% (20/25) | 28.0% (7/25) | 16.0% (4/25, `[6.4, 34.7]`) | 14.9% | 57.1% (4/7) | 9.0 步 |

**三条机制级结论**：
1. **离线排序与真机表现严格单调对齐**：`Temporal ×2 (2.511° / 68.2%) > V3 (2.568° / 45.5%) > Frozen VLM (2.843° / 16.0%)`；加权版显著优于冻结版（**`+52.2 pp`, Fisher `p=0.0004`**），相对同期 V3 呈强一致正向增益（**`+22.7 pp`**, 四场景三胜一平，标准位 `11/12 = 91.7%` vs `7/12`，小样本双侧 Fisher `p=0.223` 审慎表述为观测提升）。
2. **冻结 VLM 导致显著的多数类先验偏移**：联合微调模型选靶 **`44/44 (100%)`**，冻结组跌至 **`20/25 (80%, Fisher p=0.0047)`**，且全部 5 次掉靶均发生在少数类蜗牛（熊猫 `13/13 = 100%` vs 蜗牛 `7/12 = 58.3%`, **`p=0.015`**），直接印证离线 48 帧探针中 `shoulder_pan` 转向区分度暴跌 `-69.6%` 的预测。
3. **离线语言探针的“双重分离”被真机复现（`Temporal ×2` 9 轮自定义指令）**：离线显示加权版完整改写略升（`79.2% → 81.2%`）、极简短句略降（`68.8% → 58.3%`）；真机上完整改写 *"Put the black and white panda into the blue container"* 达到 **2/2 抓起（`[3, 2]`）**、含目的地短语 *"green toy into box"* 达到 **5/5 选对（`[3, 3, 1, 1, 1]`）**，而缺目的地的极简短语 *"pick up the cute panda"* 连续 **0/2 误抓蜗牛**。

<details>
<summary>展开查看 Exp 8–9 四场景逐轮得分、六关节离线误差与 9 轮语言明细链接</summary>

| 场景 | V3 (`N=22`) | Temporal ×2 (`N=22`) | Frozen VLM (`N=25`) |
|---|---|---|---|
| 熊猫 · 标准 (`bear/std`) | `4/6` `[3,3,1,3,1,3]` | **`6/6`** `[3,3,3,3,3,3]` | `2/7` `[1,3,2,3,1,1,1]` |
| 蜗牛 · 标准 (`snail/std`) | `3/6` `[1,1,1,3,3,3]` | **`5/6`** `[3,1,3,3,3,3]` | `1/7` `[0,1,1,0,1,3,0]` |
| 熊猫 · 交换 (`bear/swap`) | `1/5` `[2,2,3,1,1]` | `1/5` `[1,1,3,1,1]` | `1/6` `[2,1,1,1,1,3]` |
| 蜗牛 · 交换 (`snail/swap`) | `2/5` `[3,3,1,1,1]` | **`3/5`** `[3,3,1,3,1]` | `0/5` `[1,2,1,0,0]` |

- 离线 586 帧六关节/10 轨迹完整报告：[benchmarks/v3_three/README.md](benchmarks/v3_three/README.md)
- 真机 78 轮完整分析与统计检验：[benchmarks/v3_three/real_robot_eval.md](benchmarks/v3_three/real_robot_eval.md) · [docs/eval_report_v3_three.md](docs/eval_report_v3_three.md) · [evaluation_data/20261216_v3_three.csv](evaluation_data/20261216_v3_three.csv)

</details>

---

## 三、具身算法工程基础设施

相比仅跑通单次训练脚本，本项目完整搭建了可复现、可审计的具身算法实验体系（在**智星云 RTX 4090 24 GB** + 本地 macOS 30 Hz 控制闭环实测，均值推理 `365 ms`、端到端 RTT `469–473 ms`）：

| 工程模块 | 关键设计 | 源码位置 |
|---|---|---|
| **数据治理与零泄漏管线** | 关节运动阈值自动裁剪首尾静止段、终帧视觉质检、严格按轨迹切分并仅用训练集计算 `q02/q98`、温和 `√` 均衡采样 | [`curation/`](curation/) · [`training/prepare_v3_train_bundle.py`](training/prepare_v3_train_bundle.py) |
| **模型消融与损失工程** | 精确控制 PEFT 注入范围（128 vs 92 LoRA 模块）、padding-aware 掩码归一化时域加权 Flow Matching 损失 + 独立 CPU 单元测试 | [`training/temporal12.py`](training/temporal12.py) · [`training/prepare_v3_action_only.py`](training/prepare_v3_action_only.py) · [`training/check_temporal12.py`](training/check_temporal12.py) |
| **防串槽多 LoRA 真机热切** | 单 4B 基座挂载多套 LoRA + 独立归一化器，6 项启动门禁（切槽可逆误差 `0.00e+00`），逐动作块回传 `adapter_sha256` 校验 | [`serving/multi_lora_ab_server.py`](serving/multi_lora_ab_server.py) |
| **安全闭环与统计复现套件** | 30 Hz 限幅与超前/滞后自动刹停、零 `scipy` 依赖的 Wilson/Bootstrap/Fisher/McNemar/MWU 统计脚本、254 轮交互式看板、13 项 CPU 单测 | [`robot_eval/`](robot_eval/) · [`analysis/`](analysis/) · [`dashboard/app.py`](dashboard/app.py) · [`tests/`](tests/) |

---

## 四、当前边界与下一步研究方向

基于 254 轮真机失败归因与离线分关节误差，剩余瓶颈高度聚焦：

1. **交换位熊猫（`bear/swap`）为三模型共同硬骨头（入盒率均 ≤20%）**，且离线分析显示时间加权对夹爪误差改善最小（`-0.35%`）→ 下一步验证 **Temporal ×2 + 关节（`wrist_roll`, `gripper`）联合加权**，并定向补采 15–20 条交换位熊猫旋腕样本；
2. **缺目的地极简口语指令敏感**（`pick up the cute panda` 误抓蜗牛 `0/2`）→ 训练期加入在线英文同义改写与短句增强，并在同一摆位对三模型做配对语言测试；
3. **动态抗干扰反应延迟（端到端 `~0.87s`）** → 对比 10 / 6 / 4 步流匹配降噪加速、引入异步动作块预测（RTC）并补采 DAgger 抬臂纠偏示范。

---

## 五、一键复现与完整文档索引

全部 **254 轮脱敏真机数据**与离线基准均随仓库分发，仅需 `numpy` + `pillow`，无需 GPU 即可 10 秒完成全量统计重算与 4 张论文图复现：

```bash
pip install -r requirements.txt
make verify      # 运行 13 项 CPU 单元测试 + 重算 Exp 1–9 全部统计 + 再生 4 张论文图 + 校验 254 轮看板
make dashboard   # 启动本地零依赖交互式评测看板（http://127.0.0.1:8080）
```

| 你想看什么 | 直达链接 |
|---|---|
| 原完整详版 README（含全量表格与展开明细） | [README.md](README.md) · [README_EN.md](README_EN.md) |
| 前六阶段（V0 → V2 → V3，176 轮）实验日志与统计 | [docs/full_experiment_log.md](docs/full_experiment_log.md) · [benchmarks/ablation/exp5_statistical_summary.md](benchmarks/ablation/exp5_statistical_summary.md) |
| Exp 8–9（冻结 VLM & 前 12 步加权）离线 + 真机报告 | [benchmarks/v3_three/README.md](benchmarks/v3_three/README.md) · [benchmarks/v3_three/real_robot_eval.md](benchmarks/v3_three/real_robot_eval.md) · [docs/eval_report_v3_three.md](docs/eval_report_v3_three.md) |
| 原始脱敏评测数据（176 轮 JSONL + 78 轮 CSV） | [evaluation_data/anonymized_results.jsonl](evaluation_data/anonymized_results.jsonl) · [evaluation_data/20261216_v3_three.csv](evaluation_data/20261216_v3_three.csv) |

---

## 致谢

基座模型与训练框架基于 [HuggingFace LeRobot](https://github.com/huggingface/lerobot)（Apache-2.0）与 `lerobot/pi05_base`；数据清洗管线、时域加权损失、单基座多 LoRA 热切服务、macOS 安全闭环脚本、统计基准与交互看板均为本项目独立设计与实现。
