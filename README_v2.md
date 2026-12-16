# so101-pi05-lora

**中文** | [English](README_EN.md)

面向双摄 6-DoF 机械臂（SO-101）的 **`π0.5` LoRA 微调与真机闭环评测**：覆盖**真机自采、筛选清洗、定向补采与均衡采样**、**语言侧冻结消融**、**前 12 步损失加权**以及**零样本泛化与动态抗干扰实测**，完整走通“真机瓶颈诊断 → 假设提出 → 数据/模型迭代 → 离线与真机闭环验证”的算法闭环。

> **196 条自采精修示范 · 累计 254 轮真机闭环实测（165 轮数据迭代 + 69 轮三模型热切 + 20 轮泛化与抗干扰）· 单卡 RTX 4090 (LoRA 30.3 MB) · 全量数据/权重/复现脚本开源**

[![SO-101 π0.5 真机双摄纯闭环四宫格演示](figures/v3_real_robot_4grid.gif)](figures/so101_pi05_showcase_52s.mp4)

<sub>纯闭环执行（<code>exec=12</code>，无开环预展开，4× 展示）· 点击查看 <a href="figures/so101_pi05_showcase_52s.mp4">52 秒双摄与 30 Hz 关节遥测完整视频</a> · <a href="figures/v3_real_robot_4grid.mp4">高清四宫格 MP4</a> · <a href="figures/so101_replay.mp4">起步对比与动态追踪</a></sub>

| 公开资源&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 说明 |
|:---|:---|
| **自采精修数据集（LeRobot v3.0）** | [`gloriaHM/so101-pi05-datacentric-v3`](https://huggingface.co/datasets/gloriaHM/so101-pi05-datacentric-v3)（SO-101 真机自采清洗，196 条示范，43,904 帧，裁剪 23.2% 首尾静止帧） |
| **最优权重 · `Exp 9 Temporal ×2`** | [`gloriaHM/so101-pi05-lora-v3-temporal12`](https://huggingface.co/gloriaHM/so101-pi05-lora-v3-temporal12)（`30.3 MB`，前 12 步加权 ×2，真机 68.2% 入盒） |
| **联合微调基线 · `V3`** | [`gloriaHM/so101-pi05-lora-v3`](https://huggingface.co/gloriaHM/so101-pi05-lora-v3)（`30.3 MB`，附零泄漏 `train-only q02/q98` 归一化器） |

---

## 项目目标

在双摄（侧视 + 腕部）观测下，根据英文指令在四种目标与摆位组合中选对玩具、抓起并放入蓝盒：

| 场景&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 目标物体&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 桌面摆位&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 语言指令 |
|:---|:---|:---|:---|
| **Case&nbsp;1 (`bear/std`)** | 熊猫 | 标准摆位 | `Pick up the bear and place it into the box` |
| **Case&nbsp;2 (`snail/std`)** | 绿蜗牛 | 标准摆位 | `Pick up the snail and place it into the box` |
| **Case&nbsp;3 (`bear/swap`)** | 熊猫 | 交换摆位 | `Pick up the bear and place it into the box` |
| **Case&nbsp;4 (`snail/swap`)** | 绿蜗牛 | 交换摆位 | `Pick up the snail and place it into the box` |

---

## 围绕四个核心问题

| 问题&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 做法 | 核心结果（附真机测试轮数） |
|:---|:---|:---|
| [① 什么样的数据该保留？](#q1) | 终帧筛选剔除 7 条异常 + 裁去 23.2% 静止帧 + 零泄漏 `q02/q98` | 保留 196/203 条；45 轮主对照长发呆 `26.1% → 0%`，起步 `20 → 8` 步 |
| [② 下一批该采什么？](#q2) | 按 V2 旋腕失败日志补采 59 条旋腕样本 + 温和 `√` 四场景均衡采样 | 45 轮主对照抓起 `65.2% → 77.3%`，入盒 `52.2% → 63.6%` |
| [③ 只微调动作侧够吗？](#q3) | 在视觉原冻结基础上再冻结语言侧（即冻结整个 VLM），仅训动作 LoRA | 69 轮三槽热切入盒跌至 `16.0%`（4/25），蜗牛选对率掉到 `7/12` |
| [④ 预测 50 步只走 12 步怎么训？](#q4) | 训练损失中将前 12 步权重加倍（`2×`），验证与推理不变 | 离线 10/10 轨迹降误差；69 轮热切入盒 `45.5% → 68.2%`（15/22） |

---

## 一、数据侧：自采、清洗、补采与均衡采样（V0 → V3）

累计完成 **165 轮**数据侧探索与真机闭环对照（含 Exp 1–4 探索与 V2 对照 120 轮、Exp 5 V3 vs V0 主对照 45 轮）：

<a id="q1"></a>

**① 真机自采、异常筛选与口径统一（V0 → V2）**
- 使用 SO-101 双摄主从遥操作自采两批共 203 条示范（覆盖标准/交换双摆位与熊猫/蜗牛双目标）；早期开环预展开（`unfold=50`）掩盖了基线起步卡顿，后续统一为**纯闭环（`exec=12`, 30 Hz）**评测。
- 结合侧视终帧拼图与异常标记筛选 203 条原始轨迹，剔除 7 条失败/异常示范（并人工复核找回首版 V1 误删的 13 条），最终保留 **196 条**；同步自动裁剪 23.2% 首尾静止帧，按整条轨迹切分并仅用训练集计算 `q02/q98`。
- 在 45 轮主对照中，起步长发呆清零（`26.1% → 0%`, Fisher `p=0.022`），起步中位数快 `2.5×`（`20 → 8` 步, MWU `p<0.001`）。

<a id="q2"></a>

**② 失败归因、定向补采与均衡采样（V2 → V3）**
- 回看 V2 的 22 轮真机遥测：腕部正旋超 `+60°` 的 6 轮全未入盒（`0/6`），其余 16 轮入盒 `7/16`。
- 据此定向补采 59 条大角度旋腕示范（共 196 条），并在训练期改用**温和 `√` 四场景均衡采样**避免单场景过拟合；第二批留出的 6 条未见轨迹误差从 `3.289°` 降至 **`2.769°`**，抓取旋腕误差降 **`24.4%`**。

![V0 到 V3 数据迭代对比](figures/fig1_v0_v2_v3_evolution.png)

| 版本&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 数据与采样&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `Exec-12`&nbsp;↓ | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;起步中位 | 长发呆 | 抓起 | 入盒 |
|:---|:---|---:|---:|---:|---:|---:|
| V0&nbsp;基线 | 143&nbsp;条原始&nbsp;(均采) | 3.010° | 20&nbsp;步 | 6/23&nbsp;(26.1%) | 15/23&nbsp;(65.2%) | 12/23&nbsp;(52.2%) |
| V2&nbsp;清洗 | 137&nbsp;条清洗&nbsp;(均采) | 2.892° | **7&nbsp;步** | **0/22&nbsp;(0%)** | 11/22&nbsp;(50.0%) | 7/22&nbsp;(31.8%) |
| **V3&nbsp;补采** | **196&nbsp;条精修&nbsp;(`√`&nbsp;均衡)** | **2.568°** | **8&nbsp;步** | **0/22&nbsp;(0%)** | **17/22&nbsp;(77.3%)** | **14/22&nbsp;(63.6%)** |

<sub>注：V2 为 12/14 同日 44 轮对照（同日 V0 入盒 7/22），V3 为 12/15 同日 45 轮主对照；详见 [前六阶段日志](docs/full_experiment_log.md) · [Exp 5 统计检验](benchmarks/ablation/exp5_statistical_summary.md)。</sub>

---

## 二、模型侧：语言侧冻结消融与前 12 步损失加权（Exp 8–9）

固定同一套 196 条数据、归一化器、`√` 均衡采样与 24,395 步训练预算，12 月 16 日在单张 RTX 4090 上三槽热切完成 **69 轮**标准指令真机对照（1,950 次调用哈希全校验，0 串槽，均延迟 `365 ms`）。

<a id="q3"></a>

**③ 冻结语言侧消融（Exp 8 · 视觉原冻结 + 语言冻结 = 冻结整个 VLM）**
- 原版 V3 已冻结视觉编码器，LoRA 同时微调语言模型与动作专家（`755 万`可训练参数）；本实验进一步去掉语言侧 36 个 LoRA 模块，将语言侧也冻结（即**视觉 + 语言整个 VLM 骨干全部冻结**，仅从基座重训动作专家 LoRA，`571 万`参数，减少 24.4%）。
- 离线动作误差从推理期置零的 `4.493°` 恢复至 `2.843°`，但换目标时的肩部转向差仍跌去 **70%**（`3.58° → 1.09°`）；25 轮真机实测中熊猫选对 `13/13`，蜗牛掉到 **`7/12`**（`p=0.015`），入盒仅 **`16.0%`（4/25）**，说明仅微调动作侧不足以支撑跨目标语言条件化。

<a id="q4"></a>

**④ 前 12 步损失加权（Exp 9 · Temporal ×2）**
- 模型每次预测 50 步、真机只走前 12 步；保持视觉冻结与语言+动作联合 LoRA 不变，仅在训练损失中将前 12 步 Flow Matching 权重设为 `2×`（占比 `24.0% → 38.7%`），验证与推理不变。
- 离线 **10/10 条未见轨迹、6/6 关节**误差全部下降且完整 50 步不退化（`4.928°`）；同日 69 轮对照中入盒 **`15/22`（68.2%）**，较同期 V3 的 `10/22`（45.5%）多入盒 5 次（`+22.7 pp`，小样本 `p=0.223`），标准摆位达 **`11/12`（91.7%）**，抓起后入盒 **`15/15`（100%）**。

![Exp 8–9 三模型对比](figures/fig4_exp8_9_three_models.png)

| 模型&nbsp;(12/16&nbsp;同期&nbsp;69&nbsp;轮)&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | `Exec-12`&nbsp;↓ | 选对目标 | 抓起 | 入盒&nbsp;(宏平均) | 抓起后入盒 |
|:---|---:|---:|---:|---:|---:|
| 冻结语言侧&nbsp;(Frozen&nbsp;VLM) | 2.843° | 20/25&nbsp;(80.0%) | 7/25&nbsp;(28.0%) | 4/25·16.0%&nbsp;(14.9%) | 4/7&nbsp;(57.1%) |
| V3&nbsp;同期基线 | 2.568° | 22/22&nbsp;(100%) | 12/22&nbsp;(54.5%) | 10/22·45.5%&nbsp;(44.2%) | 10/12&nbsp;(83.3%) |
| **Temporal&nbsp;×2** | **2.511°** | **22/22&nbsp;(100%)** | **15/22&nbsp;(68.2%)** | **15/22·68.2%&nbsp;(65.8%)** | **15/15&nbsp;(100%)** |

<sub>注：Temporal ×2 相对冻结语言侧 `p=0.0004`；详见 [离线 586 帧报告](benchmarks/v3_three/README.md) · [真机 78 轮报告](benchmarks/v3_three/real_robot_eval.md)。</sub>

---

## 三、泛化性与动态抗干扰验证（Exp 6 & Exp 9，共 20 轮真机）

除四场景标准指令外，进一步在真机上完成 **20 轮**专项泛化与闭环抗干扰验证（Exp 6 11 轮 + Exp 9 自定义指令 9 轮），并配合 48 帧同图换指令离线探针定位边界：

- **零样本未见语言指令（17 轮真机）**：使用训练集中从未出现的外观描述（如 `green toy`、`black and white panda`、`stuffed animal with black ears`），**完整改写句**在 V3（4/4 抓起、3/4 入盒）与 Temporal ×2（2/2 抓起、1/2 入盒）上实现 **6/6 全部抓起**；**极简短语**在保留目标框时仍能准确选对（`green toy into box` 6/6 选对），但去掉目标框后（`pick up the cute panda`）在 Temporal ×2 上 0/2 误抓蜗牛，与离线探针中极简短句接近率下降（`68.8% → 58.3%`）一致。
- **中途手拨动态抗干扰（3 轮真机，V3）**：机械臂趋近目标中途人工手拨移位，**3/3 轮重新转向追踪新目标**；移位后仍在训练集关节包络内时直接重新对准入盒（1/3），越出训练旋腕上限（`+63.9°`）时可追上但边缘易滑脱。

![零样本语言泛化与动态干扰包络边界](figures/fig3_generalization_and_boundary.png)

| 验证维度&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 模型 | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;真机轮数 | 核心表现 | 能力边界 |
|:---|:---|---:|:---|:---|
| **未见完整改写句** | V3&nbsp;+&nbsp;Temporal&nbsp;×2 | 6&nbsp;轮 | **6/6 选对且抓起**，4/6 入盒（含仅凭 `black ears` 描述入盒） | 依赖较完整的“抓取 + 入盒”语境 |
| **极简短语** | V3&nbsp;+&nbsp;Temporal&nbsp;×2 | 11&nbsp;轮 | 含目标框短语 `green toy into box` **6/6 选对**（2/6 入盒）；缺目标框 `pick up the cute panda` V3 2/3 抓起、Temporal ×2 0/2 | 缺失目标框语义时易受目标先验干扰 |
| **中途手拨动态干扰** | V3 | 3&nbsp;轮 | **3/3 重新追踪**，2/3 抓起，1/3 入盒 | 包络内可闭环入盒，旋腕越出训练上限（`+63.9°`）易滑脱 |

> **全量真机验证规模汇总（累计 254 轮闭环实测）**：数据侧探索与主对照 **165 轮**（Exp 1–4 120 轮 + Exp 5 V3 vs V0 45 轮）+ 模型侧三槽热切对照 **69 轮**（Exp 8–9）+ 泛化性与动态抗干扰 **20 轮**（Exp 6 11 轮 + Exp 9 自定义指令 9 轮）。全部 254 轮原始打分与逐轮日志均随仓库开源，可在第六节展开查阅。

---

## 四、存在问题与下一步计划

| 问题&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 当前现象 | 下一步计划 |
|:---|:---|:---|
| **交换位熊猫难抓** | 三组入盒率均 ≤20%，时间加权对夹爪误差改善微弱（`-0.35%`） | 测试 **Temporal ×2 + 旋腕/夹爪联合加权**，并定向补采交换位熊猫样本 |
| **极简短语敏感** | 缺目标框短句 `pick up the cute panda` 在 Temporal ×2 上误抓蜗牛（0/2） | 训练期加入英文同义改写与短句增强，同摆位三模型配对复测 |
| **动态响应延迟** | 端到端反应周期约 `0.87 s`，大幅移位易越出训练包络（`w_roll > +63.9°`） | 对比 4–6 步流匹配采样加速、异步动作块预测（RTC）及 DAgger 纠偏数据 |

---

## 五、一键复现与目录结构

全部 **254 轮脱敏真机数据**与离线基准均随仓库分发，仅需 `numpy` + `pillow`，无需 GPU 即可复算全部统计并重绘 4 张论文图：

```bash
pip install -r requirements.txt   # 仅需 numpy + pillow

make reproduce   # 从 evaluation_data/ 重算 Exp 1–9 全部统计并重新生成 4 张图
make test        # 运行 13 项 CPU 单元测试（归一化、零泄漏切分、多 LoRA 切换隔离、统计检验）
make dashboard   # 启动本地零依赖 254 轮交互式评测看板（http://127.0.0.1:8080）
make verify      # 一次性运行全部单测 + 全量复现 + 语法与看板自检
```

- **训练与真机部署入口**：训练配置见 [v3_train_config.example.json](training/configs/v3_train_config.example.json)、前 12 步加权见 [temporal12.py](training/temporal12.py)、冻结语言侧方案见 [docs/v3_action_only.md](docs/v3_action_only.md)；云端单卡多 LoRA 热切服务见 [multi_lora_ab_server.py](serving/multi_lora_ab_server.py)，本地 30 Hz 安全闭环脚本见 [so101_closed_loop_harness.py](robot_eval/so101_closed_loop_harness.py)（完整环境与运行指南见 [docs/reproduction.md](docs/reproduction.md)）。

```text
so101-pi05-lora/
├── README.md / README_EN.md           # 中英双语说明
├── Makefile / requirements.txt / environment.yml
├── curation/                          # 静止帧自动裁剪、终帧视觉质检与跨批合并
├── training/                          # 零泄漏 q02/q98 打包、均衡采样、V3 微调、冻结语言侧与 Temporal ×2 损失
├── serving/                           # 单卡多 LoRA 毫秒热切服务（6 项门禁 + 逐块 SHA256 核验）
├── robot_eval/                        # macOS 30 Hz 安全闭环评测、限幅刹停与结构化打分
├── analysis/                          # Wilson/Bootstrap/Fisher/McNemar 统计检验与 4 张学术图渲染
├── evaluation_data/                   # 254 轮脱敏真机日志（Exp 1–6 JSONL + Exp 8–9 CSV + 起步轨迹）
├── benchmarks/                        # make reproduce 生成的消融、泛化、延迟与三模型统计 JSON/报告
├── figures/                           # 四宫格 GIF、52s 遥测视频与 4 张论文级对比图
├── dashboard/app.py                   # 零依赖本地交互式 254 轮评测看板
├── tests/                             # 归一化、数据泄漏、LoRA 热切与统计单元测试（13 项）
└── docs/                              # 分阶段实验详录、V2/V3 与三模型完整对照报告
```

---

## 六、详细测试记录（按需展开）

> **统一真机打分口径**：`0` = 选错目标 / 偏离；`1` = 选对目标未抓起；`2` = 抓起未入盒；`3` = 抓起并成功放入蓝盒。**长发呆**：起步时前 5 轴任一关节首次移动 ≥ `10°` 超过 `30` 步（≥ 1 秒）。

<details>
<summary>1. 前六阶段真机评测汇总（Exp 1–6，累计 176 轮）</summary>

| 阶段 | 模型 | 轮数 | 选对 / 抓起 / 入盒 | 起步中位 | 长发呆率 | 说明 |
|---|---|---:|---|---:|---:|---|
| **Exp 1** | `V1_trueq (014030)` | 20 | 100% / 55.0% / 35.0% | **11.0 步** | **0%** (0/20) | `core_ab`（带 `unfold=50`）；去静止帧清零发呆，但误删 13 条有效示范 |
| **Exp 1** | `V0 (021505)` | 20 | 100% / 60.0% / 60.0% | 22.0 步 | 40.0% (8/20) | 同批对照；发现 `unfold=50` 会掩盖起步发呆 |
| **Exp 2** | `V1_trueq (008753 Ep3.1)` | 9 | 100% / 44.4% / 33.3% | 8.0 步 | 0% (0/9) | `quick_ep3`；确认单步 `eval_loss` 最低点非真机最优 |
| **Exp 2** | `V0 (021505)` | 3 | 100% / 100% / 33.3% | 68.0 步 | 66.7% (2/3) | 关掉 `unfold=50` 后暴露 V0 起步卡顿，此后统一纯闭环 |
| **Exp 3** | `V1_trueq (014030)` | 12 | 100% / 33.3% / 25.0% | **10.0 步** | **0%** (0/12) | `pure_cl_r25`（纯闭环 `exec=12`）；抓起低于 V0，促成恢复 13 条示范 |
| **Exp 3** | `V0 (021505)` | 12 | 100% / 66.7% / 50.0% | 23.0 步 | 16.7% (2/12) | 同批对照 |
| **Exp 4** | `V2 (019206)` | 22 | 100% / 50.0% / 31.8% | **7.0 步** | **0%** (0/22) | 137 条 + `q02/q98`；抓起反超 +9.1 pp、零发呆，日志暴露大角度旋腕短板 |
| **Exp 4** | `V0 (021505)` | 22 | 95.5% / 40.9% / 31.8% | 19.5 步 | 27.3% (6/22) | 同批对照（[V2 vs V0 报告](docs/eval_report_v2_vs_v0.md)） |
| **Exp 5** | **`V3 (024395)`** | 22 | **100% / 77.3% / 63.6%** | **8.0 步** | **0%** (0/22) | 196 条（+59 条旋腕补采）+ 温和 `√` 均衡；三项反超 V0，`snail/swap` 6/6 全入盒 |
| **Exp 5** | `V0 (021505)` | 23 | 100% / 65.2% / 52.2% | 20.0 步 | 26.1% (6/23) | 同批对照（[V3 vs V0 报告](docs/eval_report_v3_vs_v0.md)） |
| **Exp 6a** | `V3 (024395)` | 8 | 87.5% / 75.0% / 37.5% | 9.5 步 | 0% (0/8) | 零样本未见语言指令；4 句完整改写 100% 抓起、75% 入盒 |
| **Exp 6b** | `V3 (024395)` | 3 | 100% / 66.7% / 33.3% | 5.0 步 | 0% (0/3) | 中途手拨移位动态抗干扰；3/3 追踪，包络内入盒 |

原始 176 轮脱敏日志：[evaluation_data/anonymized_results.jsonl](evaluation_data/anonymized_results.jsonl)

</details>

<details>
<summary>2. Exp 5 四场景明细与起步轨迹图（V3 vs V0，45 轮纯闭环）</summary>

![起步展开轨迹与四场景成功率](figures/fig2_startup_and_buckets.png)

| 场景 (`目标 / 摆位`) | 模型 | 轮数 | 选对 / 抓起 / 入盒 | 起步中位 | 长发呆 | 逐轮打分 |
|---|---|---:|---|---:|---:|---|
| `bear / std` | **V3 (`024395`)** | 5 | 100% / **80%** / 40% | **7.0 步** | 0/5 | `[3, 3, 1, 2, 2]` |
| `bear / std` | V0 (`021505`) | 5 | 100% / 40% / 40% | 19.0 步 | 0/5 | `[3, 3, 1, 1, 1]` |
| `bear / swap` | **V3 (`024395`)** | 6 | 100% / 50% / **50%** | **7.5 步** | 0/6 | `[1, 3, 1, 3, 1, 3]` |
| `bear / swap` | V0 (`021505`) | 6 | 100% / 83% / 50% | 8.0 步 | 2/6 | `[2, 3, 3, 3, 1, 2]` |
| `snail / std` | **V3 (`024395`)** | 5 | 100% / **80%** / **60%** | **8.0 步** | 0/5 | `[3, 1, 3, 2, 3]` |
| `snail / std` | V0 (`021505`) | 6 | 100% / 67% / 50% | 20.0 步 | 1/6 | `[1, 3, 3, 1, 2, 3]` |
| `snail / swap` | **V3 (`024395`)** | 6 | 100% / **100%** / **100%** | **7.5 步** | 0/6 | `[3, 3, 3, 3, 3, 3]` |
| `snail / swap` | V0 (`021505`) | 6 | 100% / 67% / 67% | 31.5 步 | 3/6 | `[1, 3, 3, 1, 3, 3]` |

</details>

<details>
<summary>3. Exp 6 零样本语言泛化（8 轮）与动态抗干扰（3 轮）明细</summary>

| 测试项 | # | 指令或扰动情况 | 得分 | 起步 | 实测现象 |
|---|---:|---|---:|---:|---|
| 语言泛化 | 1 | `"Grab the green toy and drop it in the blue box"` | **3** | 12 步 | 未提 `snail`，抓起绿蜗牛入盒 |
| 语言泛化 | 2 | `"Put the black and white panda into the blue container"` | **3** | 5 步 | 未提 `bear`，抓起熊猫入盒 |
| 语言泛化 | 3 | `"Move the little green animal inside the square box"` | **2** | 6 步 | 准确选中并抓起绿蜗牛 |
| 语言泛化 | 4 | `"Place the stuffed animal with black ears into the box"` | **3** | 11 步 | 仅凭“黑耳朵”外观描述抓起入盒 |
| 语言泛化 | 5 | `"green toy into box"`（极简短语） | 1 | 8 步 | 移至绿蜗牛上方未抓稳 |
| 语言泛化 | 6–8 | `"pick up the cute panda"`（3 轮，未说进盒） | `0, 2, 2` | `12, 12, 7 步` | 2/3 轮抓起熊猫并保持抓持 |
| 动态干扰 | 1 | `snail/swap` 中途手拨（峰值 `pan=+22.4°, w_roll=+85.2°`） | 2 | 5 步 | 追上抓起，超出训练包络（`+63.9°`）搬运滑脱 |
| 动态干扰 | 2 | `snail/swap` 中途手拨（峰值 `pan=+24.0°, w_roll=+78.3°`） | 1 | 6 步 | 追向新位置，边缘蹭偏 |
| 动态干扰 | 3 | `snail/swap` 中途手拨（峰值 `pan=+14.1°, w_roll=-23.0°`） | **3** | 5 步 | 移位后仍在训练包络内，**重新对准入盒** |

</details>

<details>
<summary>4. Exp 8–9 离线 586 帧六关节误差与 48 帧语言探针明细</summary>

**六关节误差**（每格为 `Exec-12 / Grasp-12`，前五轴以度计，夹爪为开合刻度）：

| 关节 | V3 | 冻结语言侧 | Temporal ×2 |
|---|---:|---:|---:|
| 肩部转向 (`pan`) | 1.244 / 1.187 | 1.349 / 1.238 | **1.223 / 1.170** |
| 肩部抬升 (`lift`) | 3.084 / 2.488 | 3.462 / 2.844 | **3.011 / 2.430** |
| 肘部弯曲 (`elbow`) | 3.177 / 2.807 | 3.521 / 3.152 | **3.083 / 2.734** |
| 腕部弯曲 (`w_flex`) | 2.457 / 2.520 | 2.641 / 2.684 | **2.385 / 2.442** |
| 腕部旋转 (`w_roll`) | 2.044 / 2.036 | 2.254 / 2.201 | **1.986 / 1.979** |
| 夹爪 (`grip`) | 3.399 / 3.980 | 3.834 / 4.483 | **3.378 / 3.966** |

**48 帧同图换指令探针**（每场景 12 帧，固定画面与状态，只换指令）：

| 指标 | V3 | 冻结语言侧 | Temporal ×2 |
|---|---:|---:|---:|
| 原句 `Exec-12` MAE ↓ | 2.775° | 3.124° | **2.723°** |
| 完整改写 `Exec-12` MAE ↓ | 2.774° | 3.224° | **2.749°** |
| 极简短句 `Exec-12` MAE ↓ | 2.690° | 2.991° | **2.651°** |
| 两目标 50 步 `shoulder_pan` 转向差 | **3.580°** | 1.087° (-69.6%) | 3.474° |
| 完整改写更接近正确原句比例 | 79.2% | 70.8% | **81.2%** |
| 极简短句更接近正确原句比例 | **68.8%** | 62.5% | 58.3% |

完整 10 轨迹逐条对比：[benchmarks/v3_three/README.md](benchmarks/v3_three/README.md)

</details>

<details>
<summary>5. Exp 8–9 真机四场景逐轮得分（69 轮）与自定义指令（9 轮）明细</summary>

**标准指令 69 轮（2026-12-16，单卡三槽热切，1,950 次调用哈希全校验，0 串槽）**：

| 场景 | V3 (`N=22`, 均延迟 `367 ms`) | Temporal ×2 (`N=22`, 均延迟 `365 ms`) | 冻结语言侧 (`N=25`, 均延迟 `364 ms`) |
|---|---|---|---|
| 熊猫 · 标准 (`bear/std`) | `4/6` `[3, 3, 1, 3, 1, 3]` | **`6/6`** `[3, 3, 3, 3, 3, 3]` | `2/7` `[1, 3, 2, 3, 1, 1, 1]` |
| 蜗牛 · 标准 (`snail/std`) | `3/6` `[1, 1, 1, 3, 3, 3]` | **`5/6`** `[3, 1, 3, 3, 3, 3]` | `1/7` `[0, 1, 1, 0, 1, 3, 0]` |
| 熊猫 · 交换 (`bear/swap`) | `1/5` `[2, 2, 3, 1, 1]` | `1/5` `[1, 1, 3, 1, 1]` | `1/6` `[2, 1, 1, 1, 1, 3]` |
| 蜗牛 · 交换 (`snail/swap`) | `2/5` `[3, 3, 1, 1, 1]` | **`3/5`** `[3, 3, 1, 3, 1]` | `0/5` `[1, 2, 1, 0, 0]` |

**自定义指令 9 轮（仅 `Temporal ×2`，标准摆位）**：

| 编号 | 实际指令 | 逐轮得分 | 选对 | 抓起 | 入盒 | 实测备注 |
|---|---|---|---:|---:|---:|---|
| R70–71 | `pick up the cute panda` | `0, 0` | 0/2 | 0/2 | 0/2 | 两次均误抓蜗牛 |
| R72–76 | `green toy into box` | `3, 3, 1, 1, 1` | 5/5 | 2/5 | 2/5 | 均对准绿蜗牛，2 次入盒 |
| R77–78 | `Put the black and white panda into the blue container` | `3, 2` | 2/2 | 2/2 | 1/2 | 两次均抓起熊猫，1 次入盒 |

完整 78 轮原始 CSV 与统计检验：[evaluation_data/20261216_v3_three.csv](evaluation_data/20261216_v3_three.csv) · [benchmarks/v3_three/real_robot_eval.md](benchmarks/v3_three/real_robot_eval.md) · [docs/eval_report_v3_three.md](docs/eval_report_v3_three.md)

</details>

---

## 致谢

基座模型与训练框架基于 [HuggingFace LeRobot](https://github.com/huggingface/lerobot)（Apache-2.0）与 `lerobot/pi05_base`；其余数据清洗、前 12 步损失加权、单卡多 LoRA 热切服务、macOS 安全闭环脚本、统计基准与交互看板均为本项目独立实现。
