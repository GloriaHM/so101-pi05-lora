# V3 对照实验 · 冻结视觉语言骨干

目标是判断动作侧 LoRA 在整个训练过程中适配固定的视觉语言特征后，能否追平 V3。两组都从原始 π0.5 出发，推理时都读取双摄和语言指令。

| 组别 | 语言侧 LoRA | 动作侧 LoRA | 前 12 步 MAE |
|---|---|---|---:|
| V3 联合训练 | 训练并保留 | 训练 | 2.568° |
| V3 推理期置零 | 训练后置零 | 沿用联合训练权重 | 4.493° |
| V3 Action Only（Frozen VLM） | 从未添加 | 从基座重新训练 | 2.843°（真机入盒 16.0%） |

前两行来自已有离线评测。第三行是本次实验。两种训练方式的可训练参数量不同，分别为 7,554,048 和 5,710,848。两组都冻结视觉编码器，动作侧均用秩 16 的 LoRA。

## 在原 V3 训练环境运行

在仓库根目录执行。将 V3_DIR 指向原训练目录，保留原始数据、基座、READY.json、train_config.json 以及 model/checkpoints/024395。沿用 V3 的 LeRobot、PEFT 和 CUDA 版本以及缓存设置。仅有本地备份的权重不足以启动训练。

```bash
export V3_DIR=./outputs/so101_v3
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PYTHON=/path/to/lerobot-env/bin/python
"$PYTHON" training/prepare_v3_action_only.py "$V3_DIR/train_config.json" "$V3_DIR/action_only.json"
```

生成器保留数据切分、训练集归一化、采样、优化器、种子 1000 和 24,395 步预算。它只改变训练范围、任务名和输出目录，已有配置不会被覆盖。确认 GPU 可用后启动训练。

```bash
"$PYTHON" -u training/train_pi05_lora_v3.py --config_path="$V3_DIR/action_only.json"
```

训练开始前应输出 `Frozen VLM verified: 92 action layers, 5710848 trainable parameters`。若不一致，先检查训练环境和 PEFT 模块匹配。模型保存在原目录下的 `model_action_only/`。

## 离线对比与真机复核

```bash
"$PYTHON" analysis/eval_v3_action_only.py "$V3_DIR"
```

评测脚本核对两组归一化器，使用同一批 10 条未见轨迹、586 帧、步幅 4、批大小 8 和随机种子 42。输出 `model_action_only/v3_vs_action_only.json`。先检查完整版是否复现 2.568°，如有偏差先核查环境。按轨迹比较前 12 步、抓取段、旋腕、夹爪误差，避免将同一轨迹中的帧当成独立试验。

后续单独复测语言条件和真机表现。保持相同摆位，分别切换目标、使用原句和外观改写，再交换两件玩具的位置。两种模型交替先后顺序，每组记录选对率、选对后抓起率、入盒率和起步步数。离线输出距离无法替代真机选对率。
