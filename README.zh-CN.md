# SparseOPD

[English](README.md) · [论文](https://github.com/ACEEE-1222/sparseOPD-paper)

**Learn from Your Better Self: On-Policy Recovery for Sparse Language Models**

SparseOPD 用于恢复语言模型转换为稀疏注意力后的推理和代码生成能力。当前稀疏学生生成轨迹，冻结的稠密教师在相同前缀上提供下一 token 的分布监督。学生每训练 20 步重新生成轨迹，让训练状态随模型更新。

![稠密状态蒸馏与 SparseOPD](docs/assets/method.png)

代码支持 Qwen3-4B、Qwen3-14B 和 Ministral-3-14B-Reasoning-2512，覆盖主实验及 OPD-CE 变体。

| 方法 | 轨迹来源 | 监督信号 |
|---|---|---|
| `ce` | 固定稠密教师轨迹 | 采样得到的目标 token |
| `fkl` | 固定稠密教师轨迹 | Forward KL |
| `opd_ce` | 当前稀疏学生 | 稠密教师 argmax |
| `opd_fkl` | 当前稀疏学生 | Forward KL |
| `opd_rkl` | 当前稀疏学生 | Token-level reverse KL |

KL 在教师与学生各自 top-64 token 的并集及一个尾部概率事件上计算。

## 安装

使用 Python 3.12，并安装与显卡匹配的 CUDA 版 PyTorch。

```bash
git clone https://github.com/ACEEE-1222/sparseOPD.git
cd sparseOPD
python -m venv .venv
source .venv/bin/activate
pip install torch
pip install -e '.[qwen,data,test]'
```

Ministral 使用独立环境，安装命令为 `pip install -e '.[ministral,data,test]'`。Qwen 对应 Transformers 4.57.6；Ministral 对应 Transformers 5.5.4、mistral-common 1.11.6，并使用原生 Tekken 分词器和聊天编码。

CUDA prefill 使用 PyTorch FlexAttention 执行紧凑 block 路由。安装 `Block-Sparse-Attention` 并将 `attention.prefill_backend` 设为 `block_sparse` 可使用原 CUDA 内核。缓存 decode 使用相同的 block 选择规则和 PyTorch 注意力实现。小型 CPU 示例可将 `attention.prefill_backend` 与 `attention.decode_backend` 均设为 `reference`。CUDA 训练使用 BF16 计算、FP32 可训练主权重、梯度检查点及多卡 FSDP。

## 数据准备

输入采用 JSONL。每行包含聊天提示和稠密教师的回答，或对应 token IDs：

```json
{"id":"problem-1","source":"reasoning","messages":[{"role":"user","content":"Solve ..."}],"response":"..."}
```

编码后的字段为 `prompt_ids`、`response_ids`。为不同模型准备数据时，保留完整的提示消息及 system message。

训练池包含 1,404 条推理轨迹、420 条长上下文 replay 轨迹、1,376 条代码轨迹，目标 response-token 比例为 40% / 25% / 35%。按论文的数据选择准备三个来源池：

- 推理：OpenMathReasoning、AIME 2024–2025、HMMT 2024–2025。
- Replay：RULER 风格的合成提示，以及 HotpotQA、2WikiMultiHopQA、Qasper 的训练划分，总序列长度为 8K–40K。
- 代码：800 道 LiveCodeBench v1–v5 训练题上，稠密教师生成的正确、自然结束的解答。v5 增量中最新的 80 道题用于开发，v6 增量用于最终测试。

准备脚本读取整理后的来源池，生成共享的按长度组织的访问顺序，并输出实际 token 比例。代码轨迹需包含官方执行评分产生的 `correct: true`、`hit_cap: false`。

```bash
python scripts/prepare_training_data.py \
  --reasoning data/reasoning.jsonl --replay data/replay.jsonl --code data/code.jsonl \
  --tokenizer /path/to/model --family qwen3 --output data/prepared
```

已有顺序确定的提示或轨迹文件，可直接编码：

```bash
sparse-opd prepare --input data/input.jsonl --output data/tokenized.jsonl \
  --tokenizer /path/to/model --family qwen3
```

## 训练

三个配置文件为 `configs/qwen3_4b.json`、`configs/qwen3_14b.json`、`configs/ministral3_14b.json`。所有方法统一使用学习率 **`1e-5`**、200 个优化步、全局 batch size 16、AdamW 和 cosine decay。稀疏配置为 128-token block，保留 1 个 sink、16 个 recent、15 个 global blocks。

`--model` 指向共享初始 checkpoint，`--teacher` 指向冻结的稠密教师。Dense Ref. 与 Sparse Ref. 使用同一个 checkpoint，通过评估命令的 `--dense` 参数选择稠密执行。各恢复方法从同一初始化开始，在稀疏注意力下训练。

```bash
bash scripts/train.sh \
  --config configs/qwen3_4b.json --method opd_fkl \
  --model /path/to/initial-model --teacher /path/to/dense-teacher \
  --tokenizer /path/to/tokenizer --data data/prepared/prompts.jsonl \
  --output runs/qwen3-4b-opd-fkl --gpus 8
```

切换 `--method opd_rkl`、`opd_ce` 即可运行其他 on-policy 方法。每轮从当前 checkpoint 生成 320 次提示访问，在训练中计算稠密教师监督并更新 20 步，共十轮。每种方法的轨迹写入各自输出目录。

固定轨迹 CE/FKL 使用 `data/prepared/fixed.jsonl`，方法分别为 `--method ce`、`--method fkl`。每个方法指定独立输出目录。单卡使用 `--gpus 1`，多卡使用 FSDP。

保存后的模型位于 `checkpoint-NNNNNN/model`，优化器及调度器状态位于 `training.pt`。on-policy 训练从已完成轮次继续时，在原命令上添加 `--start-round N`。直接继续固定数据训练：

```bash
torchrun --standalone --nproc_per_node=8 -m sparse_opd train \
  --config configs/qwen3_4b.json --method fkl \
  --model /path/to/initial-model --teacher /path/to/dense-teacher \
  --data data/prepared/fixed.jsonl --output runs/fkl \
  --start-step 20 --resume runs/fkl/checkpoint-000020
```

## 评估

AIME/HMMT 每题生成 8 个样本，LiveCodeBench 每题生成 1 个 greedy 解答。Qwen 输出上限为 32K，**Ministral 统一为 48K**。数学评估的采样参数为 temperature 0.6、top-p 0.95、top-k 20。

在评估环境中安装官方评估器：

```bash
git clone https://github.com/eth-sri/matharena.git external/matharena
pip install -e external/matharena
git clone https://github.com/LiveCodeBench/LiveCodeBench.git external/LiveCodeBench
pip install -e external/LiveCodeBench
```

准备数据、生成回答并评分：

```bash
python scripts/prepare_benchmarks.py --benchmark aime --output data/aime.jsonl
bash scripts/evaluate.sh \
  --config configs/qwen3_4b.json --benchmark aime \
  --model runs/qwen3-4b-opd-fkl/checkpoint-000200/model \
  --tokenizer /path/to/tokenizer --data data/aime.jsonl --output runs/eval/aime.jsonl
sparse-opd score --benchmark aime --input runs/eval/aime.jsonl --output runs/eval/aime \
  --competition-config external/matharena/configs/competitions/aime/aime_2026.yaml
```

HMMT 使用 `hmmt` 和 `configs/competitions/hmmt/hmmt_feb_2026.yaml`。代码评估使用 `livecodebench`，数据为 175 道 v6 增量题。LiveCodeBench 官方测试器会执行生成的程序，使用独立评估环境运行。`score` 将逐样本分数及 Mean@8、Pass@8、Pass@1、hit-cap 汇总写入指定目录。

## 文件结构

```text
configs/               三个模型的运行配置
scripts/               数据准备、训练和评估入口
sparse_opd/models/     原生模型加载和稀疏注意力
sparse_opd/training/   蒸馏损失、token 选择和优化
sparse_opd/rollout/    学生生成
sparse_opd/evaluation/ 官方评分适配和指标计算
tests/                 损失、路由、选择规则和指标测试
docs/assets/           方法示意图
```

使用 `python -m pytest` 运行单元测试。生成的数据、checkpoint 和评分文件保存在用户指定目录。依赖项目见[第三方说明](THIRD_PARTY_NOTICES.md)。
