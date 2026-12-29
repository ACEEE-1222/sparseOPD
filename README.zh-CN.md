<div align="center">

<h1>[ICLR 2027] SparseOPD</h1>

<p><strong>Learn from Your Better Self: On-Policy Recovery for Sparse Language Models</strong></p>

[![Paper](https://img.shields.io/badge/Paper-arXiv:2612.45180-b31b1b.svg)](https://arxiv.org/abs/2612.45180)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb.svg)](https://aceee-1222.github.io/sparseOPD/)

<p>
  <a href="README.md">English</a> | <strong>中文</strong>
  &nbsp;&bull;&nbsp;
  <a href="#最新动态">动态</a> &bull;
  <a href="#方法概述">概述</a> &bull;
  <a href="#核心实验结果">结果</a> &bull;
  <a href="#快速开始">快速开始</a> &bull;
  <a href="#基准评测">评测</a> &bull;
  <a href="#引用">引用</a>
</p>

<img src="docs/assets/method.png" alt="稠密状态蒸馏与 SparseOPD" width="96%" />

</div>

---

## 最新动态

- **[2026.12]** **SparseOPD** 已被 **ICLR 2027** 录用！

## 方法概述

将稠密大语言模型转换为稀疏注意力虽能显著降低推理开销，却会诱发**稀疏推理漂移（sparse reasoning drift）**：解码早期产生的微小偏差会通过自回归前缀不断放大，导致推理出错或生成冗长直至触及长度上限。**SparseOPD** 将原始冻结的稠密模型作为特权教师，直接在演化中的稀疏学生生成的轨迹上提供下一 token 分布监督，每训练 20 步刷新一次学生轨迹。

- **双信号互补：** 稠密分布匹配（Top-64 并集 + 单尾部事件的前向 / 反向 KL）保留了硬标签丢失的备选分支，而在策略稀疏采样则覆盖了固定稠密轨迹无法触及的漂移后状态。
- **LowP-40 选择性监督：** 最低概率 40% 的生成位置承载了 **99.3%** 的 FKL logit 梯度能量。`lowp40` 按 rollout 阶段记录的未变换学生对数概率排序，仅在词表投影前提取选中位置隐状态，实现端到端训练 **1.19×** 加速且保持恢复效果。
- **统一块稀疏路由：** 支持固定预算 `block_topk`（1 sink + 16 local + 15 global，128-token 块）与动态预算 `block_topp`（$p=0.8, \tau=0.1$），覆盖 Qwen3-4B、Qwen3-14B 与 Ministral-3-14B。

| 方法 | 轨迹来源 | 监督信号 |
| :--- | :--- | :--- |
| `ce` | 固定稠密教师轨迹 | 采样得到的目标 token |
| `fkl` | 固定稠密教师轨迹 | Top-64 并集尾部 Forward KL |
| `opd_ce` | 当前稀疏学生 | 稠密教师 argmax |
| `opd_fkl` | 当前稀疏学生 | Top-64 并集尾部 Forward KL |
| `opd_rkl` | 当前稀疏学生 | Top-64 并集尾部 Reverse KL |
| `lowp40` | 当前稀疏学生 | 最低概率 40% 合格 token 上的 Forward KL（紧凑投影） |

## 核心实验结果

| 模型 | 方法 | AIME 2026 Mean@8 / Pass@8 | HMMT Feb. 2026 Mean@8 / Pass@8 | LiveCodeBench v6 Pass@1 (Hit-cap $\downarrow$) |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen3-4B** | Dense Ref. / Sparse Ref. | 63.75 / 76.67 &rarr; 44.17 / 70.00 | 42.05 / 60.61 &rarr; 27.27 / 30.30 | 46.86 (5.14%) &rarr; 33.14 (17.14%) |
| | FKL（固定稠密轨迹） | 60.42 / 80.00 | 35.23 / 48.48 | 41.14 (16.00%) |
| | **OPD-FKL / LowP-40** | 62.08 / 83.33 &nbsp;·&nbsp; 61.67（训练 `1.19×`） | 35.98 / **54.55** &nbsp;·&nbsp; 36.36 | 40.57 (**5.71%**) &nbsp;·&nbsp; 40.00 |
| | **OPD-RKL** | **63.33 / 86.67** | **36.74 / 54.55** | **43.43** (9.14%) |
| **Qwen3-14B** | Dense Ref. / Sparse Ref. | 71.67 / 86.67 &rarr; 63.75 / 90.00 | 47.73 / 69.70 &rarr; 36.74 / 63.64 | 57.71 (0.57%) &rarr; 40.00 (41.71%) |
| | FKL（固定稠密轨迹） | 70.42 / 86.67 | 40.91 / 57.58 | 44.00 (18.29%) |
| | **OPD-FKL / OPD-RKL** | 72.08 / **93.33** &nbsp;·&nbsp; **73.75** / 86.67 | 43.56 / **66.67** &nbsp;·&nbsp; **46.59 / 66.67** | 46.86 (17.14%) &nbsp;·&nbsp; **49.14 (14.29%)** |
| **Ministral-3-14B** | Dense Ref. / Sparse Ref. | 72.08 / 90.00 &rarr; 51.25 / 86.67 | 53.03 / 81.82 &rarr; 37.12 / 72.73 | 52.57 (6.29%) &rarr; 52.00 (18.86%) |
| | FKL（固定稠密轨迹） | 57.50 / 86.67 | 40.15 / 66.67 | 50.86 (15.43%) |
| | **OPD-FKL / OPD-RKL** | 62.08 / **90.00** &nbsp;·&nbsp; **65.00 / 90.00** | **50.38** / 66.67 &nbsp;·&nbsp; 45.08 / **72.73** | 54.29 (**13.71%**) &nbsp;·&nbsp; **57.14 (13.71%)** |

在 Qwen3-4B HMMT 上，OPD-FKL 相对稠密推理保留了 **1.73×** 的端到端请求级加速，同时将触顶率从 45.83% 降至 25.38%。

## 快速开始

### 1. 安装与单元测试

使用 Python 3.12 及与显卡匹配的 CUDA 版 PyTorch（`torch>=2.7`）：

```bash
git clone https://github.com/ACEEE-1222/sparseOPD.git
cd sparseOPD
python -m venv .venv && source .venv/bin/activate
pip install torch
pip install -e '.[qwen,data,test]'       # Qwen3-4B / Qwen3-14B（Transformers 4.57.6）
# pip install -e '.[ministral,data,test]' # Ministral-3-14B 独立环境（Transformers 5.5.4 + mistral-common 1.11.6）
python -m pytest
```

> **后端与范围说明：** 默认配置采用 `dense_backend=sdpa`、`prefill_backend=flex_attention` 与 `decode_backend=reference` 以便零编译直接复现精度（如需原生内核可改为 `dense_backend=flash_attention_2` 或安装 `Block-Sparse-Attention` 并将 prefill 设为 `block_sparse`；论文图 4 吞吐测试使用独立 page-native ragged decode 推理核）。RULER 与 LongBench 长文本评测使用官方 non-thinking 评测脚手架（`enable_thinking=False`）。

### 2. 启动 SparseOPD / LowP-40 训练

配置文件为 `configs/qwen3_4b.json`、`configs/qwen3_14b.json` 与 `configs/ministral3_14b.json`（200 步、每 20 步刷新、全局 batch size 16、AdamW `lr=1e-5`、cosine decay）：

```bash
# 在策略恢复（--method 支持 opd_fkl / opd_rkl / opd_ce / lowp40）
bash scripts/train.sh \
  --config configs/qwen3_4b.json --method opd_fkl \
  --model /path/to/initial-model --teacher /path/to/dense-teacher \
  --tokenizer /path/to/tokenizer --data data/prepared/prompts.jsonl \
  --output runs/qwen3-4b-opd-fkl --gpus 8
```

如需启用动态 `Block-Top-p` 路由，在配置 `attention` 段设置 `"mode": "block_topp"`、`"attention_top_p": 0.8`、`"attention_top_p_temperature": 0.1`。

<details>
<summary><strong>数据准备、固定轨迹 CE/FKL 与断点恢复命令</strong></summary>

按论文配比构建 3,200 条共享训练池（1,404 推理 / 420 长文本 replay / 1,376 代码，目标 40% / 25% / 35% response token；on-policy 采样会自动写入 `old_model_logprobs` 供 `lowp40` 使用）：

```bash
python scripts/prepare_training_data.py \
  --reasoning data/reasoning.jsonl --replay data/replay.jsonl --code data/code.jsonl \
  --tokenizer /path/to/model --family qwen3 --output data/prepared
```

固定轨迹基线（`ce` / `fkl`）传入 `data/prepared/fixed.jsonl`：

```bash
bash scripts/train.sh \
  --config configs/qwen3_4b.json --method fkl \
  --model /path/to/initial-model --teacher /path/to/dense-teacher \
  --tokenizer /path/to/tokenizer --data data/prepared/fixed.jsonl \
  --output runs/qwen3-4b-fkl --gpus 8
```

在策略训练可在已完成轮次边界加 `--start-round N` 续训；固定数据可直接加 `--start-step 20 --resume runs/fkl/checkpoint-000020`。

</details>

## 基准评测

支持 AIME 2026（30 题 × 8 采样）、HMMT Feb. 2026（33 题 × 8 采样）与 LiveCodeBench v6（175 题 × 1 greedy），输出上限 Qwen3 为 32K、Ministral-3 为 48K：

```bash
python scripts/prepare_benchmarks.py --benchmark aime --output data/aime.jsonl
bash scripts/evaluate.sh \
  --config configs/qwen3_4b.json --benchmark aime \
  --model runs/qwen3-4b-opd-fkl/checkpoint-000200/model \
  --tokenizer /path/to/tokenizer --data data/aime.jsonl --output runs/eval/aime.jsonl
sparse-opd score --benchmark aime --input runs/eval/aime.jsonl --output runs/eval/aime \
  --competition-config external/matharena/configs/competitions/aime/aime_2026.yaml
```

评测 `Dense Ref.` 时给 `scripts/evaluate.sh` 传入 `--dense`。官方评分需安装 [MathArena](https://github.com/eth-sri/matharena) 与 [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench)。

## 引用

```bibtex
@inproceedings{hong2027sparseopd,
  title={Learn from Your Better Self: On-Policy Recovery for Sparse Language Models},
  author={Hong, Zhiyi and Yang, Yi and Qiu, Quantong and Lou, Yihang and Hou, Jianye and Xia, Wenwen and Yang, Junwei and Li, Juntao},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  eprint={2612.45180},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2612.45180}
}
```

## 开源协议

基于 [Apache 2.0 协议](LICENSE) 发布，第三方依赖归属见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
