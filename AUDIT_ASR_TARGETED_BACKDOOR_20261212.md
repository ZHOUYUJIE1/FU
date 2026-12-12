# Targeted Backdoor ASR 修复审计报告

- 仓库：`ZHOUYUJIE1/FU`
- 基线分支：`main`
- 基线提交：`f89e366e4d30a7ec28cd6379cc589a5385d88e32`
- 修复分支：`fix/asr-targeted-backdoor-eval-20261212`
- 审计日期：2026-12-12
- 范围：后门训练注毒配置、ASR 评估样本定义、批次数量边界、回归测试。
- 明确排除：HFU 遗忘算法、数据分区、模型 checkpoint、既有实验结果及历史资产。

## 1. 发现与修复

### 1.1 ASR 原始目标类别污染分母

旧逻辑对 batch 中所有图像添加 trigger 并将标签置为固定目标类别，未排除原始标签已经等于目标类别的样本。此类样本即使没有学到后门，也可能被模型自然预测正确，造成 ASR 虚高。

修复后，固定目标攻击先筛除 `y == target_label`，ASR 分母仅统计原始类别不等于目标类别的样本。Target Clean 仍在未过滤、未加 trigger 的原始数据上独立计算。

### 1.2 attack_portion 的样本分母

旧逻辑在 batch 内只对前一部分样本加 trigger，却把未触发样本也纳入 ASR 统计。修复后先从符合条件的样本中确定实际攻击子集，再对该子集加 trigger 和计算 ASR。正比例下采用向上取整，避免小 batch 中非零攻击比例因四舍五入变成零样本。

### 1.3 max_batches 边界

旧判断 `batch_idx >= max_batches` 会在处理索引为 max_batches 的 batch 后才停止，实际多评估一个 batch。修复为处理完第 `max_batches` 个 batch 即停止。

### 1.4 未启用 trigger 时误报 ASR

旧路径在没有有效 trigger 的情况下仍会返回普通分类准确率作为 ASR。修复后没有有效 trigger 时 ASR 返回 0、攻击样本数为 0，并保留独立 clean evaluation。

### 1.5 训练注毒默认值

命令行参数 `backdoor_train_exclude_target_label` 的默认值由 False 调整为 True，与客户端内部默认值一致。用户仍可显式传入 False 覆盖该设置。在普通 sample-ratio 注毒模式下，原始目标类别样本默认不参与投毒；`backdoor_fedosd_target_client=True` 是独立的 FedOSD 风格全目标客户端注毒模式，会按其既有定义绕过该排除条件。训练期注毒仍仅作用于配置指定的目标客户端。

## 2. 修复后的指标定义

固定目标攻击：

`ASR = 被触发后预测为目标类别的非目标原始类别样本数 / 实际施加触发器的非目标原始类别样本数`

`Target Clean` 使用原始未触发数据计算，不复用 ASR 过滤后的子集。

对于 `class_shift` 模式，不存在单一固定目标类别，因此不按固定目标类别过滤；攻击比例仍在该模式的评估样本中按比例选取。

## 3. 修改文件

- `system/flcore/eval_attack.py`
  - 新增递归 batch 索引与 ASR 样本筛选函数。
  - 修复固定目标类别过滤、attack_portion 分母、max_batches 边界。
  - 无 trigger 时不再把 clean accuracy 冒充 ASR。
- `system/main.py`
  - 训练期注毒排除目标类别的默认值改为 True。
- `system/tests/test_backdoor_asr.py`
  - 新增 5 项回归测试，覆盖目标类别排除、攻击比例、批次数量、目标客户端隔离及训练期目标类别排除。

## 4. 验证状态与复验要求

已添加以下自动化回归测试，但本次 GitHub 远程文件提交操作未在用户的 3090/4090D 训练环境中执行 Python 测试，因此不将测试标记为运行通过：

1. 目标类别不进入 ASR 分母，攻击比例仅作用于合格样本。
2. attack_portion 为 0 时不生成攻击样本。
3. max_batches=2 时严格只处理两个 batch。
4. 非目标客户端训练数据不被注毒。
5. 普通 sample-ratio 模式下，目标客户端训练注毒排除原始目标类别（FedOSD 全客户端注毒模式按其独立定义处理）。

在服务器上切换到本分支后，从 `system` 目录执行：

```bash
python -m unittest discover -s tests -p 'test_backdoor_asr.py' -v
```

测试通过后，才建议重新生成 Seed 321 v2 的 Source、HFU、Retrain 三臂 ASR 证据。三臂必须使用同一数据划分、同一目标类别、同一 trigger、同一攻击比例、同一评估样本顺序和同一 max_batches 口径。旧 ASR JSON 不应与修复后结果混合汇总。

## 5. 资产保护

本分支从基线提交 `f89e366e4d30a7ec28cd6379cc589a5385d88e32` 创建。所有修改仅发生在本分支；不修改 `main`，不覆盖历史实验目录、模型文件、分区文件或既有证据。
