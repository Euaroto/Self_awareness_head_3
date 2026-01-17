# 训练脚本说明

本目录包含LLM置信度预测MLP训练的所有脚本。

## 文件说明

### 核心模块

- **`config.py`**: 配置管理模块
  - 定义所有超参数（学习率、批次大小、epochs等）
  - 支持命令行参数和JSON配置文件
  - 自动路径解析

- **`data_loader.py`**: 数据加载模块
  - 从JSONL文件读取数据
  - 使用`reference/prompt.py`构建prompt
  - 提取`y_correct`和一致性指标

- **`frozen_backbone.py`**: Frozen Backbone提取器（核心模块）
  - 加载Qwen3-4B模型（float16，冻结参数）
  - 自动计算2/3层索引：`int(num_layers * 2 / 3)`
  - **核心方法**：
    - `extract_hidden_states_with_forward()`: 训练和Epoch 0统计时使用，forward方法提取hidden states（更快）
    - `generate()`: 测试时使用，generate方法提取hidden states
  - 提取answer tokens的hidden states，mean pooling

- **`mlp_model.py`**: MLP模型定义
  - 三层MLP结构（输入→隐藏层1→隐藏层2→输出+Sigmoid）
  - 自动计算隐藏层维度（50%和25%）
  - Xavier权重初始化

- **`train_confidence_mlp.py`**: 主训练脚本
  - Epoch 0：计算normalization统计量（批处理，当前总是重新计算）
  - 训练阶段：提取hidden states → Normalize → MLP forward → 损失计算 → Backward
  - 仅更新MLP参数，backbone冻结
  - 完整的日志记录和模型保存

- **`test_performance.py`**: 性能测试脚本
  - 批量生成性能测试
  - Epoch 0统计量计算性能测试
  - 结果一致性验证
  - GPU内存使用检查

### 工具模块 (`utils/`)

- **`normalization.py`**: Normalization工具
  - 计算mean和std统计量
  - 保存/加载功能
  - 标准化hidden states

- **`logging_utils.py`**: 日志工具
  - 设置日志记录器
  - 记录训练配置、epoch信息、batch信息
  - 保存训练指标到JSON文件

## 核心实现

### Hidden States提取流程

**训练和Epoch 0时（`extract_hidden_states_with_forward`）**：
```
1. Forward prompt → 获取past_key_values
2. 自回归生成answer tokens（output_hidden_states=False，只生成）
3. 一次性forward完整序列（prompt + answer tokens）
4. 提取指定层（2/3位置）的hidden states
5. 提取answer tokens部分，mean pooling → [batch, hidden_dim]
```

**测试时（`generate`）**：
```
1. 使用model.generate()生成答案（output_hidden_states=True）
2. 从generate输出中直接提取hidden states
3. 提取answer tokens部分，mean pooling → [batch, hidden_dim]
```

### 性能优化

- **生成阶段优化**: 生成时不计算hidden states（`output_hidden_states=False`）
- **一次性提取**: 生成完成后一次性forward完整序列提取
- **KV Cache**: 使用past_key_values避免重复计算prompt
- **批处理**: Epoch 0使用`stats_batch_size`，训练使用`batch_size`
- **数据类型**: Hidden states自动从float16转换为float32

### Profiling性能分析

系统自动统计并输出性能分析信息，分别统计：

1. **生成答案时间**: 自回归生成answer tokens的时间（不计算hidden states）
2. **提取hidden states时间**: 一次性forward完整序列提取hidden states的时间
3. **总时间**: 完整流程的总时间

**统计信息输出位置**：
- Epoch 0结束后：输出Epoch 0阶段的profiling统计
- 训练结束后：输出整个训练阶段的profiling统计

**统计信息包括**：
- 平均时间/批次
- 总时间
- 时间占比（生成答案 vs 提取hidden states）

**API使用**：
```python
# 获取profiling统计
profiling_stats = extractor.get_profiling_stats()
print(f"生成答案平均时间: {profiling_stats['generation_time_mean']:.4f}秒")
print(f"提取hidden states平均时间: {profiling_stats['extraction_time_mean']:.4f}秒")

# 重置统计（如果需要）
extractor.reset_profiling_stats()
```

## 快速开始

### 基本训练

```bash
python train_confidence_mlp.py
```

### 使用命令行参数

```bash
python train_confidence_mlp.py \
    --data_path ../data/run_nq_6/run_nq_train_6/artifacts_with_metrics.jsonl \
    --stats_batch_size 32 \
    --batch_size 8 \
    --num_epochs 10 \
    --learning_rate 1e-4
```

### 快速测试

```bash
python train_confidence_mlp.py \
    --data_path ../data/run_nq_6/run_nq_train_6/artifacts_with_metrics.jsonl \
    --stats_batch_size 4 \
    --batch_size 2 \
    --num_epochs 1 \
    --max_new_tokens 64
```

## 配置参数

### 主要超参数

- `learning_rate`: 学习率（默认: 1e-4）
- `batch_size`: 训练批次大小（默认: 8）
- `stats_batch_size`: Epoch 0阶段批处理大小（默认: 32）
- `num_epochs`: 训练轮数（默认: 10）
- `lambda_consistency`: 一致性损失权重（默认: 0.1）
- `max_new_tokens`: 最大生成token数（默认: 512）

### 路径配置

- `data_path`: 数据文件路径
- `output_dir`: 输出目录（默认: "outputs/confidence_mlp"）
- `log_dir`: 日志目录（默认: "logs/confidence_mlp"）

## 输出文件

训练完成后，在`output_dir`目录下会生成：

- `mlp_model_epoch_{epoch}.pt`: 每个epoch的模型检查点
- `mlp_model_final.pt`: 最终模型
- `normalization_stats.pt`: Normalization统计量
- `training_metrics.json`: 训练指标（JSON格式）

日志文件保存在`log_dir`目录下，文件名格式：`train_confidence_mlp_{timestamp}.log`

## 注意事项

1. **模型路径**: 默认使用`/root/models/Qwen3-4B-Instruct`，如需修改请编辑`config.py`
2. **GPU内存**: 根据GPU内存调整`stats_batch_size`和`batch_size`
3. **Normalization**: 当前总是重新计算，不加载已有统计量（实验阶段）
4. **数据类型**: Hidden states会自动从float16转换为float32以匹配MLP

## 模块依赖关系

```
train_confidence_mlp.py
├── config.py
├── data_loader.py
│   └── reference/prompt.py (外部依赖)
├── frozen_backbone.py
├── mlp_model.py
└── utils/
    ├── normalization.py
    └── logging_utils.py
```
