# GitHub上传指南

## 仓库信息

- **仓库地址**: https://github.com/Euaroto/Self_awareness_head_3
- **仓库名称**: Self_awareness_head_3

## 上传步骤

### 1. 初始化Git仓库（如果还没有）

```bash
cd scripts
git init
```

### 2. 添加所有文件

```bash
git add .
```

### 3. 提交更改

```bash
git commit -m "Initial commit: LLM置信度预测MLP训练系统

- 基于Frozen Backbone的置信度预测MLP训练
- 优化的hidden states提取（避免双重forward pass）
- 性能分析功能（分别统计生成和提取时间）
- 完整的训练流程和日志记录"
```

### 4. 连接到远程仓库

```bash
git remote add origin https://github.com/Euaroto/Self_awareness_head_3.git
```

### 5. 推送到GitHub

```bash
git branch -M main
git push -u origin main
```

## 文件清单

以下文件将被上传：

### 核心文件
- `config.py` - 配置管理
- `data_loader.py` - 数据加载
- `frozen_backbone.py` - Frozen Backbone提取器（核心）
- `mlp_model.py` - MLP模型定义
- `train_confidence_mlp.py` - 主训练脚本
- `test_performance.py` - 性能测试脚本
- `add_confidence_metrics.py` - 置信度指标添加工具
- `prompt.py` - Prompt格式化工具

### 工具模块
- `utils/normalization.py` - Normalization工具
- `utils/logging_utils.py` - 日志工具

### 配置文件
- `README.md` - 项目文档
- `requirements.txt` - 依赖包列表
- `.gitignore` - Git忽略文件

## 注意事项

1. **模型路径**: 默认使用`/root/models/Qwen3-4B-Instruct`，用户需要根据实际情况修改`config.py`
2. **数据文件**: 数据文件（.jsonl）不会被上传（已在.gitignore中）
3. **输出文件**: 训练输出（.pt, .json）不会被上传（已在.gitignore中）
4. **日志文件**: 日志文件不会被上传（已在.gitignore中）

## 后续更新

如果需要更新代码：

```bash
git add .
git commit -m "描述你的更改"
git push
```

