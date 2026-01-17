"""日志记录工具。

记录训练过程、模型信息、超参数等。
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def setup_logger(
    log_dir: str,
    name: str = "train",
    level: int = logging.INFO
) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        log_dir: 日志目录
        name: 日志名称
        level: 日志级别
    
    Returns:
        Logger对象
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建日志文件名（带时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{name}_{timestamp}.log"
    
    # 配置日志格式
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    date_format = '%Y-%m-%d %H:%M:%S'
    
    # 创建logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 清除已有的handlers
    logger.handlers = []
    
    # 文件handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter(log_format, date_format))
    logger.addHandler(file_handler)
    
    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter(log_format, date_format))
    logger.addHandler(console_handler)
    
    logger.info(f"日志文件: {log_file}")
    
    return logger


def log_training_config(
    logger: logging.Logger,
    config: Any,
    model_info: Dict[str, Any],
    normalization_stats: Optional[Any] = None,
) -> None:
    """记录训练配置信息。

    Args:
        logger: Logger对象
        config: 配置对象
        model_info: 模型信息字典
        normalization_stats: Normalization统计量（可选）
    """
    logger.info("=" * 80)
    logger.info("训练配置")
    logger.info("=" * 80)
    
    # 模型信息
    logger.info("\n模型信息:")
    logger.info(f"  - 模型路径: {model_info.get('model_path', 'N/A')}")
    logger.info(f"  - 总层数: {model_info.get('num_layers', 'N/A')}")
    logger.info(f"  - 提取层索引: {model_info.get('layer_idx', 'N/A')} (2/3向下取整)")
    logger.info(f"  - Hidden维度: {model_info.get('hidden_size', 'N/A')}")
    logger.info(f"  - Max new tokens: {model_info.get('max_new_tokens', 'N/A')}")
    
    # Hidden抽取参数
    logger.info("\nHidden抽取参数:")
    logger.info(f"  - 层索引: {model_info.get('layer_idx', 'N/A')}")
    logger.info(f"  - 总层数: {model_info.get('num_layers', 'N/A')}")
    logger.info(f"  - Token范围: 仅answer tokens")
    logger.info(f"  - Pooling方式: Mean pooling")
    
    # Prompt格式信息
    logger.info("\nPrompt格式:")
    logger.info("  - 数据集: NQ")
    logger.info(
        "  - System prompt: Answer the following question based on your internal "
        "knowledge. Put your final answer within \\boxed{}."
    )
    logger.info("  - Format方式: tokenizer.apply_chat_template")
    
    # Normalization参数
    if normalization_stats is not None:
        logger.info("\nNormalization参数:")
        mean_val = normalization_stats.mean.mean().item()
        std_val = normalization_stats.std.mean().item()
        logger.info(f"  - Mean (平均): {mean_val:.6f}")
        logger.info(f"  - Std (平均): {std_val:.6f}")
        logger.info(f"  - 统计量维度: {normalization_stats.mean.shape[0]}")
    
    # 训练超参数
    logger.info("\n训练超参数:")
    logger.info(f"  - Learning rate: {config.LEARNING_RATE}")
    logger.info(f"  - Batch size: {config.BATCH_SIZE}")
    logger.info(f"  - Num epochs: {config.NUM_EPOCHS}")
    logger.info(f"  - Lambda consistency: {config.LAMBDA_CONSISTENCY}")
    logger.info(f"  - Device: {config.DEVICE}")
    logger.info(f"  - Seed: {config.SEED}")
    
    # MLP参数
    logger.info("\nMLP参数:")
    logger.info(f"  - Hidden dim1: {config.HIDDEN_DIM1 if config.HIDDEN_DIM1 else '自动计算'}")
    logger.info(f"  - Hidden dim2: {config.HIDDEN_DIM2 if config.HIDDEN_DIM2 else '自动计算'}")
    
    logger.info("=" * 80)


def log_epoch(
    logger: logging.Logger,
    epoch: int,
    train_loss: float,
    train_bce_loss: float,
    train_mse_loss: float,
    train_acc: float,
    lr: Optional[float] = None,
) -> None:
    """记录epoch信息。

    Args:
        logger: Logger对象
        epoch: Epoch编号
        train_loss: 训练损失
        train_bce_loss: BCE损失
        train_mse_loss: MSE损失
        train_acc: 训练准确率
        lr: 学习率（可选）
    """
    logger.info(f"Epoch {epoch}:")
    logger.info(f"  - Loss: {train_loss:.6f}")
    logger.info(f"  - BCE Loss: {train_bce_loss:.6f}")
    logger.info(f"  - MSE Loss: {train_mse_loss:.6f}")
    logger.info(f"  - Accuracy: {train_acc:.4f}")
    if lr is not None:
        logger.info(f"  - Learning Rate: {lr:.2e}")


def log_batch(
    logger: logging.Logger,
    epoch: int,
    batch_idx: int,
    loss: float,
    bce_loss: float,
    mse_loss: float,
    acc: float,
) -> None:
    """记录batch信息。

    Args:
        logger: Logger对象
        epoch: Epoch编号
        batch_idx: Batch索引
        loss: 损失
        bce_loss: BCE损失
        mse_loss: MSE损失
        acc: 准确率
    """
    logger.debug(
        f"Epoch {epoch}, Batch {batch_idx}: "
        f"Loss={loss:.6f}, BCE={bce_loss:.6f}, MSE={mse_loss:.6f}, Acc={acc:.4f}"
    )


def save_training_metrics(metrics: Dict[str, Any], path: str) -> None:
    """保存训练指标到JSON文件。

    Args:
        metrics: 指标字典
        path: 保存路径
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    
    print(f"训练指标已保存到: {path}")

