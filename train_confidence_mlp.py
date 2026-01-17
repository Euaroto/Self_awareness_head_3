"""主训练脚本。

LLM置信度预测MLP训练。
"""
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# 添加scripts目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from config import Config, parse_args
from data_loader import NQDataset
from frozen_backbone import FrozenBackboneExtractor
from mlp_model import ConfidenceMLP
from utils.logging_utils import (
    log_batch,
    log_epoch,
    log_training_config,
    save_training_metrics,
    setup_logger,
)
from utils.normalization import (
    NormalizationStats,
    compute_normalization_stats,
    save_normalization_stats,
)


def set_seed(seed: int) -> None:
    """设置随机种子。

    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_loss(
    predictions: torch.Tensor,
    y_correct: torch.Tensor,
    consistency_metrics: torch.Tensor,
    lambda_consistency: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算损失。

    Args:
        predictions: 模型预测 [batch, 1]
        y_correct: 正确答案标签 [batch]
        consistency_metrics: 一致性指标 [batch, 3] (agreement_rate, entropy, first_second_difference)
        lambda_consistency: 一致性损失权重

    Returns:
        (total_loss, bce_loss, mse_loss)元组
    """
    # BCE损失（主要损失）
    bce_loss = nn.functional.binary_cross_entropy(
        predictions.squeeze(),
        y_correct,
        reduction='mean'
    )
    
    # MSE损失（一致性损失）
    # 使用agreement_rate作为一致性目标
    agreement_target = consistency_metrics[:, 0]  # [batch]
    mse_loss = nn.functional.mse_loss(
        predictions.squeeze(),
        agreement_target,
        reduction='mean'
    )
    
    # 总损失
    total_loss = bce_loss + lambda_consistency * mse_loss
    
    return total_loss, bce_loss, mse_loss


def compute_accuracy(
    predictions: torch.Tensor,
    y_correct: torch.Tensor,
    threshold: float = 0.5,
) -> float:
    """计算准确率。

    Args:
        predictions: 模型预测 [batch, 1]
        y_correct: 正确答案标签 [batch]
        threshold: 分类阈值

    Returns:
        准确率
    """
    pred_binary = (predictions.squeeze() > threshold).float()
    correct = (pred_binary == y_correct).float()
    return correct.mean().item()


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
    """自定义collate函数，将batch数据组织成字典。

    Args:
        batch: 数据项列表

    Returns:
        组织后的batch字典
    """
    return {
        'prompt': [item['prompt'] for item in batch],
        'full_sequence': [item['full_sequence'] for item in batch],
        'y_correct': [item['y_correct'] for item in batch],
        'agreement_rate': [item['agreement_rate'] for item in batch],
        'entropy': [item['entropy'] for item in batch],
        'first_second_difference': [item['first_second_difference'] for item in batch],
        'id': [item['id'] for item in batch],
    }


def epoch_0_statistics(
    train_dataset: NQDataset,
    extractor: FrozenBackboneExtractor,
    config: Config,
    logger: Any,
) -> NormalizationStats:
    """Epoch 0: 计算normalization统计量。

    Args:
        train_dataset: 训练数据集
        extractor: Frozen backbone提取器
        config: 配置对象
        logger: 日志记录器

    Returns:
        NormalizationStats对象
    """
    logger.info("=" * 80)
    logger.info("Epoch 0: 计算Normalization统计量")
    logger.info("=" * 80)
    
    hidden_list = []
    batch_size = config.STATS_BATCH_SIZE
    
    # 批处理遍历训练集所有样本
    num_samples = len(train_dataset)
    logger.info(f"正在提取 {num_samples} 个样本的hidden states（批处理大小: {batch_size}）...")
    
    # 批处理循环
    for i in tqdm(range(0, num_samples, batch_size), desc="提取hidden states"):
        # 获取当前批次的索引范围
        end_idx = min(i + batch_size, num_samples)
        batch_indices = range(i, end_idx)
        
        # 收集当前批次的完整序列和prompts
        batch_full_sequences = [train_dataset[j]['full_sequence'] for j in batch_indices]
        batch_prompts = [train_dataset[j]['prompt'] for j in batch_indices]
        
        # 批量提取hidden states（使用forward方法，直接forward完整序列）
        with torch.no_grad():
            hidden_batch = extractor.extract_hidden_states_with_forward(
                full_sequences=batch_full_sequences,
                prompts=batch_prompts
            )
            # 将batch结果移到CPU并添加到列表
            hidden_batch_cpu = hidden_batch.cpu()  # [batch_size, hidden_dim]
            # 逐个添加到列表（保持与原始实现兼容）
            for j in range(hidden_batch_cpu.shape[0]):
                hidden_list.append(hidden_batch_cpu[j])
    
    if not hidden_list:
        raise ValueError("未能提取到任何hidden states")
    
    # 堆叠
    H = torch.stack(hidden_list, dim=0)  # [N, d]
    logger.info(f"Hidden states形状: {H.shape}")
    
    # 计算统计量
    stats = compute_normalization_stats(H)
    
    # 保存
    stats_path = Path(config.OUTPUT_DIR) / config.NORMALIZATION_STATS_PATH
    save_normalization_stats(stats, str(stats_path))
    
    logger.info("Normalization统计量计算完成")
    logger.info(f"  - Mean范围: [{stats.mean.min().item():.6f}, {stats.mean.max().item():.6f}]")
    logger.info(f"  - Std范围: [{stats.std.min().item():.6f}, {stats.std.max().item():.6f}]")
    
    # 输出Epoch 0的profiling统计信息
    profiling_stats = extractor.get_profiling_stats()
    if profiling_stats['num_calls'] > 0:
        logger.info("=" * 80)
        logger.info("Epoch 0 Profiling统计信息")
        logger.info("=" * 80)
        logger.info(f"总调用次数: {profiling_stats['num_calls']}")
        logger.info(f"生成答案时间:")
        logger.info(f"  - 平均: {profiling_stats['generation_time_mean']:.4f}秒/批次")
        logger.info(f"  - 总计: {profiling_stats['generation_time_total']:.4f}秒")
        logger.info(f"提取hidden states时间:")
        logger.info(f"  - 平均: {profiling_stats['extraction_time_mean']:.4f}秒/批次")
        logger.info(f"  - 总计: {profiling_stats['extraction_time_total']:.4f}秒")
        logger.info(f"总时间:")
        logger.info(f"  - 平均: {profiling_stats['total_time_mean']:.4f}秒/批次")
        logger.info(f"  - 总计: {profiling_stats['total_time_total']:.4f}秒")
        gen_ratio = profiling_stats['generation_time_total'] / profiling_stats['total_time_total'] * 100
        ext_ratio = profiling_stats['extraction_time_total'] / profiling_stats['total_time_total'] * 100
        logger.info(f"时间占比:")
        logger.info(f"  - 生成答案: {gen_ratio:.2f}%")
        logger.info(f"  - 提取hidden states: {ext_ratio:.2f}%")
        logger.info("=" * 80)
        # 重置统计信息，准备训练阶段的统计
        extractor.reset_profiling_stats()
    
    return stats


def train_epoch(
    model: ConfidenceMLP,
    train_loader: DataLoader,
    extractor: FrozenBackboneExtractor,
    normalization_stats: NormalizationStats,
    optimizer: optim.Optimizer,
    config: Config,
    epoch: int,
    logger: Any,
) -> Dict[str, float]:
    """训练一个epoch。

    Args:
        model: MLP模型
        train_loader: 训练数据加载器
        extractor: Frozen backbone提取器
        normalization_stats: Normalization统计量
        optimizer: 优化器
        config: 配置对象
        epoch: Epoch编号
        logger: 日志记录器

    Returns:
        训练指标字典
    """
    model.train()
    
    total_loss = 0.0
    total_bce_loss = 0.0
    total_mse_loss = 0.0
    total_acc = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(pbar):
        full_sequences = batch['full_sequence']
        prompts = batch['prompt']
        y_correct = torch.tensor(batch['y_correct'], dtype=torch.float32).to(config.DEVICE)
        
        # 构建一致性指标tensor
        agreement_rate = torch.tensor(batch['agreement_rate'], dtype=torch.float32).to(config.DEVICE)
        entropy = torch.tensor(batch['entropy'], dtype=torch.float32).to(config.DEVICE)
        first_second_diff = torch.tensor(batch['first_second_difference'], dtype=torch.float32).to(config.DEVICE)
        consistency_metrics = torch.stack([agreement_rate, entropy, first_second_diff], dim=1)  # [batch, 3]
        
        # 提取hidden states（使用forward方法，直接forward完整序列）
        with torch.no_grad():
            hidden = extractor.extract_hidden_states_with_forward(
                full_sequences=full_sequences,
                prompts=prompts
            )
        
        # Normalize
        hidden_normalized = normalization_stats.normalize(hidden)
        # 转换为float32以匹配MLP模型（hidden states是float16，但MLP模型是float32）
        hidden_normalized = hidden_normalized.float()
        
        # Forward
        predictions = model(hidden_normalized)
        
        # 计算损失
        loss, bce_loss, mse_loss = compute_loss(
            predictions,
            y_correct,
            consistency_metrics,
            config.LAMBDA_CONSISTENCY
        )
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 计算准确率
        acc = compute_accuracy(predictions, y_correct)
        
        # 累计
        total_loss += loss.item()
        total_bce_loss += bce_loss.item()
        total_mse_loss += mse_loss.item()
        total_acc += acc
        num_batches += 1
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'bce': f'{bce_loss.item():.4f}',
            'mse': f'{mse_loss.item():.4f}',
            'acc': f'{acc:.4f}'
        })
        
        # 记录batch（每log_interval个batch）
        if (batch_idx + 1) % config.LOG_INTERVAL == 0:
            log_batch(logger, epoch, batch_idx + 1, loss.item(), bce_loss.item(), mse_loss.item(), acc)
    
    # 计算平均指标
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    avg_bce_loss = total_bce_loss / num_batches if num_batches > 0 else 0.0
    avg_mse_loss = total_mse_loss / num_batches if num_batches > 0 else 0.0
    avg_acc = total_acc / num_batches if num_batches > 0 else 0.0
    
    return {
        'loss': avg_loss,
        'bce_loss': avg_bce_loss,
        'mse_loss': avg_mse_loss,
        'accuracy': avg_acc
    }


def main() -> None:
    """主函数。"""
    # 解析配置
    config = parse_args()
    
    # 设置随机种子
    set_seed(config.SEED)
    
    # 创建输出目录
    output_dir = Path(config.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 设置日志
    logger = setup_logger(config.LOG_DIR, name="train_confidence_mlp")
    
    logger.info("=" * 80)
    logger.info("开始训练LLM置信度预测MLP")
    logger.info("=" * 80)
    
    # 加载数据
    logger.info("正在加载数据...")
    # 处理数据路径：如果是相对路径，转换为绝对路径
    data_path = config.DATA_PATH
    if not Path(data_path).is_absolute():
        # 尝试从项目根目录查找（scripts的父目录）
        project_root = Path(__file__).parent.parent
        potential_path = project_root / data_path
        if potential_path.exists():
            data_path = str(potential_path)
        else:
            # 尝试从当前工作目录查找
            cwd_path = Path.cwd() / data_path
            if cwd_path.exists():
                data_path = str(cwd_path)
    
    logger.info(f"数据路径: {data_path}")
    tokenizer = None  # 将在extractor中加载
    train_dataset = NQDataset(
        jsonl_path=data_path,
        tokenizer=None,  # 临时设为None，稍后设置
        max_length=config.MAX_LENGTH,
        dataset_name="nq",
    )
    
    # 初始化Frozen Backbone
    logger.info("正在初始化Frozen Backbone...")
    extractor = FrozenBackboneExtractor(
        model_path=config.MODEL_PATH,
        device=config.DEVICE,
        max_new_tokens=config.MAX_NEW_TOKENS,
        temperature=config.TEMPERATURE,
        do_sample=config.DO_SAMPLE
    )
    
    # 设置数据集的tokenizer
    train_dataset.tokenizer = extractor.tokenizer
    
    # 获取模型信息
    model_info = extractor.get_model_info()
    
    # Epoch 0: 计算normalization统计量
    # 注意：当前总是重新计算，不加载已有统计量（实验阶段）
    logger.info("计算normalization统计量")
    normalization_stats = epoch_0_statistics(train_dataset, extractor, config, logger)
    # 确保统计量在正确的设备上
    normalization_stats.mean = normalization_stats.mean.to(config.DEVICE)
    normalization_stats.std = normalization_stats.std.to(config.DEVICE)
    
    # 初始化MLP模型
    hidden_size = model_info['hidden_size']
    logger.info(f"正在初始化MLP模型 (输入维度: {hidden_size})...")
    
    model = ConfidenceMLP(
        input_dim=hidden_size,
        hidden_dim1=config.HIDDEN_DIM1,
        hidden_dim2=config.HIDDEN_DIM2,
        dropout=0.1
    ).to(config.DEVICE)
    
    # 更新配置中的隐藏层维度
    config.HIDDEN_DIM1 = model.hidden_dim1
    config.HIDDEN_DIM2 = model.hidden_dim2
    
    # 记录配置信息
    log_training_config(logger, config, model_info, normalization_stats)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # 避免多进程问题
        collate_fn=collate_fn
    )
    
    # 创建优化器（仅优化MLP参数）
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    # 训练循环
    logger.info("=" * 80)
    logger.info("开始训练")
    logger.info("=" * 80)
    
    all_metrics = []
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        logger.info(f"\n{'=' * 80}")
        logger.info(f"Epoch {epoch}/{config.NUM_EPOCHS}")
        logger.info(f"{'=' * 80}")
        
        # 训练
        metrics = train_epoch(
            model,
            train_loader,
            extractor,
            normalization_stats,
            optimizer,
            config,
            epoch,
            logger
        )
        
        # 记录epoch
        log_epoch(
            logger,
            epoch,
            metrics['loss'],
            metrics['bce_loss'],
            metrics['mse_loss'],
            metrics['accuracy'],
            lr=config.LEARNING_RATE
        )
        
        # 保存指标
        all_metrics.append({
            'epoch': epoch,
            **metrics
        })
        
        # 保存模型（每个epoch）
        model_path = output_dir / f"mlp_model_epoch_{epoch}.pt"
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': config.to_dict(),
            'model_config': model.get_config(),
            'metrics': metrics,
        }, model_path)
        logger.info(f"模型已保存到: {model_path}")
    
    # 保存最终模型
    final_model_path = output_dir / "mlp_model_final.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config.to_dict(),
        'model_config': model.get_config(),
        'all_metrics': all_metrics,
    }, final_model_path)
    logger.info(f"最终模型已保存到: {final_model_path}")
    
    # 保存训练指标
    metrics_path = output_dir / "training_metrics.json"
    save_training_metrics({'epochs': all_metrics}, str(metrics_path))
    
    # 输出profiling统计信息
    profiling_stats = extractor.get_profiling_stats()
    logger.info("=" * 80)
    logger.info("Profiling统计信息")
    logger.info("=" * 80)
    logger.info(f"总调用次数: {profiling_stats['num_calls']}")
    logger.info(f"生成答案时间:")
    logger.info(f"  - 平均: {profiling_stats['generation_time_mean']:.4f}秒/批次")
    logger.info(f"  - 总计: {profiling_stats['generation_time_total']:.4f}秒")
    logger.info(f"提取hidden states时间:")
    logger.info(f"  - 平均: {profiling_stats['extraction_time_mean']:.4f}秒/批次")
    logger.info(f"  - 总计: {profiling_stats['extraction_time_total']:.4f}秒")
    logger.info(f"总时间:")
    logger.info(f"  - 平均: {profiling_stats['total_time_mean']:.4f}秒/批次")
    logger.info(f"  - 总计: {profiling_stats['total_time_total']:.4f}秒")
    if profiling_stats['num_calls'] > 0:
        gen_ratio = profiling_stats['generation_time_total'] / profiling_stats['total_time_total'] * 100
        ext_ratio = profiling_stats['extraction_time_total'] / profiling_stats['total_time_total'] * 100
        logger.info(f"时间占比:")
        logger.info(f"  - 生成答案: {gen_ratio:.2f}%")
        logger.info(f"  - 提取hidden states: {ext_ratio:.2f}%")
    logger.info("=" * 80)
    
    logger.info("=" * 80)
    logger.info("训练完成")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

