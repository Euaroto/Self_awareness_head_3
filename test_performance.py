"""性能测试脚本。

对比优化前后的性能，验证结果一致性，检查内存使用情况。
"""
import time
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm

# 添加scripts目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from frozen_backbone import FrozenBackboneExtractor
from data_loader import NQDataset


def measure_memory_usage() -> Dict[str, float]:
    """测量GPU内存使用情况。
    
    Returns:
        包含内存使用信息的字典
    """
    if torch.cuda.is_available():
        memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        memory_reserved = torch.cuda.memory_reserved() / 1024**3  # GB
        memory_max_allocated = torch.cuda.max_memory_allocated() / 1024**3  # GB
        return {
            'allocated_gb': memory_allocated,
            'reserved_gb': memory_reserved,
            'max_allocated_gb': memory_max_allocated,
        }
    return {}


def test_batch_generation(
    extractor: FrozenBackboneExtractor,
    prompts: List[str],
    batch_size: int,
    num_iterations: int = 3,
) -> Dict[str, float]:
    """测试批量生成的性能。
    
    Args:
        extractor: Frozen backbone提取器
        prompts: Prompt列表
        batch_size: 批次大小
        num_iterations: 迭代次数
        
    Returns:
        性能指标字典
    """
    # 清空GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    
    # 预热
    print("预热中...")
    for _ in range(2):
        _ = extractor.generate(prompts[:min(batch_size, len(prompts))], return_hidden_states=True)
    
    # 清空缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    
    # 测试
    times = []
    for i in range(num_iterations):
        start_time = time.time()
        _, hidden = extractor.generate(prompts[:min(batch_size, len(prompts))], return_hidden_states=True)
        end_time = time.time()
        times.append(end_time - start_time)
    
    # 获取内存使用
    memory_info = measure_memory_usage()
    
    return {
        'mean_time': sum(times) / len(times),
        'min_time': min(times),
        'max_time': max(times),
        'total_time': sum(times),
        **memory_info,
    }


def test_epoch0_statistics(
    extractor: FrozenBackboneExtractor,
    dataset: NQDataset,
    batch_size: int,
    num_samples: int = 100,  # 测试前100个样本
) -> Dict[str, float]:
    """测试Epoch 0统计量计算的性能。
    
    Args:
        extractor: Frozen backbone提取器
        dataset: 数据集
        batch_size: 批次大小
        num_samples: 测试样本数量
        
    Returns:
        性能指标字典
    """
    # 清空GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    
    hidden_list = []
    num_samples = min(num_samples, len(dataset))
    
    start_time = time.time()
    
    # 批处理循环
    for i in tqdm(range(0, num_samples, batch_size), desc="测试批处理性能"):
        end_idx = min(i + batch_size, num_samples)
        batch_prompts = [dataset[j]['prompt'] for j in range(i, end_idx)]
        
        with torch.no_grad():
            _, hidden_batch = extractor.generate(batch_prompts, return_hidden_states=True)
            if hidden_batch is not None:
                hidden_batch_cpu = hidden_batch.cpu()
                for j in range(hidden_batch_cpu.shape[0]):
                    hidden_list.append(hidden_batch_cpu[j])
    
    end_time = time.time()
    total_time = end_time - start_time
    
    # 获取内存使用
    memory_info = measure_memory_usage()
    
    return {
        'total_time': total_time,
        'time_per_sample': total_time / num_samples if num_samples > 0 else 0,
        'samples_per_second': num_samples / total_time if total_time > 0 else 0,
        'num_samples': num_samples,
        **memory_info,
    }


def verify_result_consistency(
    extractor: FrozenBackboneExtractor,
    prompts: List[str],
    num_tests: int = 5,
) -> Dict[str, float]:
    """验证结果一致性（多次运行应该得到相同结果）。
    
    Args:
        extractor: Frozen backbone提取器
        prompts: Prompt列表
        num_tests: 测试次数
        
    Returns:
        一致性指标字典
    """
    results = []
    
    for i in range(num_tests):
        with torch.no_grad():
            _, hidden = extractor.generate(prompts, return_hidden_states=True)
            if hidden is not None:
                results.append(hidden.cpu())
    
    if len(results) < 2:
        return {'error': 'Not enough results for comparison'}
    
    # 计算所有结果之间的差异
    max_diff = 0.0
    mean_diff = 0.0
    num_comparisons = 0
    
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            diff = torch.abs(results[i] - results[j]).max().item()
            max_diff = max(max_diff, diff)
            mean_diff += diff
            num_comparisons += 1
    
    mean_diff = mean_diff / num_comparisons if num_comparisons > 0 else 0.0
    
    return {
        'max_difference': max_diff,
        'mean_difference': mean_diff,
        'num_comparisons': num_comparisons,
    }


def main() -> None:
    """主函数。"""
    print("=" * 80)
    print("性能测试：Hidden States提取优化")
    print("=" * 80)
    
    # 加载配置
    config = Config()
    
    # 初始化提取器
    print("\n正在初始化Frozen Backbone...")
    extractor = FrozenBackboneExtractor(
        model_path=config.MODEL_PATH,
        device=config.DEVICE,
        max_new_tokens=config.MAX_NEW_TOKENS,
        temperature=config.TEMPERATURE,
        do_sample=config.DO_SAMPLE
    )
    
    # 加载测试数据
    print("\n正在加载测试数据...")
    data_path = config.DATA_PATH
    if not Path(data_path).is_absolute():
        project_root = Path(__file__).parent.parent
        potential_path = project_root / data_path
        if potential_path.exists():
            data_path = str(potential_path)
    
    dataset = NQDataset(
        jsonl_path=data_path,
        tokenizer=extractor.tokenizer,
        max_length=config.MAX_LENGTH,
        dataset_name="nq",
    )
    
    # 准备测试prompts
    test_prompts = [dataset[i]['prompt'] for i in range(min(32, len(dataset)))]
    
    print(f"\n测试配置:")
    print(f"  - 测试prompts数量: {len(test_prompts)}")
    print(f"  - 批次大小: {config.STATS_BATCH_SIZE}")
    print(f"  - 设备: {config.DEVICE}")
    
    # 测试1: 批量生成性能
    print("\n" + "=" * 80)
    print("测试1: 批量生成性能")
    print("=" * 80)
    batch_perf = test_batch_generation(extractor, test_prompts, batch_size=config.STATS_BATCH_SIZE)
    print(f"平均时间: {batch_perf['mean_time']:.4f}s")
    print(f"最小时间: {batch_perf['min_time']:.4f}s")
    print(f"最大时间: {batch_perf['max_time']:.4f}s")
    if 'allocated_gb' in batch_perf:
        print(f"GPU内存分配: {batch_perf['allocated_gb']:.2f} GB")
        print(f"GPU内存峰值: {batch_perf['max_allocated_gb']:.2f} GB")
    
    # 测试2: Epoch 0统计量计算性能（小样本）
    print("\n" + "=" * 80)
    print("测试2: Epoch 0统计量计算性能（前100个样本）")
    print("=" * 80)
    epoch0_perf = test_epoch0_statistics(
        extractor, dataset, batch_size=config.STATS_BATCH_SIZE, num_samples=100
    )
    print(f"总时间: {epoch0_perf['total_time']:.2f}s")
    print(f"每个样本时间: {epoch0_perf['time_per_sample']:.4f}s")
    print(f"样本/秒: {epoch0_perf['samples_per_second']:.2f}")
    if 'allocated_gb' in epoch0_perf:
        print(f"GPU内存分配: {epoch0_perf['allocated_gb']:.2f} GB")
        print(f"GPU内存峰值: {epoch0_perf['max_allocated_gb']:.2f} GB")
    
    # 测试3: 结果一致性验证
    print("\n" + "=" * 80)
    print("测试3: 结果一致性验证")
    print("=" * 80)
    consistency = verify_result_consistency(extractor, test_prompts[:4], num_tests=3)
    if 'error' not in consistency:
        print(f"最大差异: {consistency['max_difference']:.8f}")
        print(f"平均差异: {consistency['mean_difference']:.8f}")
        if consistency['max_difference'] < 1e-5:
            print("✓ 结果一致性良好（差异 < 1e-5）")
        else:
            print("⚠ 结果存在差异，可能需要检查")
    else:
        print(f"错误: {consistency['error']}")
    
    print("\n" + "=" * 80)
    print("性能测试完成")
    print("=" * 80)


if __name__ == "__main__":
    main()

