"""配置管理模块。

定义所有超参数，支持命令行参数和配置文件。
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional


def get_project_root() -> Path:
    """获取项目根目录。

    Returns:
        项目根目录Path对象
    """
    # 从scripts目录向上查找，找到包含data目录的根目录
    current = Path(__file__).parent
    while current != current.parent:
        if (current / "data").exists() and (current / "scripts").exists():
            return current
        current = current.parent
    # 如果找不到，返回scripts的父目录
    return Path(__file__).parent.parent


class Config:
    """训练配置类。

    管理所有训练相关的超参数和路径配置。
    """

    # 固定路径
    MODEL_PATH = "/root/models/Qwen3-4B-Instruct"

    # 数据路径（相对于项目根目录）
    DATA_PATH = "data/run_nq_6/run_nq_train_6/artifacts_with_metrics.jsonl"

    # 训练超参数
    LEARNING_RATE = 1e-4
    BATCH_SIZE = 8
    NUM_EPOCHS = 10
    LAMBDA_CONSISTENCY = 0.1  # 一致性损失权重

    # 模型超参数
    HIDDEN_DIM1: Optional[int] = None  # 自动计算
    HIDDEN_DIM2: Optional[int] = None  # 自动计算

    # 生成参数
    MAX_NEW_TOKENS = 512
    TEMPERATURE = 1.0
    DO_SAMPLE = False  # Greedy decoding

    # 其他参数
    MAX_LENGTH = 2048
    DEVICE = "cuda"
    SEED = 42
    STATS_BATCH_SIZE = 32  # Epoch 0阶段批处理大小

    # 输出路径
    OUTPUT_DIR = "outputs/confidence_mlp"
    NORMALIZATION_STATS_PATH = "normalization_stats.pt"
    LOG_DIR = "logs/confidence_mlp"

    # 日志参数
    LOG_INTERVAL = 10
    SAVE_INTERVAL = 100
    
    def __init__(self, config_file: Optional[str] = None, **kwargs: Any) -> None:
        """初始化配置。

        Args:
            config_file: 配置文件路径（JSON格式）
            **kwargs: 命令行参数覆盖
        """
        # 从配置文件加载
        if config_file and Path(config_file).exists():
            with open(config_file, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
                for key, value in config_dict.items():
                    if hasattr(self, key.upper()):
                        setattr(self, key.upper(), value)
        
        # 命令行参数覆盖
        for key, value in kwargs.items():
            if hasattr(self, key.upper()):
                setattr(self, key.upper(), value)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。

        Returns:
            配置字典
        """
        return {
            'model_path': self.MODEL_PATH,
            'data_path': self.DATA_PATH,
            'learning_rate': self.LEARNING_RATE,
            'batch_size': self.BATCH_SIZE,
            'num_epochs': self.NUM_EPOCHS,
            'lambda_consistency': self.LAMBDA_CONSISTENCY,
            'hidden_dim1': self.HIDDEN_DIM1,
            'hidden_dim2': self.HIDDEN_DIM2,
            'max_new_tokens': self.MAX_NEW_TOKENS,
            'temperature': self.TEMPERATURE,
            'do_sample': self.DO_SAMPLE,
            'max_length': self.MAX_LENGTH,
            'device': self.DEVICE,
            'seed': self.SEED,
            'output_dir': self.OUTPUT_DIR,
            'normalization_stats_path': self.NORMALIZATION_STATS_PATH,
            'log_dir': self.LOG_DIR,
            'log_interval': self.LOG_INTERVAL,
            'save_interval': self.SAVE_INTERVAL,
            'stats_batch_size': self.STATS_BATCH_SIZE,
        }
    
    def save(self, path: str) -> None:
        """保存配置到文件。

        Args:
            path: 保存路径
        """
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


def parse_args() -> Config:
    """解析命令行参数。

    Returns:
        Config对象
    """
    parser = argparse.ArgumentParser(description="LLM置信度预测MLP训练")
    
    # 数据参数
    parser.add_argument('--data_path', type=str, default=None,
                       help='数据文件路径')
    parser.add_argument('--config_file', type=str, default=None,
                       help='配置文件路径（JSON格式）')
    
    # 训练参数
    parser.add_argument('--learning_rate', type=float, default=None,
                       help='学习率')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='批次大小')
    parser.add_argument('--num_epochs', type=int, default=None,
                       help='训练轮数')
    parser.add_argument('--lambda_consistency', type=float, default=None,
                       help='一致性损失权重')
    
    # 模型参数
    parser.add_argument('--hidden_dim1', type=int, default=None,
                       help='MLP第一隐藏层维度（自动计算如果为None）')
    parser.add_argument('--hidden_dim2', type=int, default=None,
                       help='MLP第二隐藏层维度（自动计算如果为None）')
    
    # 生成参数
    parser.add_argument('--max_new_tokens', type=int, default=None,
                       help='最大生成token数')
    parser.add_argument('--max_length', type=int, default=None,
                       help='最大序列长度')
    
    # 其他参数
    parser.add_argument('--device', type=str, default=None,
                       help='设备（cuda/cpu）')
    parser.add_argument('--seed', type=int, default=None,
                       help='随机种子')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录')
    parser.add_argument('--log_dir', type=str, default=None,
                       help='日志目录')
    parser.add_argument('--stats_batch_size', type=int, default=None,
                       help='Epoch 0阶段批处理大小（默认32）')
    
    args = parser.parse_args()
    
    # 过滤None值
    kwargs = {k: v for k, v in vars(args).items() if v is not None}
    
    return Config(config_file=kwargs.pop('config_file', None), **kwargs)

