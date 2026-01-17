"""Normalization工具。

Epoch 0统计计算，保存/加载功能，应用到hidden states。
"""
from pathlib import Path
from typing import Dict, Optional

import torch


class NormalizationStats:
    """Normalization统计量。

    存储均值和标准差，用于标准化hidden states。
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """初始化统计量。

        Args:
            mean: 均值 [hidden_dim]
            std: 标准差 [hidden_dim]
        """
        self.mean = mean
        self.std = std
    
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        标准化输入
        
        Args:
            x: 输入tensor [batch, hidden_dim] 或 [hidden_dim]
        
        Returns:
            标准化后的tensor
        """
        # 确保std不为0
        std_safe = torch.clamp(self.std, min=1e-8)
        return (x - self.mean) / std_safe
    
    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        反标准化
        
        Args:
            x: 标准化后的tensor
        
        Returns:
            原始尺度的tensor
        """
        return x * self.std + self.mean
    
    def to_dict(self) -> Dict[str, torch.Tensor]:
        """转换为字典。

        Returns:
            包含mean和std的字典
        """
        return {
            'mean': self.mean,
            'std': self.std,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, torch.Tensor]) -> "NormalizationStats":
        """从字典创建。

        Args:
            data: 包含mean和std的字典

        Returns:
            NormalizationStats对象
        """
        return cls(mean=data['mean'], std=data['std'])


def compute_normalization_stats(
    hidden_states: torch.Tensor
) -> NormalizationStats:
    """
    计算normalization统计量
    
    Args:
        hidden_states: Hidden states [N, hidden_dim]
    
    Returns:
        NormalizationStats对象
    """
    # 计算均值和标准差
    mean = hidden_states.mean(dim=0)  # [hidden_dim]
    std = hidden_states.std(dim=0)    # [hidden_dim]
    
    return NormalizationStats(mean=mean, std=std)


def save_normalization_stats(stats: NormalizationStats, path: str) -> None:
    """保存normalization统计量。

    Args:
        stats: NormalizationStats对象
        path: 保存路径
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(stats.to_dict(), path)
    print(f"Normalization统计量已保存到: {path}")


def load_normalization_stats(
    path: str,
    device: str = "cpu"
) -> NormalizationStats:
    """
    加载normalization统计量
    
    Args:
        path: 文件路径
        device: 设备
    
    Returns:
        NormalizationStats对象
    """
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"统计量文件不存在: {path}")
    
    data = torch.load(path, map_location=device)
    stats = NormalizationStats.from_dict(data)
    
    print(f"Normalization统计量已从 {path} 加载")
    return stats

