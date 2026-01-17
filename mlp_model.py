"""MLP模型定义。

置信度预测头，用于从hidden states预测置信度。
"""
from typing import Dict, Optional

import torch
import torch.nn as nn


class ConfidenceMLP(nn.Module):
    """置信度预测MLP。

    三层MLP结构，用于从hidden states预测置信度分数。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim1: Optional[int] = None,
        hidden_dim2: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        """初始化MLP。

        Args:
            input_dim: 输入维度（hidden states维度）
            hidden_dim1: 第一隐藏层维度（如果为None则自动计算）
            hidden_dim2: 第二隐藏层维度（如果为None则自动计算）
            dropout: Dropout概率
        """
        super().__init__()
        
        # 自动计算隐藏层维度
        if hidden_dim1 is None:
            hidden_dim1 = self._calculate_hidden_dim(input_dim, layer=1)
        if hidden_dim2 is None:
            hidden_dim2 = self._calculate_hidden_dim(input_dim, layer=2)
        
        self.input_dim = input_dim
        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2
        
        # 构建MLP
        self.layers = nn.Sequential(
            # 输入层 -> 第一隐藏层
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # 第一隐藏层 -> 第二隐藏层
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            # 第二隐藏层 -> 输出层
            nn.Linear(hidden_dim2, 1),
            nn.Sigmoid()  # 输出0-1之间的置信度
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _calculate_hidden_dim(self, input_dim: int, layer: int) -> int:
        """自动计算隐藏层维度。

        Args:
            input_dim: 输入维度
            layer: 层编号（1或2）

        Returns:
            隐藏层维度
        """
        if layer == 1:
            # 第一层：输入维度的1/2到2/3之间
            return int(input_dim * 0.5)
        elif layer == 2:
            # 第二层：第一层的一半
            return int(input_dim * 0.25)
        else:
            return int(input_dim * 0.5)
    
    def _initialize_weights(self) -> None:
        """初始化权重。"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # 使用Xavier初始化
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入hidden states [batch, input_dim]
        
        Returns:
            confidence: 置信度预测 [batch, 1]
        """
        return self.layers(x)
    
    def get_config(self) -> Dict[str, int]:
        """获取模型配置。

        Returns:
            包含模型配置的字典
        """
        return {
            'input_dim': self.input_dim,
            'hidden_dim1': self.hidden_dim1,
            'hidden_dim2': self.hidden_dim2,
        }

