"""数据加载模块。

从JSONL读取数据，使用reference/prompt.py的format_prompt函数构建prompt。
"""
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

# 优先使用本地的prompt模块，如果没有则尝试从reference导入
try:
    from prompt import format_prompt
except ImportError:
    # 回退到reference模块（如果存在）
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from reference.prompt import format_prompt


class NQDataset(Dataset):
    """NQ数据集类。

    从JSONL文件加载数据，使用format_prompt构建prompt。
    """

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: Optional[AutoTokenizer] = None,
        max_length: int = 2048,
        dataset_name: str = "nq",
    ) -> None:
        """初始化数据集。

        Args:
            jsonl_path: JSONL文件路径
            tokenizer: Tokenizer实例（可以为None，稍后设置）
            max_length: 最大序列长度
            dataset_name: 数据集名称（用于选择system prompt）
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.dataset_name = dataset_name
        
        # 读取JSONL文件
        self.data = []
        jsonl_path = Path(jsonl_path)
        
        # 如果是相对路径且不存在，尝试从项目根目录查找
        if not jsonl_path.is_absolute() and not jsonl_path.exists():
            # 从scripts目录的父目录（项目根目录）查找
            project_root = Path(__file__).parent.parent
            potential_path = project_root / jsonl_path
            if potential_path.exists():
                jsonl_path = potential_path
        
        if not jsonl_path.exists():
            raise FileNotFoundError(
                f"数据文件不存在: {jsonl_path}\n"
                f"请检查路径是否正确，或使用绝对路径。\n"
                f"尝试的路径: {jsonl_path.resolve() if jsonl_path.is_absolute() else jsonl_path}"
            )
        
        print(f"正在加载数据: {jsonl_path}")
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    item = json.loads(line.strip())
                    
                    # 提取所需字段
                    data_item = {
                        'id': item.get('id', f'item_{line_num}'),
                        'question': item.get('question', ''),
                        'greedy_answer': item.get('greedy_answer', ''),
                        'y_correct': item.get('y_correct', 0),
                        'agreement_rate': item.get('agreement_rate', 0.0),
                        'entropy': item.get('entropy', 0.0),
                        'first_second_difference': item.get('first_second_difference', 0.0),
                    }
                    
                    # 验证必要字段
                    if not data_item['question']:
                        print(f"警告: 行 {line_num} 缺少question字段，跳过")
                        continue
                    
                    self.data.append(data_item)
                    
                except json.JSONDecodeError as e:
                    print(f"警告: 行 {line_num} JSON解析错误: {e}，跳过")
                    continue
                except Exception as e:
                    print(f"警告: 行 {line_num} 处理错误: {e}，跳过")
                    continue
        
        print(f"成功加载 {len(self.data)} 条数据")
    
    def __len__(self) -> int:
        """返回数据集大小。"""
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """获取单个数据项。

        Args:
            idx: 数据索引

        Returns:
            包含以下字段的字典:
                - prompt: 格式化后的prompt字符串（question部分）
                - full_sequence: 完整序列（question + greedy_answer）
                - y_correct: 正确答案标签 (0/1)
                - agreement_rate: 一致性指标
                - entropy: 熵值
                - first_second_difference: 主次答案占比差
                - id: 数据ID
        """
        item = self.data[idx]
        
        # 使用format_prompt构建prompt（question部分）
        prompt = format_prompt(
            question=item['question'],
            tokenizer=self.tokenizer,
            dataset_name=self.dataset_name
        )
        
        # 构建完整序列（question + greedy_answer）
        greedy_answer = item.get('greedy_answer', '')
        if greedy_answer:
            full_sequence = prompt + greedy_answer
        else:
            # 如果没有greedy_answer，使用prompt作为完整序列（但这种情况不应该发生）
            full_sequence = prompt
        
        return {
            'prompt': prompt,
            'full_sequence': full_sequence,
            'y_correct': float(item['y_correct']),
            'agreement_rate': float(item['agreement_rate']),
            'entropy': float(item['entropy']),
            'first_second_difference': float(item['first_second_difference']),
            'id': item['id'],
            'question': item['question'],  # 保留用于调试
            'greedy_answer': item['greedy_answer'],  # 保留用于调试
        }
    
    def get_consistency_metrics(self, idx: int) -> Dict[str, float]:
        """获取一致性指标。

        Args:
            idx: 数据索引

        Returns:
            包含一致性指标的字典
        """
        item = self.data[idx]
        return {
            'agreement_rate': float(item['agreement_rate']),
            'entropy': float(item['entropy']),
            'first_second_difference': float(item['first_second_difference']),
        }

