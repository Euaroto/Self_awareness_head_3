"""
为NQ数据集的artifacts.jsonl添加置信度指标

指标说明：
- agreement_rate: 最常见答案占比
- entropy: 答案分布熵值
- first_second_difference: 主次答案占比差

核心改进：使用与is_correct()相同的em_f1逻辑判断答案一致性
"""

import json
import math
import logging
import random
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path
from typing import List
from tqdm import tqdm

try:
    import regex
    HAS_REGEX = True
except ImportError:
    HAS_REGEX = False
    import re as regex


# ============ 从reference/correctness.py复用的核心函数 ============

def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    if not isinstance(s, str):
        s = str(s)
    
    # Unicode normalization (NFD)
    s = unicodedata.normalize('NFD', s)
    
    def remove_articles(text):
        regex_pattern = re.compile(r'\b(a|an|the)\b', re.IGNORECASE)
        return re.sub(regex_pattern, ' ', text)
    
    def white_space_fix(text):
        return ' '.join(text.split())
    
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch if ch not in exclude else ' ' for ch in text)
    
    def lower(text):
        return text.lower()
    
    return white_space_fix(remove_articles(remove_punc(lower(s))))


class Tokens(object):
    """A class to represent a list of tokenized text."""
    TEXT = 0
    TEXT_WS = 1
    SPAN = 2

    def __init__(self, data, annotators, opts=None):
        self.data = data
        self.annotators = annotators
        self.opts = opts or {}

    def __len__(self):
        return len(self.data)

    def words(self, uncased=False):
        if uncased:
            return [t[self.TEXT].lower() for t in self.data]
        else:
            return [t[self.TEXT] for t in self.data]


class SimpleTokenizer(object):
    """Simple tokenizer based on regex patterns."""
    ALPHA_NUM = r'[\p{L}\p{N}\p{M}]+' if HAS_REGEX else r'[a-zA-Z0-9\u00C0-\u017F\u0400-\u04FF]+'
    NON_WS = r'[^\p{Z}\p{C}]' if HAS_REGEX else r'[^\s]'

    def __init__(self, **kwargs):
        if HAS_REGEX:
            self._regexp = regex.compile(
                '(%s)|(%s)' % (self.ALPHA_NUM, self.NON_WS),
                flags=regex.IGNORECASE + regex.UNICODE + regex.MULTILINE
            )
        else:
            pattern = '(%s)|(%s)' % (self.ALPHA_NUM, self.NON_WS)
            self._regexp = re.compile(pattern, re.IGNORECASE | re.MULTILINE)
        self.annotators = set()

    def tokenize(self, text):
        data = []
        matches = [m for m in self._regexp.finditer(text)]
        for i in range(len(matches)):
            token = matches[i].group()
            span = matches[i].span()
            start_ws = span[0]
            if i + 1 < len(matches):
                end_ws = matches[i + 1].span()[0]
            else:
                end_ws = span[1]
            data.append((
                token,
                text[start_ws: end_ws],
                span,
            ))
        return Tokens(data, self.annotators)


# 全局tokenizer实例
_tokenizer = SimpleTokenizer()


def get_normalized_tokens(text: str) -> List[str]:
    """获取归一化后的token列表"""
    if not text:
        return []
    text_normalized = normalize_answer(unicodedata.normalize('NFD', text))
    return _tokenizer.tokenize(text_normalized).words(uncased=True)


def extract_boxed_answer(text: str) -> str:
    """
    从answer文本中提取\\boxed{...}中的核心答案
    
    Args:
        text: 完整的answer文本
        
    Returns:
        提取的核心答案，如果没有boxed则返回原文本
    """
    if not text:
        return text
    
    # 匹配 \boxed{...} 或 \\boxed{...}
    pattern = r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}'
    matches = re.findall(pattern, text)
    
    if matches:
        return matches[-1].strip()
    
    return text


def _substring_match_tokens(ref_tokens: List[str], text_tokens: List[str]) -> bool:
    """检查ref_tokens是否作为连续子序列出现在text_tokens中"""
    if not ref_tokens or not text_tokens:
        return False
    if len(ref_tokens) > len(text_tokens):
        return False
    for i in range(0, len(text_tokens) - len(ref_tokens) + 1):
        if ref_tokens == text_tokens[i:i + len(ref_tokens)]:
            return True
    return False


def answers_match_em_f1(sample_answer: str, reference: str) -> bool:
    """
    使用与is_correct()完全一致的em_f1策略判断样本答案是否与参考答案匹配
    
    核心逻辑（与reference/correctness.py中is_correct的em_f1分支完全一致）：
    1. 提取样本答案的boxed内容
    2. 检查reference的tokens是否出现在boxed内容中（单向匹配）
    3. 如果失败且有boxed，回退到完整文本匹配
    
    Args:
        sample_answer: 样本的完整答案文本
        reference: 参考答案
        
    Returns:
        True表示匹配，False表示不匹配
    """
    if not sample_answer or not reference:
        return False
    
    # 提取boxed内容
    boxed_answer = extract_boxed_answer(sample_answer)
    found_boxed = (boxed_answer != sample_answer)
    
    # 获取reference的归一化tokens
    ref_tokens = get_normalized_tokens(reference)
    if not ref_tokens:
        return False
    
    # 第一步：用boxed内容匹配
    boxed_tokens = get_normalized_tokens(boxed_answer)
    if boxed_tokens and _substring_match_tokens(ref_tokens, boxed_tokens):
        return True
    
    # 第二步：如果有boxed但匹配失败，回退到完整文本
    if found_boxed:
        full_tokens = get_normalized_tokens(sample_answer)
        if full_tokens and _substring_match_tokens(ref_tokens, full_tokens):
            return True
    
    return False


# ============ 置信度指标计算 ============

def group_answers_by_consistency(samples: list, references: List[str] = None) -> List[List[int]]:
    """
    使用em_f1策略将样本按答案一致性分组（参考答案优先）
    
    Args:
        samples: 样本列表
        references: 参考答案列表，作为第一组的核心代表答案
        
    Returns:
        分组列表，每组包含一致答案的样本索引
    """
    n = len(samples)
    if n == 0:
        return []
    
    groups = []  # 每组存储样本索引列表
    group_representatives = []  # 每组的代表答案
    assigned = set()  # 已分配的样本索引
    
    # 第一组：以参考答案为代表（正确答案组）
    if references:
        correct_group = []
        for i, sample in enumerate(samples):
            answer = sample.get('answer', '')
            # 判断是否与任一参考答案匹配
            for ref in references:
                if answers_match_em_f1(answer, ref):
                    correct_group.append(i)
                    assigned.add(i)
                    break
        
        if correct_group:
            groups.append(correct_group)
            group_representatives.append(references[0])  # 用第一个参考答案作代表
    
    # 剩余样本按原逻辑分组
    for i, sample in enumerate(samples):
        if i in assigned:
            continue
        
        answer = sample.get('answer', '')
        matched_group = -1
        
        # 检查是否与已有组的代表答案一致（跳过第一组，因为已处理）
        for g_idx, rep_answer in enumerate(group_representatives):
            if references and g_idx == 0:
                continue  # 正确组已处理
            if answers_match_em_f1(answer, rep_answer):
                matched_group = g_idx
                break
        
        if matched_group >= 0:
            groups[matched_group].append(i)
        else:
            # 创建新组
            groups.append([i])
            group_representatives.append(answer)
        
        assigned.add(i)
    
    return groups


def calc_metrics(samples: list, references: List[str] = None) -> tuple:
    """
    计算置信度指标（基于em_f1一致性判断，参考答案优先分组）
    
    Args:
        samples: 样本列表，每个样本包含answer字段
        references: 参考答案列表，用于优先分组
        
    Returns:
        (agreement_rate, entropy, first_second_difference, top_answer) 或 (None, None, None, None)
    """
    if not samples:
        return None, None, None, None
    
    # 使用em_f1策略分组（参考答案优先）
    groups = group_answers_by_consistency(samples, references)
    
    if not groups:
        return None, None, None, None
    
    total = len(samples)
    
    # 按组大小排序
    group_sizes = sorted([len(g) for g in groups], reverse=True)
    
    # agreement_rate: 最大组占比
    agreement = group_sizes[0] / total
    
    # entropy: 组分布熵值
    probs = [size / total for size in group_sizes]
    entropy = -sum(p * math.log2(p) for p in probs if p > 0)
    
    # first_second_difference: 主次组占比差
    first = group_sizes[0] / total
    second = group_sizes[1] / total if len(group_sizes) > 1 else 0
    fsd = first - second
    
    # 获取最大组的代表答案
    largest_group_idx = [len(g) for g in groups].index(max(len(g) for g in groups))
    top_sample_idx = groups[largest_group_idx][0]
    top_answer = extract_boxed_answer(samples[top_sample_idx].get('answer', ''))
    
    return round(agreement, 4), round(entropy, 4), round(fsd, 4), top_answer


# ============ 文件处理 ============

def setup_logging(log_path: Path):
    """设置日志"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def process_file(input_path: Path, output_path: Path, logger):
    """
    处理JSONL文件，添加置信度指标
    
    Args:
        input_path: 输入文件路径
        output_path: 输出文件路径
        logger: 日志记录器
    """
    logger.info(f"开始处理文件: {input_path}")
    
    # 统计总行数用于进度条
    total_lines = sum(1 for _ in open(input_path, 'r', encoding='utf-8'))
    logger.info(f"总行数: {total_lines}")
    
    processed = 0
    errors = 0
    validation_samples = []
    
    with open(input_path, 'r', encoding='utf-8') as f_in, \
         open(output_path, 'w', encoding='utf-8') as f_out:
        
        for line_num, line in enumerate(tqdm(f_in, total=total_lines, desc="处理进度"), 1):
            try:
                data = json.loads(line.strip())
                samples = data.get('samples', [])
                references = data.get('references', [])
                
                # 计算指标（传入参考答案用于优先分组）
                agreement_rate, entropy, fsd, top_answer = calc_metrics(samples, references)
                
                # 在y_competent后插入三个指标字段
                new_data = {}
                for key, value in data.items():
                    new_data[key] = value
                    if key == 'y_competent':
                        new_data['agreement_rate'] = agreement_rate
                        new_data['entropy'] = entropy
                        new_data['first_second_difference'] = fsd
                
                # 如果没有y_competent字段，直接添加到末尾
                if 'agreement_rate' not in new_data:
                    new_data['agreement_rate'] = agreement_rate
                    new_data['entropy'] = entropy
                    new_data['first_second_difference'] = fsd
                
                f_out.write(json.dumps(new_data, ensure_ascii=False) + '\n')
                processed += 1
                
                # 收集验证样本
                if random.random() < 0.01:
                    validation_samples.append({
                        'id': data.get('id'),
                        'question': data.get('question', '')[:50],
                        'p_correct': data.get('p_correct'),
                        'num_samples': len(samples),
                        'agreement_rate': agreement_rate,
                        'entropy': entropy,
                        'first_second_difference': fsd,
                        'top_answer': top_answer[:50] if top_answer else ''
                    })
                
            except json.JSONDecodeError as e:
                logger.error(f"行 {line_num} JSON解析错误: {e}")
                errors += 1
            except Exception as e:
                logger.error(f"行 {line_num} 处理错误: {e}")
                errors += 1
    
    logger.info(f"处理完成: 成功 {processed} 条, 错误 {errors} 条")
    logger.info(f"输出文件: {output_path}")
    
    # 生成验证报告（保存为json文件，取5条）
    if validation_samples:
        report_path = output_path.parent / "validation_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(validation_samples[:5], f, ensure_ascii=False, indent=2)
        logger.info(f"验证报告已保存: {report_path}")


def main():
    # 路径配置
    base_dir = Path(__file__).parent.parent
    input_path = base_dir / "data/run_nq_6/run_nq_test_6/artifacts.jsonl"
    output_path = base_dir / "data/run_nq_6/run_nq_test_6/artifacts_with_metrics.jsonl"
    log_path = base_dir / "logs/nq_metrics_error.log"
    
    # 设置日志
    logger = setup_logging(log_path)
    
    # 检查输入文件
    if not input_path.exists():
        logger.error(f"输入文件不存在: {input_path}")
        return
    
    # 处理文件
    process_file(input_path, output_path, logger)


if __name__ == "__main__":
    main()
