"""Frozen Backbone模块。

加载Qwen3-4B模型，提取指定层的hidden states用于训练置信度预测MLP。
核心功能：
1. 使用forward方法生成answer tokens并提取hidden states（训练时使用）
2. 使用generate方法生成答案并提取hidden states（测试时使用）
"""
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class FrozenBackboneExtractor:
    """冻结的Backbone提取器。

    加载预训练模型，冻结所有参数，用于提取hidden states。
    """

    def __init__(
        self,
        model_path: str = "/root/models/Qwen3-4B-Instruct",
        device: str = "cuda",
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        do_sample: bool = False,
    ) -> None:
        """初始化Frozen Backbone。

        Args:
            model_path: 模型路径
            device: 设备
            max_new_tokens: 最大生成token数
            temperature: 温度参数（greedy时设为1.0）
            do_sample: 是否采样（greedy时设为False）
        """
        self.model_path = model_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample
        
        print(f"正在加载模型: {model_path}")
        
        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # decoder-only模型应使用左填充以确保生成正确
        self.tokenizer.padding_side = 'left'
        
        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            device_map=device,
            trust_remote_code=True
        )
        
        # 设置为eval模式
        self.model.eval()
        
        # 冻结所有参数
        for param in self.model.parameters():
            param.requires_grad = False
        
        # 计算2/3层索引（向下取整）
        num_layers = self.model.config.num_hidden_layers
        self.layer_idx = int(num_layers * 2 / 3)
        
        print(f"模型信息:")
        print(f"  - 总层数: {num_layers}")
        print(f"  - 提取层索引: {self.layer_idx} (2/3向下取整)")
        print(f"  - Hidden维度: {self.model.config.hidden_size}")
        print(f"  - 模型已冻结，所有参数requires_grad=False")
        
        # Profiling统计
        self.profiling_stats = {
            'generation_times': [],  # 生成answer tokens的时间
            'extraction_times': [],  # 提取hidden states的时间
            'total_times': [],  # 总时间
        }
    
    @torch.no_grad()
    def _extract_from_generate_outputs(
        self,
        outputs: Any,
        generated_ids: torch.Tensor,
        prompt_lengths: np.ndarray,
    ) -> torch.Tensor:
        """从generate()的输出中提取hidden states（generate方法的辅助函数）。
        
        从generate返回的hidden_states中提取指定层的hidden states，并进行mean pooling。
        
        Args:
            outputs: model.generate()的返回结果
            generated_ids: 生成的完整序列 [batch, total_len]
            prompt_lengths: Prompt长度数组 [batch]
            
        Returns:
            pooled_hidden: [batch, hidden_dim] - answer tokens的mean pooled hidden states
            
        Raises:
            ValueError: 如果hidden_states结构不满足预期
        """
        # 检查是否有hidden_states
        if not hasattr(outputs, 'hidden_states') or outputs.hidden_states is None:
            raise ValueError(
                "generate()输出中没有hidden_states。"
                "请确保调用generate()时设置了output_hidden_states=True"
            )
        
        # generate返回的hidden_states结构：
        # - outputs.hidden_states是一个tuple，长度为生成步骤数
        # - 每个元素是一个tuple，包含所有层的hidden states
        # - 每个层的hidden state形状是[batch_size, 1, hidden_dim]（只包含当前生成的token）
        if not isinstance(outputs.hidden_states, (tuple, list)):
            raise ValueError(
                f"generate().hidden_states结构不符合预期："
                f"期望tuple或list，实际类型为{type(outputs.hidden_states)}"
            )
        
        batch_size = generated_ids.shape[0]
        num_generation_steps = len(outputs.hidden_states)
        
        if num_generation_steps == 0:
            raise ValueError(
                "generate().hidden_states为空，没有生成步骤的hidden states"
            )
        
        # 收集所有生成步骤的指定层的hidden states
        # 目标层索引：self.layer_idx + 1（因为第0个是embedding层）
        target_layer_idx = self.layer_idx + 1
        
        # 存储每个步骤的hidden states
        step_hidden_states = []
        
        for step_idx in range(num_generation_steps):
            step_hidden_states_tuple = outputs.hidden_states[step_idx]
            
            # 检查结构：应该是tuple或list，包含所有层的hidden states
            if not isinstance(step_hidden_states_tuple, (tuple, list)):
                raise ValueError(
                    f"生成步骤{step_idx}的hidden_states结构不符合预期："
                    f"期望tuple或list，实际类型为{type(step_hidden_states_tuple)}"
                )
            
            # 检查是否有足够的层
            if len(step_hidden_states_tuple) <= target_layer_idx:
                raise ValueError(
                    f"生成步骤{step_idx}的hidden_states层数不足："
                    f"需要至少{target_layer_idx + 1}层，实际只有{len(step_hidden_states_tuple)}层"
                )
            
            # 提取指定层的hidden state
            # 形状应该是[batch_size, 1, hidden_dim]（只包含当前生成的token）
            layer_hidden = step_hidden_states_tuple[target_layer_idx]
            
            if not isinstance(layer_hidden, torch.Tensor):
                raise ValueError(
                    f"生成步骤{step_idx}第{target_layer_idx}层的hidden state不是torch.Tensor："
                    f"实际类型为{type(layer_hidden)}"
                )
            
            # 检查形状：应该是[batch_size, 1, hidden_dim]或[batch_size, hidden_dim]
            if len(layer_hidden.shape) == 2:
                # [batch_size, hidden_dim] -> 扩展为[batch_size, 1, hidden_dim]
                layer_hidden = layer_hidden.unsqueeze(1)
            elif len(layer_hidden.shape) == 3:
                # [batch_size, seq_len, hidden_dim]，取最后一个token
                if layer_hidden.shape[1] > 1:
                    layer_hidden = layer_hidden[:, -1:, :]  # 只取最后一个token
            else:
                raise ValueError(
                    f"生成步骤{step_idx}第{target_layer_idx}层的hidden state形状不符合预期："
                    f"期望2D或3D tensor，实际形状为{layer_hidden.shape}"
                )
            
            step_hidden_states.append(layer_hidden)
        
        if len(step_hidden_states) == 0:
            raise ValueError("未能提取任何生成步骤的hidden states")
        
        # 堆叠所有步骤的hidden states
        # step_hidden_states: list of [batch_size, 1, hidden_dim]
        # 堆叠后: [batch_size, num_steps, hidden_dim]
        answer_hidden_states = torch.cat(step_hidden_states, dim=1)  # [batch_size, num_steps, hidden_dim]
        
        # 计算每个样本的实际answer长度（排除padding）
        # generated_ids: [batch_size, total_len]
        # prompt_lengths: [batch] (numpy array)
        # 注意：num_generation_steps 是实际生成的步骤数，可能小于 max_new_tokens
        batch_size = answer_hidden_states.shape[0]
        pooled_hidden_list = []
        
        for i in range(batch_size):
            prompt_len = int(prompt_lengths[i])
            total_len = generated_ids.shape[1]
            answer_len = total_len - prompt_len
            
            # 实际可用的hidden states数量（生成步骤数）
            available_steps = answer_hidden_states.shape[1]
            
            if answer_len > 0 and available_steps > 0:
                # 提取answer tokens的hidden states
                # 使用实际生成的步骤数（可能小于answer_len，如果提前结束）
                actual_steps = min(answer_len, available_steps)
                answer_hidden = answer_hidden_states[i, :actual_steps, :]  # [actual_steps, hidden_dim]
                
                # Mean pooling
                if answer_hidden.shape[0] > 0:
                    pooled = answer_hidden.mean(dim=0)  # [hidden_dim]
                else:
                    raise ValueError(
                        f"样本{i}的answer hidden states形状异常："
                        f"answer_hidden.shape={answer_hidden.shape}"
                    )
            elif available_steps > 0:
                # 如果没有生成任何token（answer_len=0），但hidden_states存在
                # 这种情况不应该发生，直接报错
                raise ValueError(
                    f"样本{i}：answer_len={answer_len}但存在{available_steps}个生成步骤的hidden states，"
                    f"数据不一致"
                )
            else:
                # 如果连一个token都没有，报错
                raise ValueError(
                    f"样本{i}：没有生成任何token，无法提取hidden states"
                )
            
            pooled_hidden_list.append(pooled)
        
        # 堆叠
        pooled_hidden = torch.stack(pooled_hidden_list, dim=0)  # [batch_size, hidden_dim]
        
        return pooled_hidden
    
    @torch.no_grad()
    def extract_hidden_states_with_forward(
        self,
        prompts: List[str],
    ) -> torch.Tensor:
        """使用forward方法提取hidden states（训练时使用，更快）。
        
        流程：
        1. 自回归生成answer tokens（不提取hidden states，只生成）
        2. 一次性forward完整序列，提取所有answer tokens的hidden states
        3. Mean pooling聚合为单个向量
        
        Args:
            prompts: Prompt列表
            
        Returns:
            hidden_states: [batch_size, hidden_dim] - answer tokens的mean pooled hidden states
        """
        # Tokenize
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']
        prompt_lengths = attention_mask.sum(dim=1).cpu().numpy()
        batch_size = input_ids.shape[0]
        
        # 开始总时间统计
        total_start_time = time.time()
        
        # 步骤1：自回归生成answer tokens（不提取hidden states，只生成）
        generation_start_time = time.time()
        
        # 首先forward prompt，获取past_key_values
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,  # 生成阶段不需要hidden states
            return_dict=True,
            use_cache=True,  # 使用KV cache加速
        )
        
        # 获取past_key_values用于后续生成
        past_key_values = outputs.past_key_values
        
        # 获取下一个token（从prompt的最后一个token预测）
        logits = outputs.logits[:, -1, :]  # [batch, vocab_size]
        next_tokens = logits.argmax(dim=-1).unsqueeze(1)  # [batch, 1]
        
        # 存储生成的answer tokens
        generated_tokens = [next_tokens.clone()]
        
        # 检查是否所有样本都生成了EOS
        eos_mask = (next_tokens == self.tokenizer.eos_token_id).squeeze(1)
        finished = eos_mask.clone()
        
        # 自回归生成answer tokens（不提取hidden states）
        for step in range(self.max_new_tokens):
            # 如果所有样本都完成，提前退出
            if finished.all():
                break
            
            # Forward pass（只forward新生成的token，使用past_key_values，不输出hidden_states）
            outputs = self.model(
                input_ids=next_tokens,
                attention_mask=torch.ones(batch_size, 1, device=self.device, dtype=attention_mask.dtype),
                past_key_values=past_key_values,
                output_hidden_states=False,  # 生成阶段不需要hidden states
                return_dict=True,
                use_cache=True,
            )
            
            # 更新past_key_values
            past_key_values = outputs.past_key_values
            
            # 获取下一个token（greedy decoding）
            logits = outputs.logits[:, -1, :]  # [batch, vocab_size]
            next_tokens = logits.argmax(dim=-1).unsqueeze(1)  # [batch, 1]
            
            # 保存生成的token
            generated_tokens.append(next_tokens.clone())
            
            # 更新完成状态
            new_eos_mask = (next_tokens == self.tokenizer.eos_token_id).squeeze(1)
            finished = finished | new_eos_mask
        
        # 记录生成时间
        generation_time = time.time() - generation_start_time
        
        # 步骤2：一次性forward完整序列（prompt + answer tokens），提取hidden states
        extraction_start_time = time.time()
        
        # 拼接完整序列
        generated_ids = torch.cat(generated_tokens, dim=1)  # [batch, num_generated_tokens]
        full_sequences = torch.cat([input_ids, generated_ids], dim=1)  # [batch, prompt_len + num_generated_tokens]
        
        # 创建完整的attention mask
        full_attention_mask = torch.cat([
            attention_mask,
            torch.ones(batch_size, generated_ids.shape[1], device=self.device, dtype=attention_mask.dtype)
        ], dim=1)
        
        # 一次性forward完整序列，提取hidden states
        outputs = self.model(
            input_ids=full_sequences,
            attention_mask=full_attention_mask,
            output_hidden_states=True,  # 现在需要hidden states
            return_dict=True,
        )
        
        # 记录提取时间
        extraction_time = time.time() - extraction_start_time
        
        # 获取指定层的hidden states
        all_hidden_states = outputs.hidden_states
        layer_hidden = all_hidden_states[self.layer_idx + 1]  # [batch, total_len, hidden_dim]
        
        # 提取answer tokens的hidden states并进行mean pooling
        pooled_hidden_list = []
        
        for i in range(batch_size):
            prompt_len = int(prompt_lengths[i])
            total_len = full_sequences.shape[1]
            answer_len = total_len - prompt_len
            
            if answer_len > 0:
                # 提取answer tokens的hidden states
                answer_hidden = layer_hidden[i, prompt_len:total_len, :]  # [answer_len, hidden_dim]
                
                # Mean pooling
                pooled = answer_hidden.mean(dim=0)  # [hidden_dim]
            else:
                raise ValueError(f"样本{i}：没有生成任何answer token，无法提取hidden states")
            
            pooled_hidden_list.append(pooled)
        
        # 堆叠
        pooled_hidden = torch.stack(pooled_hidden_list, dim=0)  # [batch_size, hidden_dim]
        
        # 记录总时间并更新profiling统计
        total_time = time.time() - total_start_time
        self.profiling_stats['generation_times'].append(generation_time)
        self.profiling_stats['extraction_times'].append(extraction_time)
        self.profiling_stats['total_times'].append(total_time)
        
        return pooled_hidden
    
    @torch.no_grad()
    def generate(
        self,
        prompts: List[str],
        return_hidden_states: bool = True,
    ) -> Tuple[List[str], Optional[torch.Tensor]]:
        """生成答案并提取hidden states（测试时使用）。
        
        使用model.generate()生成答案，并从输出中直接提取hidden states。
        注意：训练和Epoch 0统计应使用extract_hidden_states_with_forward()以获得更好性能。

        Args:
            prompts: Prompt列表
            return_hidden_states: 是否返回hidden states

        Returns:
            (generated_texts, hidden_states)元组:
                - generated_texts: 生成的文本列表
                - hidden_states: [batch_size, hidden_dim] 或 None
        """
        # Tokenize
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']
        prompt_lengths = attention_mask.sum(dim=1).cpu().numpy()
        
        # 生成（greedy），启用优化选项
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.do_sample,
            output_hidden_states=return_hidden_states,
            return_dict_in_generate=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            use_cache=True,  # 启用KV cache优化
            output_scores=False,  # 不输出scores以减少计算
        )
        
        # 解码生成的文本
        generated_ids = outputs.sequences
        generated_texts = self.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )
        
        # 提取hidden states
        hidden_states = None
        if return_hidden_states:
            # 从generate的输出中直接提取（避免二次forward）
            # 如果结构不满足预期，会直接抛出异常
            hidden_states = self._extract_from_generate_outputs(
                outputs, generated_ids, prompt_lengths
            )
        
        return generated_texts, hidden_states
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息。

        Returns:
            包含模型信息的字典
        """
        return {
            'model_path': self.model_path,
            'num_layers': self.model.config.num_hidden_layers,
            'layer_idx': self.layer_idx,
            'hidden_size': self.model.config.hidden_size,
            'max_new_tokens': self.max_new_tokens,
            'temperature': self.temperature,
            'do_sample': self.do_sample,
        }
    
    def get_profiling_stats(self) -> Dict[str, Any]:
        """获取profiling统计信息。
        
        Returns:
            包含时间统计的字典
        """
        if not self.profiling_stats['generation_times']:
            return {
                'generation_time_mean': 0.0,
                'generation_time_total': 0.0,
                'extraction_time_mean': 0.0,
                'extraction_time_total': 0.0,
                'total_time_mean': 0.0,
                'total_time_total': 0.0,
                'num_calls': 0,
            }
        
        gen_times = self.profiling_stats['generation_times']
        ext_times = self.profiling_stats['extraction_times']
        total_times = self.profiling_stats['total_times']
        
        return {
            'generation_time_mean': sum(gen_times) / len(gen_times),
            'generation_time_total': sum(gen_times),
            'extraction_time_mean': sum(ext_times) / len(ext_times),
            'extraction_time_total': sum(ext_times),
            'total_time_mean': sum(total_times) / len(total_times),
            'total_time_total': sum(total_times),
            'num_calls': len(gen_times),
        }
    
    def reset_profiling_stats(self) -> None:
        """重置profiling统计信息。"""
        self.profiling_stats = {
            'generation_times': [],
            'extraction_times': [],
            'total_times': [],
        }

