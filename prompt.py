"""
Prompt templates for different models and tasks
Using apply_chat_template approach from Gnosis-main
"""
from typing import Dict, Optional, Any
from transformers import AutoTokenizer


# Dataset-specific system prompts (from Gnosis-main)
DATASET_SYSTEM_PROMPTS = {
    "nq": "Answer the following question based on your internal knowledge. Put your final answer within \\boxed{}.",
    "hotpotqa": "Answer the following multi-hop question step by step. Put your final answer within \\boxed{}.",
    "mmlu": "You are solving multiple-choice questions. Please reason step by step, and put your final answer with only the choice letter (A, B, C, or D) within \\boxed{}.",
    "gsm8k": "Please reason step by step, and put your final answer within \\boxed{}.",
    "svamp": "Please reason step by step, and put your final answer within \\boxed{}.",
    "multiarith": "Please reason step by step, and put your final answer within \\boxed{}.",
    "asdiv": "Please reason step by step, and put your final answer within \\boxed{}.",
    "strategyqa": "This is a yes/no question. Please reason step by step, and put your final answer (Yes or No) within \\boxed{}.",
}

# Default system prompt
DEFAULT_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

def get_system_prompt(dataset_name: Optional[str] = None) -> str:
    """Get system prompt for a dataset"""
    if dataset_name:
        return DATASET_SYSTEM_PROMPTS.get(dataset_name.lower(), DEFAULT_SYSTEM_PROMPT)
    return DEFAULT_SYSTEM_PROMPT


def _question_with_options(question: str, example: Dict[str, Any], mode: str = "auto") -> str:
    """
    Add multiple-choice options to question (for MMLU, etc.)
    
    Args:
        question: The question text
        example: Example dict that may contain choices
        mode: "auto" (detect if already present), "inline", "newlines", "none"
    
    Returns:
        Question with options appended if applicable
    """
    # Check if example has choices
    has_opts = False
    option_a = option_b = option_c = option_d = None
    
    if "choices" in example and isinstance(example["choices"], list) and len(example["choices"]) >= 4:
        option_a = str(example["choices"][0])
        option_b = str(example["choices"][1])
        option_c = str(example["choices"][2])
        option_d = str(example["choices"][3])
        has_opts = True
    elif all(k in example for k in ["option_a", "option_b", "option_c", "option_d"]):
        option_a = str(example["option_a"])
        option_b = str(example["option_b"])
        option_c = str(example["option_c"])
        option_d = str(example["option_d"])
        has_opts = True
    
    if not has_opts or mode == "none":
        return question
    
    # Check if options are already in question
    def already_inline(q: str) -> bool:
        ql = q.lower()
        return ((" a. " in ql and " b. " in ql and " c. " in ql and " d. " in ql) or
                ("\na." in ql and "\nb." in ql and "\nc." in ql and "\nd." in ql))
    
    if mode == "auto" and already_inline(question):
        return question
    
    # Append options
    if mode == "newlines":
        return f"{question}\n\nA. {option_a}\nB. {option_b}\nC. {option_c}\nD. {option_d}"
    else:  # inline
        return f"{question}  A. {option_a}  B. {option_b}  C. {option_c}  D. {option_d}"


def format_prompt(
    question: str,
    tokenizer: AutoTokenizer,
    dataset_name: Optional[str] = None,
    example: Optional[Dict[str, Any]] = None,
    mcq_append_options: str = "auto"
) -> str:
    """
    Format prompt using tokenizer.apply_chat_template (from Gnosis-main approach)
    
    Args:
        question: The question text
        tokenizer: AutoTokenizer instance (required for apply_chat_template)
        dataset_name: Dataset name (e.g., 'nq', 'gsm8k') for dataset-specific system prompt
        example: Optional example dict (for MCQ options)
        mcq_append_options: How to append MCQ options ("auto", "inline", "newlines", "none")
    
    Returns:
        Formatted prompt string using model's chat template
    """
    # Get system prompt
    system_prompt = get_system_prompt(dataset_name)
    
    # Handle MCQ options if example is provided
    if example and dataset_name and dataset_name.lower() == "mmlu":
        question = _question_with_options(question, example, mode=mcq_append_options)
    
    # Build messages
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})
    
    # Apply chat template
    try:
        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return formatted_prompt
    except Exception as e:
        # Fallback if apply_chat_template fails
        print(f"Warning: apply_chat_template failed: {e}, using fallback format")
        if system_prompt:
            return f"{system_prompt}\n\n{question}\n\n"
        return f"{question}\n\n"


def get_eos_token_id(model_name: str, tokenizer) -> int:
    """Get EOS token ID for a model"""
    model_name_lower = model_name.lower()
    
    if 'llama-3' in model_name_lower or 'llama3' in model_name_lower:
        # Llama 3 uses <|eot_id|>
        try:
            eot_id = tokenizer.convert_tokens_to_ids(['<|eot_id|>'])[0]
            return eot_id
        except:
            pass
    
    # Default to EOS token
    return tokenizer.eos_token_id

