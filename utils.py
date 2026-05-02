"""
工具函数集合，包括文本生成、公用格式化等。
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import re
from typing import Iterable, List, Sequence, TYPE_CHECKING

import torch

from model_loader import ModelLoader

if TYPE_CHECKING:  # pragma: no cover - 类型检查专用
    from vllm_runner import VLLMConfig

_USE_VLLM_BACKEND = False


def ensure_json_file(path: Path, default_content: Sequence | dict | None = None) -> None:
    """
    确保 JSON 文件存在，不存在则创建并写入默认内容。
    """
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    content = default_content if default_content is not None else []
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Sequence | dict:
    """
    读取 JSON 文件并返回 Python 对象。
    """
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# Pattern to match flat embedding fields (embedding, category_embedding).
# summary_embedding is a nested list [[e0], [e1], [e2]] and is handled separately.
_EMBEDDING_PATTERN = re.compile(r'("(?:embedding|category_embedding)"\s*:\s*)\[(.*?)\]', re.DOTALL)

# Pattern to compact nested summary_embedding: "summary_embedding": [[...],[...],[...]]
_SUMMARY_EMBEDDING_PATTERN = re.compile(
    r'("summary_embedding"\s*:\s*)\[\s*\[(.*?)\]\s*,\s*\[(.*?)\]\s*,\s*\[(.*?)\]\s*\]',
    re.DOTALL,
)


def write_json(path: Path, data: Sequence | dict) -> None:
    """
    将数据写入 JSON 文件。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    payload = _flatten_embeddings(payload)
    path.write_text(payload, encoding="utf-8")


def _flatten_embeddings(payload: str) -> str:
    """
    让所有 embedding 数组（embedding, category_embedding, summary_embedding）保持单行，
    避免打断 JSON 可读性。可以通过 Alt+Z 换行查看。
    """
    def _replacer(match: re.Match[str]) -> str:
        prefix = match.group(1)
        body = match.group(2)
        # 移除所有换行和多余空格，保持单行格式
        compact = ",".join(part.strip() for part in body.split(",") if part.strip())
        return f"{prefix}[{compact}]"

    def _summary_replacer(match: re.Match[str]) -> str:
        prefix = match.group(1)
        bodies = [match.group(i) for i in range(2, 5)]
        compact_parts = []
        for body in bodies:
            compact = ",".join(part.strip() for part in body.split(",") if part.strip())
            compact_parts.append(f"[{compact}]")
        return f'{prefix}[{",".join(compact_parts)}]'

    payload = _EMBEDDING_PATTERN.sub(_replacer, payload)
    payload = _SUMMARY_EMBEDDING_PATTERN.sub(_summary_replacer, payload)
    return payload


def simple_similarity(text: str, query: str) -> float:
    """
    基于词袋的极简相似度，主要用于示例级检索。
    """
    if not text or not query:
        return 0.0
    text_tokens = set(text.lower().split())
    query_tokens = set(query.lower().split())
    if not text_tokens or not query_tokens:
        return 0.0
    overlap = text_tokens & query_tokens
    return len(overlap) / math.sqrt(len(text_tokens) * len(query_tokens))


def format_memories(memories: Iterable[dict]) -> str:
    """
    将记忆条目格式化成可读字符串。
    """
    lines: List[str] = []
    for item in memories:
        # title = item.get("title") or ""
        content = item.get("content") or ""
        # lines.append(f"- {title}: {content}")
        lines.append(f"{content}")
    return "\n".join(lines) if lines else "None"

def configure_generation_backend(engine: str = "hf", vllm_config: "VLLMConfig | None" = None) -> None:
    """
    切换文本生成后端。
    """
    global _USE_VLLM_BACKEND
    engine = engine.lower()
    if engine == "vllm":
        if vllm_config is None:
            raise ValueError("启用 vLLM 时必须提供 VLLMConfig。")
        from vllm_runner import VLLMEngine

        VLLMEngine.configure(vllm_config)
        _USE_VLLM_BACKEND = True
    else:
        _USE_VLLM_BACKEND = False


def generate_text(
    prompt: str, 
    max_new_tokens: int | None = None, 
    temperature: float | None = None,
    system_prompt: str | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    enable_thinking: bool = True,
) -> str:
    """
    使用单例模型执行文本生成。
    
    Args:
        prompt: 用户输入的提示词
        max_new_tokens: 最大生成 token 数
        temperature: 生成温度
        system_prompt: 可选的系统提示词，如果为 None 则只使用 user 字段
        top_p: top-p 采样参数
        top_k: top-k 采样参数
    """
    # 检查是否为模型身份相关的问题

    if _USE_VLLM_BACKEND:
        from vllm_runner import VLLMEngine

        try:
            return VLLMEngine.generate(
                prompt,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            # 向后兼容不支持 enable_thinking 的 vLLM 版本
            return VLLMEngine.generate(
                prompt,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )

    tokenizer, model = ModelLoader.get_tokenizer_model()
    gen_kwargs = ModelLoader.get_generation_kwargs().copy()
    if max_new_tokens is not None:
        gen_kwargs["max_new_tokens"] = max_new_tokens
    if temperature is not None:
        gen_kwargs["temperature"] = temperature
    if top_p is not None:
        gen_kwargs["top_p"] = top_p
    if top_k is not None:
        gen_kwargs["top_k"] = top_k

    # 处理 system prompt 和 prompt
    if system_prompt and system_prompt.strip():
        print("enable_thinking: ", enable_thinking)
        # 如果 tokenizer 支持 chat template，使用它
        if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template is not None:
            messages = []
            messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            try:
                formatted_prompt = tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                # 兼容不支持 enable_thinking 的 tokenizer
                print("Not support enable_thinking")
                formatted_prompt = tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=True,
                )
        else:
            # 如果不支持 chat template，手动拼接
            formatted_prompt = f"{system_prompt}\n\n{prompt}"
    else:
        # 如果没有 system prompt，只有 user 字段
        if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template is not None:
            messages = [{"role": "user", "content": prompt}]
            try:
                formatted_prompt = tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                formatted_prompt = tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=True,
                )
        else:
            # 如果不支持 chat template，直接使用 prompt
            formatted_prompt = prompt
    # print("--------------------------------------------------")
    # print(formatted_prompt)
    # print("--------------------------------------------------")
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=gen_kwargs["max_new_tokens"],
            temperature=gen_kwargs["temperature"],
            top_p=gen_kwargs.get("top_p"),
            top_k=gen_kwargs.get("top_k"),
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_ids = outputs[0][input_length:]
    if len(generated_ids) == 0:
        # 模型未生成新 token，回退到完整解码
        return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def generate_text_batch(
    prompts: Sequence[str],
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    system_prompts: Sequence[str | None] | str | None = None,
    batch_size: int | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    enable_thinking: bool = True,
) -> List[str]:
    """
    批量生成多条文本，在 vLLM 后端下并行运行，在 HF 路径下顺序执行。
    """
    if not prompts:
        return []

    if isinstance(system_prompts, str) or system_prompts is None:
        sys_prompts = [system_prompts] * len(prompts)
    else:
        if len(system_prompts) != len(prompts):
            raise ValueError("system_prompts 长度必须与 prompts 相同。")
        sys_prompts = list(system_prompts)

    if _USE_VLLM_BACKEND:
        from vllm_runner import VLLMEngine

        results: List[str] = []
        effective_batch = batch_size or len(prompts)
        if effective_batch <= 0:
            effective_batch = len(prompts)
        for start in range(0, len(prompts), effective_batch):
            end = start + effective_batch
            batch_prompts = prompts[start:end]
            batch_system_prompts = sys_prompts[start:end]
            try:
                results.extend(
                    VLLMEngine.generate_batch(
                        batch_prompts,
                        system_prompts=batch_system_prompts,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        enable_thinking=enable_thinking,
                    )
                )
            except TypeError:
                # 向后兼容不支持 enable_thinking 的 vLLM 版本
                results.extend(
                    VLLMEngine.generate_batch(
                        batch_prompts,
                        system_prompts=batch_system_prompts,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                    )
                )
        return results

    results: List[str] = []
    for prompt, system_prompt in zip(prompts, sys_prompts):
        results.append(
            generate_text(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                system_prompt=system_prompt,
                top_p=top_p,
                top_k=top_k,
                enable_thinking=enable_thinking,
            )
        )
    return results


def timestamp() -> str:
    """
    返回简单时间戳字符串。
    """
    return str(int(time.time()))

def extract_question(text):
    # 使用正则表达式提取两个标签之间的文本
    # match = re.search(r'\[New Question Begin\](.*?)\[New Question End\]', text, re.DOTALL)
    match = re.search(r'<question>(.*?)</question>', text, re.DOTALL)
    
    # 如果找到了匹配项，则返回提取的文本
    if match:
        return match.group(1).strip()  # 去除首尾的空白字符
    else:
        return None  # 如果没有匹配的部分，返回 None

def extract_answer(text):
    # # 使用正则表达式提取两个标签之间的文本
    # match = re.search(r'\[Final Answer to New Question Begin\](.*?)\[Final Answer to New Question End\]', text, re.DOTALL)
    
    # # 如果找到了匹配项
    # if match:
    #     answer_text = match.group(1).strip()  # 去除首尾的空白字符
        
    #     # 提取 \boxed{} 中的内容
    #     boxed_match = re.search(r'\\boxed{(.*?)}', answer_text)
        
    #     # 如果找到了 \boxed{}，返回其中的内容
    #     if boxed_match:
    #         return boxed_match.group(1).strip()  # 去除首尾的空白字符
    #     else:
    #         return None  # 如果没有找到 \boxed{} 内容
    # else:
    #     return None  # 如果没有匹配到答案部分，返回 None
    match_section = re.search(r'</question>(.*)$', text, re.DOTALL)

    # 如果找到了匹配项
    if match_section:
        # group(1) 包含 </question> 之后的所有文本
        section_text = match_section.group(1).strip()

        # 2. 从这部分文本中提取 \boxed{} 中的内容
        # 使用原始字符串 r'\\boxed{(.*?)}' 来正确匹配 LaTeX 的 \boxed{} 格式
        boxed_match = re.search(r'boxed{(.*?)}', section_text, re.DOTALL)

        # 如果找到了 \boxed{}
        if boxed_match:
            # group(1) 包含 \boxed{} 内部的文本
            return boxed_match.group(1).strip()
        else:
            # 如果没有找到 \boxed{} 内容
            return None
    else:
        # 如果没有匹配到 </question> 标签
        return None

def extract_reasoning(text):
    # 使用正则表达式提取两个标签之间的文本
    match = re.search(r'\[Think Begin\](.*?)\[Think End\]', text, re.DOTALL)
    
    # 如果找到了匹配项，则返回提取的文本
    if match:
        return match.group(1).strip()  # 去除首尾的空白字符
    else:
        return None  # 如果没有匹配的部分，返回 None


def extract_solution_answer(text):
    # # 使用正则表达式提取两个标签之间的文本
    # match = re.search(r'\[Final Answer Begin\](.*?)\[Final Answer End\]', text, re.DOTALL)
    
    # # 如果找到了匹配项
    # if match:
    #     answer_text = match.group(1).strip()  # 去除首尾的空白字符
        
    #     # 提取 \boxed{} 中的内容
    #     boxed_match = re.search(r'\\boxed{(.*?)}', answer_text)
        
    #     # 如果找到了 \boxed{}，返回其中的内容
    #     if boxed_match:
    #         return boxed_match.group(1).strip()  # 去除首尾的空白字符
    #     else:
    #         return None  # 如果没有找到 \boxed{} 内容
    # else:
    #     return None  # 如果没有匹配到答案部分，返回 None
    # match = re.search(r'\[Final Answer Begin\](.*?)\[Final Answer End\]', text, re.DOTALL)
    
    # # 使用正则表达式提取两个标签之间的文本
    # match = re.search(r'<\think>(.*?)', text, re.DOTALL)
    # # 如果找到了匹配项
    # if match:
    #     answer_text = match.group(1).strip()  # 去除首尾的空白字符
    #     boxed_match = re.search(r'oxed{(.*)}', text, re.DOTALL)

    #     # 如果找到了 \boxed{}
    #     if boxed_match:
    #         # group(1) 包含 \boxed{} 内部的文本
    #         # strip() 去除首尾空白，如 \boxed{ \frac{756}{71} }
    #         return boxed_match.group(1).strip()
    #     else:
    #         # 如果没有找到 \boxed{} 内容
    #         return None
    # else:
    #     return None

    if '</think>' in text:
        match = re.search(r'</think>.*?oxed{(.*?)}', text, re.DOTALL)
    else:
        match = re.search(r'.*?oxed{(.*?)}', text, re.DOTALL)

    # 如果找到了匹配项
    if match:
        # group(1) 包含 \boxed{} 内部的文本，strip() 去除首尾空白
        return match.group(1).strip()
    else:
        # 如果没有找到 \boxed{} 内容
        return None