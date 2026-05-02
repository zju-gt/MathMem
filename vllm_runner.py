"""
vLLM 推理加速引擎封装。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from transformers import AutoTokenizer


@dataclass
class VLLMConfig:
    """
    vLLM 引擎配置。
    """

    model_name_or_path: str
    tokenizer_name_or_path: Optional[str] = None
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    trust_remote_code: bool = True
    enforce_eager: bool = False
    max_new_tokens: int = 32768
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20


class VLLMEngine:
    """
    负责以单例方式管理 vLLM 实例及推理。
    """

    _config: Optional[VLLMConfig] = None
    _llm = None
    _tokenizer = None
    _sampling_params_cls = None

    @classmethod
    def configure(cls, config: VLLMConfig) -> None:
        cls._config = config

    @classmethod
    def _ensure_ready(cls) -> None:
        if cls._llm is not None:
            return
        if cls._config is None:
            raise RuntimeError("请先通过 configure 配置 vLLM 引擎。")
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:  # pragma: no cover - 仅在缺少依赖时报错
            raise RuntimeError("未安装 vLLM，请先 `pip install vllm`。") from exc

        cls._sampling_params_cls = SamplingParams
        cls._llm = LLM(
            model=cls._config.model_name_or_path,
            tensor_parallel_size=cls._config.tensor_parallel_size,
            gpu_memory_utilization=cls._config.gpu_memory_utilization,
            trust_remote_code=cls._config.trust_remote_code,
            enforce_eager=cls._config.enforce_eager,
        )
        tokenizer_path = cls._config.tokenizer_name_or_path or cls._config.model_name_or_path
        cls._tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=cls._config.trust_remote_code,
        )

    @classmethod
    def _build_prompt(cls, prompt: str, system_prompt: Optional[str], enable_thinking: bool = True) -> str:
        tokenizer = cls._tokenizer
        if system_prompt and system_prompt.strip():
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ]
                try:
                    return tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                except TypeError:
                    # 向后兼容不支持 enable_thinking 的 tokenizer 版本
                    return tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
            return f"{system_prompt}\n\n{prompt}"
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            messages = [{"role": "user", "content": prompt}]
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return prompt

    @classmethod
    def _sampling_params(
        cls, max_new_tokens: Optional[int] = None, temperature: Optional[float] = None,
        top_p: Optional[float] = None, top_k: Optional[int] = None
    ):
        return cls._sampling_params_cls(
            max_tokens=max_new_tokens or cls._config.max_new_tokens,
            temperature=temperature if temperature is not None else cls._config.temperature,
            top_p=top_p if top_p is not None else cls._config.top_p,
            top_k=top_k if top_k is not None else cls._config.top_k,
        )

    @classmethod
    def generate(
        cls,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        enable_thinking: bool = True,
    ) -> str:
        results = cls.generate_batch(
            [prompt],
            system_prompts=[system_prompt],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            enable_thinking=enable_thinking,
        )
        return results[0] if results else ""

    @classmethod
    def generate_batch(
        cls,
        prompts: Sequence[str],
        *,
        system_prompts: Sequence[Optional[str]] | Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        enable_thinking: bool = True,
    ) -> List[str]:
        cls._ensure_ready()
        if not prompts:
            return []
        if isinstance(system_prompts, str) or system_prompts is None:
            sys_prompts: List[Optional[str]] = [system_prompts] * len(prompts)
        else:
            if len(system_prompts) != len(prompts):
                raise ValueError("system_prompts 长度必须与 prompts 相同。")
            sys_prompts = list(system_prompts)

        sampling_params = cls._sampling_params(
            max_new_tokens=max_new_tokens, 
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        formatted_prompts = [
            cls._build_prompt(prompt, sys_prompt, enable_thinking=enable_thinking)
            for prompt, sys_prompt in zip(prompts, sys_prompts)
        ]
        outputs = cls._llm.generate(formatted_prompts, sampling_params=sampling_params)
        results: List[str] = []
        for item in outputs:
            if not item.outputs:
                results.append("")
                continue
            results.append(item.outputs[0].text.strip())
        return results


