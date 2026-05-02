"""
模型加载模块，负责以单例方式加载本地 Qwen3-8B 模型，避免重复占用显存。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ModelConfig:
    """
    模型配置数据类，用于统一管理模型路径及生成超参。
    """

    model_name_or_path: str = "/home/models/Qwen3-8B"
    device_map: str = "auto"
    dtype: str | torch.dtype = torch.bfloat16
    trust_remote_code: bool = True
    max_new_tokens: int = 32768
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20


class ModelLoader:
    """
    基于单例的模型加载器，确保 Tokenizer 和 Model 仅加载一次。
    """

    _tokenizer = None
    _model = None
    _config: Optional[ModelConfig] = None

    @classmethod
    def configure(cls, config: Optional[ModelConfig] = None) -> None:
        """
        配置模型加载参数（可重复调用，但需在 get 模型前执行）。
        """
        if cls._model or cls._tokenizer:
            return
        if config:
            cls._config = config
        else:
            env_path = os.getenv("QWEN3_MODEL_PATH")
            model_name = env_path if env_path else "Qwen/Qwen3-8B"
            cls._config = ModelConfig(model_name_or_path=model_name)

    @classmethod
    def _ensure_loaded(cls) -> None:
        """
        真正执行模型与分词器的加载，仅在首次调用时触发。
        """
        if cls._model is not None and cls._tokenizer is not None:
            return

        if cls._config is None:
            cls.configure()

        model_path = cls._config.model_name_or_path
        if not Path(model_path).exists() and "/" not in model_path:
            # 既不是本地路径也非 HuggingFace 组织，提示用户确认
            raise FileNotFoundError(
                f"未找到模型路径 {model_path}，请设置 QWEN3_MODEL_PATH 或确保可从 HuggingFace 下载。"
            )

        cls._tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=cls._config.trust_remote_code,
        )
        cls._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=cls._config.device_map,
            dtype=cls._config.dtype,
            trust_remote_code=cls._config.trust_remote_code,
        )

    @classmethod
    def get_tokenizer_model(cls) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
        """
        返回单例 Tokenizer 与 Model。
        """
        cls._ensure_loaded()
        return cls._tokenizer, cls._model

    @classmethod
    def get_generation_kwargs(cls) -> dict:
        """
        提供统一的默认生成参数。
        """
        cls._ensure_loaded()
        return {
            "max_new_tokens": cls._config.max_new_tokens,
            "temperature": cls._config.temperature,
            "top_p": cls._config.top_p,
            "top_k": cls._config.top_k,
        }


