"""
System 1 主程序入口，运行一次线性闭环流程。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import json

from model_loader import ModelConfig, ModelLoader
from utils import configure_generation_backend
from vllm_runner import VLLMConfig
from workflow import LinearWorkflow, WorkflowConfig


def parse_gpu_list(gpu_str: str) -> list[int]:
    """
    解析GPU设备字符串，支持以下格式：
    - "0,1,2,3" -> [0, 1, 2, 3]
    - "0-3" -> [0, 1, 2, 3]
    - "0,2-4,6" -> [0, 2, 3, 4, 6]
    """
    if not gpu_str:
        return []
    
    gpus = []
    parts = gpu_str.split(",")
    for part in parts:
        part = part.strip()
        if "-" in part:
            # 处理范围，如 "0-3"
            start, end = part.split("-", 1)
            try:
                start_idx = int(start.strip())
                end_idx = int(end.strip())
                gpus.extend(range(start_idx, end_idx + 1))
            except ValueError:
                raise ValueError(f"无效的GPU范围格式: {part}")
        else:
            # 处理单个GPU编号
            try:
                gpus.append(int(part))
            except ValueError:
                raise ValueError(f"无效的GPU编号: {part}")
    
    # 去重并排序
    return sorted(list(set(gpus)))


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数。
    """
    parser = argparse.ArgumentParser(description="运行 System 1 线性闭环")
    parser.add_argument(
        "--workspace",
        type=str,
        default="./Memory",
        help="用于存放记忆库 JSON 的工作目录",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/models/Qwen3-8B",
        help="自定义 Qwen3-8B 模型路径（可选）",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=38912,
        help="生成阶段允许的最大新 token 数",
    )
    parser.add_argument(
        "--engine",
        type=str,
        choices=("hf", "vllm"),
        default="vllm",
        help="选择推理后端，默认为 HuggingFace (hf)",
    )
    parser.add_argument(
        "--vllm-tensor-parallel-size",
        type=int,
        default=None,
        help="使用 vLLM 时的 tensor parallel size。如果未指定且使用了 --gpus，将自动设置为GPU数量",
    )
    parser.add_argument(
        "--vllm-gpu-mem",
        type=float,
        default=0.9,
        help="使用 vLLM 时 GPU memory utilization",
    )
    parser.add_argument(
        "--sample-total",
        type=int,
        default=4,
        help="每个阶段的并行采样总次数",
    )
    parser.add_argument(
        "--sample-batch-size",
        type=int,
        default=4,
        help="单次 vLLM 推理的 batch 大小",
    )
    parser.add_argument(
        "--challenger-top-k",
        type=int,
        default=1,
        help="路由给 Challenger 时返回的记忆条目数量",
    )
    parser.add_argument(
        "--solver-top-k",
        type=int,
        default=1,
        help="路由给 Solver 时返回的记忆条目数量",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0,1",
        help="指定使用的GPU设备，支持格式：'0,1,2,3' 或 '0-3' 或 '0,2-4,6'。默认使用所有可用GPU",
    )
    parser.add_argument(
        "--seed-json-path",
        type=str,
        default="/home/Memory/seed_questions_100.json",
        help="可选：指向包含 question 字段的数据集 JSON，用于多轮运行",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help="多轮运行的最大轮数，默认遍历整个数据集",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="多轮运行的起始下标，用于跳过前若干条 seed",
    )
    parser.add_argument(
        "--eval-json-path",
        type=str,
        default=None,
        help="启用 eval 模式时指定输入 JSON（需包含 question/answer 字段）",
    )
    parser.add_argument(
        "--result-dir",
        type=str,
        default="./Result",
        help="指定 eval 结果输出目录，默认为 ./Result",
    )
    return parser.parse_args()


def main() -> None:
    """
    初始化模型与工作流，执行一次闭环。
    """
    args = parse_args()
    
    # 设置GPU设备和tensor_parallel_size
    gpu_list = []
    if args.gpus:
        gpu_list = parse_gpu_list(args.gpus)
        if gpu_list:
            gpu_str = ",".join(map(str, gpu_list))
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_str
            print(f"设置 CUDA_VISIBLE_DEVICES={gpu_str}")
        else:
            print("警告: 解析到的GPU列表为空，将使用所有可用GPU")
    
    # 自动设置tensor_parallel_size
    tensor_parallel_size = args.vllm_tensor_parallel_size
    if args.engine == "vllm":
        if tensor_parallel_size is None:
            # 如果用户未指定tensor_parallel_size，根据GPU数量自动设置
            if gpu_list:
                tensor_parallel_size = len(gpu_list)
                print(f"自动设置 tensor_parallel_size={tensor_parallel_size} (根据GPU数量)")
            else:
                tensor_parallel_size = 1
                print("使用默认 tensor_parallel_size=1 (单卡)")
        else:
            print(f"使用指定的 tensor_parallel_size={tensor_parallel_size}")
            if gpu_list and tensor_parallel_size > len(gpu_list):
                print(f"警告: tensor_parallel_size ({tensor_parallel_size}) 大于指定的GPU数量 ({len(gpu_list)})")
    
    workspace = Path(args.workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    if args.engine == "vllm":
        configure_generation_backend(
            "vllm",
            VLLMConfig(
                model_name_or_path=args.model_path,
                max_new_tokens=args.max_new_tokens,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=args.vllm_gpu_mem,
            ),
        )
    else:
        if args.model_path:
            ModelLoader.configure(
                ModelConfig(
                    model_name_or_path=args.model_path,
                    max_new_tokens=args.max_new_tokens,
                )
            )
        else:
            ModelLoader.configure(ModelConfig(max_new_tokens=args.max_new_tokens))
        configure_generation_backend("hf")

    config = WorkflowConfig(
        challenger_memory_path=workspace / "challenger_memory.json",
        solver_memory_path=workspace / "solver_memory.json",
        seed_questions=[
            "What is the smallest positive perfect cube that can be written as the sum of three consecutive integers?",
        ],
        sample_total=max(1, args.sample_total),
        sample_batch_size=max(1, args.sample_batch_size),
        challenger_top_k=max(1, args.challenger_top_k),
        solver_top_k=max(1, args.solver_top_k),
    )

    workflow = LinearWorkflow(config)

    if args.eval_json_path:
        eval_path = Path(args.eval_json_path).resolve()
        if not eval_path.exists():
            raise FileNotFoundError(f"Eval dataset {eval_path} does not exist.")
        with eval_path.open("r", encoding="utf-8") as fh:
            eval_dataset = json.load(fh)
        if not isinstance(eval_dataset, list):
            raise ValueError(f"Eval dataset {eval_path} must be a list of entries.")
        
        # 确定结果输出目录
        if args.result_dir:
            result_dir = Path(args.result_dir).resolve()
        else:
            result_dir = Path(__file__).resolve().parent / "Result"
        
        # 确保结果目录存在
        result_dir.mkdir(parents=True, exist_ok=True)
        print(f"结果将保存到: {result_dir}")
        
        workflow.run_evaluation(eval_dataset, result_dir=result_dir)
        return

    dataset_path: Path | None = None
    if args.seed_json_path:
        dataset_path = Path(args.seed_json_path).resolve()
    else:
        auto_seed = workspace / "seed_questions_100.json"
        if auto_seed.exists():
            dataset_path = auto_seed

    if dataset_path and dataset_path.exists():
        print(f"Detected seed dataset at {dataset_path}, starting multi-round run.")
        with dataset_path.open("r", encoding="utf-8") as fh:
            dataset = json.load(fh)
        if not isinstance(dataset, list):
            raise ValueError(f"Seed dataset {dataset_path} must be a list of entries.")
        start_index = max(0, args.start_index)
        max_rounds = args.max_rounds if args.max_rounds is not None and args.max_rounds > 0 else None
        workflow.run_dataset(dataset, limit=max_rounds, start_index=start_index)
    else:
        result = workflow.run_once()

if __name__ == "__main__":
    main()


