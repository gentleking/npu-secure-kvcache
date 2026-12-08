"""
AccLLM KVMonitor Benchmark
测试不同模型在不同 prompt 长度下的加密/非加密性能对比。
"""

import argparse
import atexit
import gc
import json
import os
import re
import signal
import sys
import time

sys.path.insert(0, "/usr/local/python3.11.14/lib/python3.11/site-packages")

import torch

os.environ.setdefault("LMCACHE_LOCAL_CPU", "True")
os.environ.setdefault("LMCACHE_MAX_LOCAL_CPU_SIZE", "5.0")
os.environ.setdefault("LMCACHE_CHUNK_SIZE", "256")

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
)
from lmcache.integration.vllm.utils import ENGINE_NAME
from lmcache.v1.cache_engine import LMCacheEngineBuilder

# ── 模型定义 ────────────────────────────────────────────────
MODELS = {
    "qwen3-0.6b": {
        "path": "/root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B/",
        "desc": "Qwen3-0.6B",
    },
    "deepseek-1.5b": {
        "path": "/root/.cache/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-1___5B/",
        "desc": "DeepSeek-R1-Distill-Qwen-1.5B",
    },
    "qwen2.5-7b": {
        "path": "/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-7B-Instruct/",
        "desc": "Qwen2.5-7B-Instruct",
    },
}

# ── Prompt 模板 ─────────────────────────────────────────────
_LOREM = (
    "The field of artificial intelligence has witnessed remarkable progress in recent years, "
    "driven by advances in deep learning, large-scale computing, and the availability of vast "
    "datasets. Modern AI systems can understand natural language, recognize images, generate "
    "creative content, and even assist in scientific discovery. These capabilities have led to "
    "widespread adoption across industries, from healthcare and education to finance and "
    "entertainment. However, significant challenges remain, including ensuring safety, fairness, "
    "and alignment with human values. Researchers continue to explore new architectures and "
    "training methods to push the boundaries of what AI can achieve. The future of this "
    "technology will depend on our ability to harness its potential while mitigating its risks."
)

_OUTPUT_DIR = "/workspace/kvcache-dev/benchmark_results"


def clean_up():
    destroy_model_parallel()
    destroy_distributed_environment()
    LMCacheEngineBuilder.destroy(ENGINE_NAME)
    gc.collect()
    if torch.npu.is_available():
        torch.npu.empty_cache()


def _signal_handler(signum, frame):
    print(f"\n[signal] Cleaning up...", flush=True)
    clean_up()
    sys.exit(1)


def build_prompt(token_count: int) -> str:
    """构建指定 token 数的 prompt（重复 _LOREM）"""
    repeats = (token_count // 50) + 1
    text = (_LOREM * repeats)[:token_count * 6]  # 估算
    return text


def run_single_test(
    model_key: str,
    model_info: dict,
    prompt_text: str,
    max_tokens: int,
    encrypted: bool,
    run_id: int,
) -> dict:
    """运行一次测试组合，返回指标 dict"""
    model_path = model_info["path"]
    model_desc = model_info["desc"]
    mode = "encrypted" if encrypted else "plain"
    label = f"[{model_key}|{mode}|run{run_id}]"

    print(f"\n{'=' * 60}")
    print(f"{label} 开始")
    print(f"  模型: {model_desc}")
    print(f"  Prompt: ~{len(prompt_text)} chars")
    print(f"  ACCLLM_ENCRYPTION={'1' if encrypted else '0'}")
    print(f"{'=' * 60}")

    result = {
        "model": model_key,
        "model_desc": model_desc,
        "encrypted": encrypted,
        "run_id": run_id,
        "status": "failed",
    }

    # 加载模型
    kv_transfer_config = KVTransferConfig(
        kv_connector="LMCacheAscendConnectorV1Dynamic",
        kv_role="kv_both",
        kv_connector_module_path="lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1",
        kv_buffer_device="npu",
    )

    sampling_params = SamplingParams(
        max_tokens=max_tokens, temperature=0.0
    )

    print(f"  [*] 初始化 vLLM...")
    t0 = time.time()
    try:
        llm = LLM(
            model=model_path,
            tensor_parallel_size=1,
            max_model_len=2048,
            enforce_eager=True,
            dtype="float16",
            kv_transfer_config=kv_transfer_config,
            trust_remote_code=True,
            enable_prefix_caching=False,
            gpu_memory_utilization=0.85,
        )
    except Exception as e:
        print(f"  [FAIL] 模型加载失败: {e}")
        result["error"] = f"model_load: {e}"
        return result

    load_time = time.time() - t0
    print(f"  [*] 模型加载耗时: {load_time:.1f}s")
    result["model_load_time"] = round(load_time, 2)

    # Round 1: cold
    print(f"  [*] Round 1 (cold)...")
    t1 = time.time()
    try:
        outputs = llm.generate([prompt_text], sampling_params)
        r1_time = time.time() - t1
        r1_output = outputs[0].outputs[0].text
        print(f"  [*] Round 1: {r1_time:.2f}s")
        result["round1_latency"] = round(r1_time, 3)
    except Exception as e:
        print(f"  [FAIL] Round 1 失败: {e}")
        result["error"] = f"round1: {e}"
        del llm
        clean_up()
        return result

    # Round 2: cached
    print(f"  [*] Round 2 (cached)...")
    t2 = time.time()
    try:
        outputs = llm.generate([prompt_text], sampling_params)
        r2_time = time.time() - t2
        r2_output = outputs[0].outputs[0].text
        print(f"  [*] Round 2: {r2_time:.2f}s")
        result["round2_latency"] = round(r2_time, 3)
    except Exception as e:
        print(f"  [FAIL] Round 2 失败: {e}")
        result["error"] = f"round2: {e}"
        del llm
        clean_up()
        return result

    # 清理
    del llm
    clean_up()

    # 计算指标
    if r1_time > 0:
        speedup = (r1_time - r2_time) / r1_time * 100
        result["speedup_pct"] = round(speedup, 1)
        print(f"  [*] 加速比: {speedup:.1f}%")

    result["r1_tokens_per_sec"] = round(max_tokens / r1_time, 1)
    result["r2_tokens_per_sec"] = round(max_tokens / r2_time, 1)
    result["r1_output"] = r1_output[:80]
    result["r2_output"] = r2_output[:80]
    result["status"] = "success"

    print(f"  [✓] {label} 完成")
    return result


def main():
    parser = argparse.ArgumentParser(description="AccLLM Benchmark")
    parser.add_argument("--models", nargs="+", choices=list(MODELS.keys()) + ["all"],
                        default=["all"], help="模型列表")
    parser.add_argument("--prompt-tokens", nargs="+", type=int,
                        default=[256, 512, 1024], help="Prompt token 数")
    parser.add_argument("--max-tokens", type=int, default=50, help="生成 token 数")
    parser.add_argument("--repeats", type=int, default=3, help="重复次数")
    parser.add_argument("--encrypted", action="store_true",
                        help="仅运行加密模式")
    parser.add_argument("--plain", action="store_true",
                        help="仅运行非加密模式")
    args = parser.parse_args()

    model_keys = list(MODELS.keys()) if "all" in args.models else args.models
    encrypted_modes = []
    if args.encrypted and not args.plain:
        encrypted_modes = [True]
    elif args.plain and not args.encrypted:
        encrypted_modes = [False]
    elif args.encrypted and args.plain:
        encrypted_modes = [True, False]
    else:
        encrypted_modes = [False, True]  # 默认两种都跑

    os.makedirs(_OUTPUT_DIR, exist_ok=True)

    all_results = []

    for model_key in model_keys:
        model_info = MODELS[model_key]
        for prompt_tok in args.prompt_tokens:
            prompt_text = build_prompt(prompt_tok)
            for encrypted in encrypted_modes:
                # 设置环境变量
                if encrypted:
                    os.environ["ACCLLM_ENCRYPTION"] = "1"
                else:
                    os.environ["ACCLLM_ENCRYPTION"] = "0"

                for run_id in range(1, args.repeats + 1):
                    result = run_single_test(
                        model_key, model_info, prompt_text,
                        args.max_tokens, encrypted, run_id
                    )
                    result["prompt_tokens"] = prompt_tok
                    all_results.append(result)

                    # 每轮结束保存中间结果
                    save_results(all_results)

    # 打印汇总表
    print_summary(all_results)


def save_results(results: list):
    """保存结果到 JSON"""
    path = os.path.join(_OUTPUT_DIR, "results_all.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    # CSV 格式
    csv_path = os.path.join(_OUTPUT_DIR, "summary.csv")
    with open(csv_path, "w") as f:
        f.write("model,encrypted,prompt_tokens,run_id,status,"
                "model_load_time,round1,round2,speedup_pct,"
                "r1_tps,r2_tps,error\n")
        for r in results:
            f.write(
                f"{r.get('model','')},{r.get('encrypted','')},"
                f"{r.get('prompt_tokens','')},{r.get('run_id','')},"
                f"{r.get('status','')},{r.get('model_load_time','')},"
                f"{r.get('round1_latency','')},{r.get('round2_latency','')},"
                f"{r.get('speedup_pct','')},{r.get('r1_tokens_per_sec','')},"
                f"{r.get('r2_tokens_per_sec','')},{r.get('error','')}\n"
            )


def print_summary(results: list):
    """打印汇总表"""
    print("\n\n" + "=" * 80)
    print("BENCHMARK SUMMARY")
    print("=" * 80)

    header = (
        f"{'Model':<20} {'Enc':>4} {'PToks':>5} {'R1(s)':>8} {'R2(s)':>8} "
        f"{'Speedup':>8} {'R1 TPS':>8} {'R2 TPS':>8} {'Status':>8}"
    )
    print(header)
    print("-" * 80)

    for r in results:
        line = (
            f"{r.get('model_desc',''):<20} "
            f"{'Y' if r.get('encrypted') else 'N':>4} "
            f"{r.get('prompt_tokens',''):>5} "
            f"{r.get('round1_latency', '-'):>8} "
            f"{r.get('round2_latency', '-'):>8} "
            f"{str(r.get('speedup_pct', '-'))+'%' if r.get('speedup_pct') is not None else '-':>8} "
            f"{r.get('r1_tokens_per_sec', '-'):>8} "
            f"{r.get('r2_tokens_per_sec', '-'):>8} "
            f"{r.get('status', '-'):>8}"
        )
        print(line)

    print("=" * 80)

    # 分组统计
    print("\n\n=== 加密开销对比 ===")
    from collections import defaultdict
    groups = defaultdict(list)
    for r in results:
        if r.get("status") == "success":
            key = (r["model"], r["prompt_tokens"])
            groups[key].append(r)

    print(f"{'Model':<20} {'Toks':>5} {'Plain R1':>9} {'Enc R1':>9} {'Overhead':>9} "
          f"{'Plain R2':>9} {'Enc R2':>9} {'Overhead':>9}")
    print("-" * 80)
    for key, runs in sorted(groups.items()):
        plain_r1 = [r["round1_latency"] for r in runs if not r["encrypted"]]
        enc_r1 = [r["round1_latency"] for r in runs if r["encrypted"]]
        plain_r2 = [r["round2_latency"] for r in runs if not r["encrypted"]]
        enc_r2 = [r["round2_latency"] for r in runs if r["encrypted"]]
        if plain_r1 and enc_r1:
            avg_plain_r1 = sum(plain_r1) / len(plain_r1)
            avg_enc_r1 = sum(enc_r1) / len(enc_r1)
            overhead_r1 = (avg_enc_r1 - avg_plain_r1) / avg_plain_r1 * 100
            avg_plain_r2 = sum(plain_r2) / len(plain_r2) if plain_r2 else 0
            avg_enc_r2 = sum(enc_r2) / len(enc_r2) if enc_r2 else 0
            overhead_r2 = (avg_enc_r2 - avg_plain_r2) / avg_plain_r2 * 100 if avg_plain_r2 else 0
            print(
                f"{key[0]:<20} {key[1]:>5} "
                f"{avg_plain_r1:>8.2f}s {avg_enc_r1:>8.2f}s {overhead_r1:>+7.1f}% "
                f"{avg_plain_r2:>8.2f}s {avg_enc_r2:>8.2f}s {overhead_r2:>+7.1f}%"
            )

    print(f"\n结果已保存至: {_OUTPUT_DIR}/")


if __name__ == "__main__":
    atexit.register(clean_up)
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    main()
