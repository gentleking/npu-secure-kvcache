# AccLLM 910B2 测试与性能验证

本文档集中记录当前 910B2 实现的测试命令、当前实测结果与性能数据。
方案说明见 [`architecture.md`](architecture.md)，部署排障见 [`implementation.md`](implementation.md)。

---

## 1. 测试环境与脚本

```bash
source impl/910b2/scripts/env.sh
```

| 脚本 | 作用 |
|---|---|
| `impl/910b2/scripts/run_verify.sh` | crypto 单测 4/4 + KV 加密字节差异验证 |
| `impl/910b2/scripts/run_pipeline_tests.sh` | 异步算子 + pipeline 单测 + crypto/verify 回归 |
| `impl/910b2/scripts/run_content_index_tests.sh` | 内容索引单测 + 异步算子 + pipeline + crypto/verify 回归 |
| `impl/910b2/scripts/run_e2e.sh` | plain + encrypted 端到端（默认 chunk=256） |
| `impl/910b2/scripts/run_pipeline_e2e.sh` | 多 chunk 端到端：plain / encrypted+pipeline / encrypted+legacy |
| `impl/910b2/scripts/run_content_index_e2e.sh` | 多 chunk 端到端：plain vs encrypted+content index+pipeline |
| `impl/910b2/scripts/run_pipeline_bench.sh` | Store 流水线阶段耗时 + legacy/pipeline 对比 |
| `impl/910b2/scripts/run_content_index_bench.sh` | 内容索引 NPU 加密/CPU HMAC/前缀链耗时 |

---

## 2. 单元测试与回归

运行 `bash impl/910b2/scripts/run_content_index_tests.sh`（包含全部单测与回归）：

| 测试 | 结果 |
|---|---|
| `impl/910b2/tests/test_content_index.py` | **6/6 passed** |
| `impl/910b2/tests/test_aes_ctr_async.py` | **2/2 passed** |
| `impl/910b2/tests/test_pipeline_store.py` | **5/5 passed** |
| `impl/910b2/tests/test_aes_ctr.py` | **4/4 passed** |
| `impl/910b2/tests/accllm-kvmonitor-verify.py` | 解密一致；加密前后字节差异 **99.6%**（约 731万/7340032 字节） |

覆盖内容：

- **内容索引**：`ACCLLM_ENCRYPTION=1` 启用、key 配置校验；`K_token` 加密确定性/不同 key 密文不同/
  密文 != 明文；CPU HMAC 确定性及 `K_idx`/prefix/extra/token_count 敏感性；`NONE_HASH` sentinel；
  `TokenDatabase`/`ChunkedTokenDatabase` patch 与前缀链；`CacheEngineKey.chunk_hash` int 兼容；
  不同 `PYTHONHASHSEED` 子进程一致性；`ACCLLM_ENCRYPTION=0` 回退原 builtin hash；
  `TokenHashProvider` 占位。
- **异步算子**：5 种 shape/dtype（`[2,28,256,256]` fp16、`[16384]` fp16、`[128]` fp16、
  `[16,16]` fp32、`[256]` uint8）下 `decrypt_out_async` 与旧同步接口逐字节一致、往返正确；
  `memcpy_d2h_async` 到 pinned host 字节一致。
- **流水线**：2/3/4 chunks 与混合 shape（`[256,256,128,256,64]`）下密文 == legacy 逐字节，
  解密 == plain 明文；多轮 slot/event 复用；单 chunk 回退；plain 不走流水线；默认配置检查。
- **回归**：旧同步 crypto 单测与 KV 加密字节差异验证保持通过。

---

## 3. 端到端（vLLM + LMCache + Qwen2.5-7B-Instruct）

### 3.1 Store 流水线三模式（chunk_size=128，3 chunks）

运行：`DEVICE=0 MAX_TOKENS=24 bash impl/910b2/scripts/run_pipeline_e2e.sh`

prompt ~492 tokens，`LMCACHE_CHUNK_SIZE=128` 产生 3 个完整 chunk（384 tokens）。

| 模式 | 日志中 store pipeline | 输出一致 | 结果 |
|---|---|---|---|
| PLAIN (`ACCLLM_ENCRYPTION=0`) | 无 | 基线 | `Test completed successfully.` |
| ENCRYPTED + PIPELINE (`=1`) | `depth=2, copy_stream=1, chunks=3, first_shape=(2, 28, 128, 512)` | 与 plain 6/6 一致 | `Test completed successfully.` |
| ENCRYPTED + LEGACY (`ACCLLM_PIPELINE=0`) | 无 | 与 plain 6/6 一致 | `Test completed successfully.` |

同次 clean 运行汇总（单次请求测量，受系统负载影响仅作趋势参考）：

| 模式 | store cost | 吞吐 | Round1 | Round2 | Round2 变化 |
|---|---|---|---|---|---|
| PLAIN | 5.0579 ms | 4.0546 GB/s | 1.87 s | 1.53 s | -18.4% |
| ENCRYPTED + PIPELINE | 41.6057 ms | 0.4929 GB/s | 2.01 s | 1.72 s | -14.4% |
| ENCRYPTED + LEGACY | 62.5722 ms | 0.3277 GB/s | 2.13 s | 1.81 s | -15.2% |

> 端到端 store cost 受同机其它任务/CPU 调度影响有波动（另一次在 PD 服务占用期间三模式同样通过、
> 输出一致，约 plain 72.0ms / pipeline 38.8ms / legacy 74.1ms）；稳定性能结论以第 4 节微基准为准。

### 3.2 内容索引 + 流水线（chunk_size=128，3 chunks）

运行：`DEVICE=0 MAX_TOKENS=24 bash impl/910b2/scripts/run_content_index_e2e.sh`
（固定 `K_token`/`K_idx`，Qwen2.5-7B-Instruct，`LMCACHE_CHUNK_SIZE=128`）

| 模式 | 日志关键项 | 输出一致 | 结果 |
|---|---|---|---|
| PLAIN (`ACCLLM_ENCRYPTION=0`) | 无 content index / encryption 日志 | 基线 | `Test completed successfully.` |
| ENCRYPTED + CONTENT INDEX + PIPELINE (`=1`) | `AccLLM content index enabled: NPU token_ids encryption (K_token) + CPU HMAC-SHA256 (K_idx), hash_bits=64`；`store pipeline enabled (depth=2, copy_stream=1, chunks=3, ...)`；`AES-128 key generated on NPU`；Stored/Retrieved 384 tokens | 6/6 与 plain 完全一致 | `Test completed successfully.` |

Round 延迟：plain Round1 2.03s → Round2 1.61s；encrypted+index+pipeline Round1 2.09s → Round2 1.76s
（均命中 LMCache，前缀链/内容索引查找正常）。

---

## 4. 性能基准

### 4.1 Store 流水线（`run_pipeline_bench.sh`）

结果 JSON：`/workspace/kvcache-dev/benchmark_results/pipeline_benchmark.json`
配置：chunk `(2, 28, 256, 512)` fp16 = **14.00 MiB**；warmup 2 次、5 次中位数；
`ACCLLM_ENCRYPTION=1`、`ACCLLM_PIPELINE=1`、depth=2。

阶段耗时（单 chunk）：

| 阶段 | 耗时 |
|---|---|
| `multi_layer_kv_transfer` 提取（event） | 0.094 ms |
| AES 异步 out（event，内核） | 19.094 ms |
| AES legacy 同步（wall，含同步/额外拷贝） | 19.268 ms |
| 异步 D2H 到 pinned host（event） | 1.917 ms |
| 三项和（提取+AES+D2H） | 21.105 ms |

legacy vs pipeline store（中位数）：

| chunks | legacy (ms) | pipeline (ms) | 节省 (ms) | 加速比 | legacy 吞吐 | pipeline 吞吐 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.680 | 20.658 | 0.023 | 1.001× | 0.661 GB/s | 0.662 GB/s |
| 2 | 41.517 | 39.828 | 1.689 | 1.042× | 0.659 GB/s | 0.687 GB/s |
| 4 | 82.348 | 77.573 | 4.775 | 1.062× | 0.664 GB/s | 0.705 GB/s |
| 8 | 164.475 | 153.988 | 10.488 | 1.068× | 0.665 GB/s | 0.710 GB/s |

- AES 是绝对瓶颈（14.7MB / 19.1ms ≈ 734 MiB/s），D2H 仅 ~1.9ms（~9%）；
- 1 chunk 回退旧路径无退化；8 chunks 理论上限隐藏 `7×1.917=13.42ms`，实测隐藏 10.49ms（~78%）；
- 收益随 chunk 数近似线性；若未来 AES 更快或 D2H 占比更高，流水线收益会放大。

### 4.2 内容索引（`run_content_index_bench.sh`）

结果 JSON：`/workspace/kvcache-dev/benchmark_results/content_index_benchmark.json`
固定 `ACCLLM_TOKEN_KEY`/`ACCLLM_INDEX_KEY`，chunk 256 tokens，warmup 2、9 次中位数。

单 chunk：

| 项 | 耗时 |
|---|---|
| NPU 加密 token_ids（含 H2D/D2H/同步） | 0.391 ms |
| CPU HMAC（仅对已得密文 C） | 0.011 ms |
| 完整内容索引（NPU 加密 + CPU HMAC） | 0.411 ms |
| 原 CPU builtin hash | 0.003 ms |

每请求多 chunk 前缀链：

| chunks | tokens | 内容索引 | 原 builtin hash | 额外开销 |
|---:|---:|---:|---:|---:|
| 1 | 256 | 0.411 ms | 0.003 ms | 0.408 ms |
| 2 | 512 | 0.819 ms | 0.006 ms | 0.813 ms |
| 4 | 1024 | 1.642 ms | 0.011 ms | 1.631 ms |

分析：瓶颈为每次 NPU 加密调用固定开销（~0.39 ms/chunk），CPU HMAC 仅 ~0.011 ms；
相对单 chunk KV AES ~19 ms 及秒级推理延迟额外开销占比很小（~2% KV 加密耗时量级）。
如未来 chunk 数很大，可将 NPU 加密/哈希合并为算子或批量处理进一步降低。
