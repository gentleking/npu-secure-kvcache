# AccLLM Store 加密流水线（feat/910b2-pipelined）

本文记录在 Ascend 910B2 上为 KV Cache 加密卸载（AccLLM）新增的 **store 路径双缓冲流水线**：
在把第 i 个 KV chunk 加密后传输到 CPU DRAM 的同时，允许 NPU 开始处理第 i+1 个 chunk，
从而隐藏 D2H 拷贝时间并减少旧串行路径中的同步/额外拷贝开销。

- 基线分支：`feat/910b2-aesctr-aicore`（commit `738aefa`）
- 开发分支：`feat/910b2-pipelined`
- 适用环境：2×Ascend 910B2、CANN 8.5.1、vLLM 0.19.1、vLLM-Ascend 0.19.1rc1、
  LMCache 0.4.5、LMCache-Ascend `dsv4_support_045` @ `bbcdf0e`

---

## 1. 目标与结论速览

### 1.1 目标

旧实现中每个 chunk 的 store 串行执行：

```
提取 KV (c_ops) → AES 加密 (同步，内部 aclrtSynchronizeStream) → 拷贝回 staging → D2H 到 CPU
```

每个 chunk 必须等前一个 chunk 的 D2H 完全结束后才能开始，且 AES C 扩展内部有 host 同步、
输出先写临时 tensor 再拷贝回 staging。本分支将其改为：

```
store_stream:  chunk i 提取 → chunk i AES 异步加密 → record encrypt_done(i)
                                                          │
copy_stream :                                             └→ wait encrypt_done(i) → chunk i D2H → record copy_done(i)
store_stream:  chunk i+1 提取 → chunk i+1 AES 加密（与 chunk i 的 D2H 并行）
```

### 1.2 结论

- **功能**：流水线密文与旧串行路径 **逐字节等价**，解密后与明文完全一致；
  端到端 plain / encrypted+pipeline / encrypted+legacy 三种模式生成文本完全一致。
- **性能（受控微基准，真实 Qwen2.5 KV chunk）**：
  - 单 chunk（14.0 MiB）阶段耗时：提取 0.094 ms、AES 异步内核 19.094 ms、D2H 1.917 ms；
  - 8 chunks store 总耗时从 **164.48 ms → 153.99 ms**（节省 10.49 ms，**+6.8%** 吞吐）；
  - 1 chunk 自动回退旧路径，耗时基本不变（20.68 vs 20.66 ms）；
  - 理论上限可隐藏 `(M-1) × T_d2h`（8 chunks 上限约 13.4 ms），实测隐藏约 78%。
- **端到端（3 chunks，chunk_size=128）**：encrypted 流水线 store cost 41.61 ms，
  旧 legacy 为 62.57 ms（单次实测，且受同机其它任务影响，仅作趋势参考；稳定性能数据以微基准为准）。

---

## 2. 流水线在哪一层实现

流水线位于 **LMCache-Ascend 的 NPU Connector 层（Python）**：
`lmcache_ascend/v1/npu_connector/npu_connectors.py` 的
`VLLMPagedMemNPUConnectorV2.batched_from_gpu()`。

```
vLLM / LMCache cache_engine.store()
  └─ gpu_connector.batched_from_gpu(memory_objs, starts, ends)   ← 流水线调度层
       ├─ store_stream: c_ops 提取 → 异步 AES 加密
       └─ copy_stream : 异步 D2H 写入 CPU MemoryObj
  └─ storage_manager.batched_put()   ← 无改动，只看到完整密文
```

分层说明：

- **LMCache Engine / StorageManager / vLLM**：完全透明，不感知流水线；
  `batched_from_gpu` 的返回契约不变（返回时所有 CPU MemoryObj 已写入完整密文）。
- **NPU Connector（本次主要改动）**：持有 kv cache 指针、slot_mapping、密钥、staging
  buffer、chunk 列表，负责双缓冲、跨 stream 事件和同步。
- **AES C 扩展（配合小改）**：新增异步 out 接口与异步 D2H helper；Ascend C kernel 本身未改。
- **Ascend C 算子**：仍按整 chunk 调用一次；由于算子固定 IV=0、每次调用 counter 从 0 开始，
  **不能把一个 chunk 拆成多个子块分别加密**（否则 keystream 复用且与现有整块解密不兼容）。

---

## 3. 实现机制详解

### 3.1 C 扩展新增接口

文件：`accllm_package/code/aes_ctr_decrypt_op/aes_ctr_decrypt_kernel.cpp`、
`accllm_package/code/aes_ctr_decrypt_op/__init__.py`

保留旧接口不变，新增：

| 接口 | 作用 |
|---|---|
| `torch.ops.aes_ctr.decrypt_out_async(cyphertext, key, out, workspace)` | 在当前 NPU stream 上异步 enqueue AES-CTR，输出到预分配 `out`，**不做 host 同步** |
| `torch.ops.aes_ctr.workspace_size(cyphertext, key, out) -> int` | 查询当前 shape 的 aclnn workspace 字节数（本算子当前返回 0） |
| `torch.ops.aes_ctr.memcpy_d2h_async(dst_cpu, src_npu)` | 在当前 NPU stream 上用 `aclrtMemcpyAsync(D2H)` 异步拷贝到已注册 host 内存，不做 host 同步 |

关键实现点：

1. **去掉 `aclrtSynchronizeStream(stream)`**：旧同步接口 `decrypt` 仍保留（内部 sync，
   兼容既有测试）；异步接口只调用 `aclnnAesCtrDecrypt` 并入队后立即返回。
2. **out-of-place 输出**：不再 `empty_like` + 把结果 `copy_` 回输入 staging；
   调用方直接传入 `cipher_buf`，少一次 14.7MB 设备拷贝，且 `cipher_buf` 可作为 D2H 源、
   下一块继续使用另一个 slot 的 buffer。
3. **workspace 由 Python 侧预分配/持有**：避免每次 `aclrtMalloc/aclrtFree`；
   当前算子 `workspace_size=0`，代码仍支持 `ws_size>0` 的通用情况。
4. **executor 生命周期**：`aclnnAesCtrDecryptGetWorkspaceSize` 得到的 executor 在
   `aclnnAesCtrDecrypt` 调用后通过 `aclDestroyAclOpExecutor` 释放。
5. **D2H 异步语义**：LMCache `LocalCPUBackend` 的 `MixedMemoryAllocator` 通过
   `lmc_ops.alloc_pinned_ptr`（底层 `aclrtMallocHost` + `aclrtHostRegister`）分配 host 内存，
   `aclrtMemcpyAsync` 对这类已注册内存才真正异步；因此 `copy_d2h_async` 直接按 host ptr
   发起异步 D2H。若目标内存未注册，ACL 可能退化为同步。

Python 封装：`lmcache_ascend/v1/crypto/aes_ctr.py`（overlay）：

- `aes_ctr_encrypt`：旧同步就地 API，保持不变；
- `aes_ctr_encrypt_out_async(tensor, key, out, workspace)`；
- `aes_ctr_workspace_size(tensor, key, out)`；
- `d2h_copy_async(dst_cpu, src_npu)`。

### 3.2 Connector 双缓冲流水

文件：`impl/910b2/lmcache_ascend_overlay/lmcache_ascend/v1/npu_connector/npu_connectors.py`

#### 开关

```python
_ENCRYPTION_ENABLED = os.environ.get("ACCLLM_ENCRYPTION", "0") == "1"
_PIPELINE_ENABLED = os.environ.get("ACCLLM_PIPELINE", "1") == "1"   # 默认开启
_PIPELINE_DEPTH = max(2, int(os.environ.get("ACCLLM_PIPELINE_DEPTH", "2")))
```

- 两个变量都在 **import 时读取一次**，修改后需重启进程；
- `ACCLLM_ENCRYPTION=1` 且 `ACCLLM_PIPELINE=1`（默认）才启用流水线；
- `ACCLLM_PIPELINE=0` 可完全回退旧串行路径，用于 A/B 对比；
- `ACCLLM_PIPELINE_DEPTH` 默认 2（双缓冲）；深度至少为 2。

#### 数据结构（延迟初始化）

`VLLMPagedMemNPUConnectorV2` 新增状态：

- `_store_copy_stream`：独立 D2H stream（`torch.npu.Stream(device=kvcaches_device)`）；
- `_pipeline_slots`：`depth` 个 slot，每个 slot 包含：
  - `plain`：c_ops 提取出的明文 KV（NPU tensor，与 chunk 同 shape/dtype）；
  - `cipher`：AES 加密输出（NPU tensor）；
  - `workspace`：AES aclnn workspace（NPU uint8 tensor，至少 1 字节）；
  - `encrypt_done`：NPU Event，在 `store_stream` 上 AES 后记录；
  - `copy_done`：NPU Event，在 `copy_stream` 上 D2H 后记录；
- `_pipeline_key = (shape, dtype)`：缓存 slot 对应的 shape/dtype；
  shape/dtype 变化时先同步排空旧流水线再重新分配 slot（会产生一次 bubble，但保证安全）；
- `_pipeline_logged`：首次启用流水线时打印一次 INFO 日志，便于端到端确认生效。

#### `batched_from_gpu` 路由

```python
def batched_from_gpu(...):
    self._ensure_mp_launch_meta_for_batch(...)     # 保持既有逻辑
    ordering_event = kwargs.pop("ordering_event", None)
    # store_stream 等待上游 ordering_event 或当前流（KV 数据就绪）
    ...
    if (self._encryption_enabled and self._pipeline_enabled
            and not is_310p() and len(memory_objs) >= 2):
        if self._run_store_pipeline(memory_objs, starts, ends, **kwargs):
            return
    # 否则回退旧路径（kwargs["no_sync"]=True，逐 chunk from_gpu，最后 sync）
```

`_run_store_pipeline` 仅在以下条件成立时接管整个 batch：

1. 标准 flat 单组路径：排除 `is_310p()`、`_is_mixed_format`、`kv_format == DSA_C8_KV`、
   带 `slot_mappings_npu_by_group` 且已初始化 per-group 基础设施的 multi-plane 路径；
2. 所有 `memory_obj.tensor` 存在，且 metadata fmt 匹配（`KV_2LTD` 或 `KV_MLA_FMT`）；
3. 先在 `store_stream` 上完成 `initialize_kvcaches_ptr`、`_initialize_pointers`、slot_mapping
   的 H2D 转换（如需要）以及 AES 密钥初始化（密钥仍在 NPU 生成）；
4. 不满足任一条件时返回 `False`，由 `batched_from_gpu` 继续走旧逐块路径。

#### 单 batch 执行流程

对 `i = 0 .. M-1`：

1. `slot_idx = i % depth`，`slot = slots[slot_idx]`；
2. 若该 slot 在本 batch 已被用过：
   `store_stream.wait_event(slot["copy_done"])` —— 确保上一轮 D2H 已读完 `cipher/plain`；
3. 在 `store_stream` 上：

   ```python
   lmc_ops.multi_layer_kv_transfer(slot["plain"], kv_cache_pointers,
                                   slot_mapping[start:end], ..., is_store=True, ...)
   aes_ctr_encrypt_out_async(slot["plain"], key, slot["cipher"], slot["workspace"])
   slot["encrypt_done"].record(store_stream)
   ```

4. 在 `copy_stream` 上：

   ```python
   copy_stream.wait_event(slot["encrypt_done"])
   d2h_copy_async(memory_obj.tensor, slot["cipher"])
   slot["copy_done"].record(copy_stream)
   ```

5. host 循环不等待设备，继续提交下一个 chunk 的提取+加密；
   chunk i 的 D2H（`copy_stream`）与 chunk i+1 的提取+加密（`store_stream`）在硬件上并行执行。

收尾：

- `_synchronize_store_pipeline()`：先同步 `copy_stream`（确保所有 CPU 密文写完），
  再同步 `store_stream`（保持与旧路径相同的“返回时 store 流空闲”契约）；
- 若循环中抛异常，也会在 `except` 中同步两个 stream 再重新抛出，避免残留 in-flight 操作
  引用即将被释放/复用的 slot buffer；
- `use_mla` 时在提交每个 chunk 后设置 `memory_obj.metadata.fmt = KV_MLA_FMT`。

### 3.3 为什么可以重叠（硬件与软件依据）

1. **910B2 支持多 stream 并发**：现有 LMCache-Ascend 已使用 `store_stream` / `load_stream` /
   `transport_stream` 做异步传输；本实现只新增一个 `copy_stream`。
2. **计算与 DMA 通道分离**：AES 在 AI Core 上执行（~19 ms / 14.7MB @ ~734 MiB/s），
   D2H 通过数据搬运通道（实测 ~1.9 ms / 14.7MB ≈ 7.3 GB/s）；两者可并行。
3. **host 内存可异步 D2H**：`MixedMemoryAllocator` 的 host buffer 由 `aclrtMallocHost` 分配并
   通过 `aclrtHostRegister` 注册（`csrc/common/mem_alloc.cpp`），满足 `aclrtMemcpyAsync`
   异步条件；`d2h_copy_async` 用 `aclrtMemcpyAsync` 在 `copy_stream` 上发起。
4. **事件依赖而非全局同步**：`encrypt_done` 保证 D2H 读到加密完成的 `cipher`；
   `copy_done` 保证 slot 复用时旧 D2H 已结束；`ordering_event` 保证读取 KV cache 前
   模型 forward 已完成。

### 3.4 同步与生命周期要点

- **每 chunk 一个 slot pair**：`plain`、`cipher` 与 `workspace` 都在 slot 内；
  `plain`/`cipher` 在提交后会一直被 slot 持有，避免 caching allocator 提前复用；
- **slot 复用安全**：`store_stream.wait_event(copy_done)` 放在该 slot 下一次提取之前；
- **事件重复记录**：同 slot 的 `encrypt_done`/`copy_done` 每次使用会重新 record；
  当前 depth=2 且 `copy_stream.wait_event(encrypt_done)` 在重新 record 之前已按顺序入队；
- **shape 变化**：例如最后一个不满 chunk 的 shape 与前面不同，会先同步整个流水线，
  再重新分配 slots；`slot_busy` 状态同步重置；
- **最终同步不可省**：`storage_manager.batched_put` 在 `batched_from_gpu` 返回后直接
  把 MemoryObj 当作完整密文使用（CPU 侧），因此必须在返回前 host-sync `copy_stream`。

---

## 4. 修改文件清单与部署

### 4.1 修改/新增文件

| 文件 | 说明 |
|---|---|
| `accllm_package/code/aes_ctr_decrypt_op/aes_ctr_decrypt_kernel.cpp` | 新增 `decrypt_out_async` / `workspace_size` / `memcpy_d2h_async`；旧 `decrypt` 保留同步语义，并释放 executor |
| `accllm_package/code/aes_ctr_decrypt_op/__init__.py` | 导出新 torch op |
| `impl/910b2/lmcache_ascend_overlay/lmcache_ascend/v1/crypto/aes_ctr.py` | 新增异步 AES/workspace/D2H Python 封装 |
| `impl/910b2/lmcache_ascend_overlay/lmcache_ascend/v1/crypto/__init__.py` | 导出新封装 |
| `impl/910b2/lmcache_ascend_overlay/lmcache_ascend/v1/npu_connector/npu_connectors.py` | 双缓冲 store 流水线实现与路由 |
| `impl/910b2/patches/lmcache_ascend_connector_910b.patch` | 相对 dsv4 `bbcdf0e` 的最新 connector 增量补丁 |
| `impl/910b2/tests/test_aes_ctr_async.py` | 异步算子/D2H 单测 |
| `impl/910b2/tests/test_pipeline_store.py` | 流水线功能/等价/回退单测 |
| `impl/910b2/tests/bench_pipeline_store.py` | 阶段耗时 + legacy/pipeline 性能基准 |
| `impl/910b2/scripts/run_pipeline_tests.sh` | 一键跑单测 + 既有回归 |
| `impl/910b2/scripts/run_pipeline_bench.sh` | 一键跑性能基准 |
| `impl/910b2/scripts/run_pipeline_e2e.sh` | 多 chunk 端到端（plain / encrypted+pipeline / encrypted+legacy） |
| `impl/910b2/docs/910b2-pipeline.md` | 本文档 |

### 4.2 部署步骤（在本机）

```bash
# 1) 切换分支（仓库根）
git checkout feat/910b2-pipelined

# 2) 重新编译 C 扩展（源码来自 accllm_package/code/aes_ctr_decrypt_op）
bash impl/910b2/scripts/build_c_extension.sh

# 3) 覆盖 LMCache-Ascend Python 源码（crypto + npu_connectors）
cp -r impl/910b2/lmcache_ascend_overlay/lmcache_ascend /workspace/LMCache-Ascend/
```

运行环境：`source impl/910b2/scripts/env.sh`（CANN/ATB/vllm-ascend 自定义算子 PATH/LD_LIBRARY_PATH）。

### 4.3 开关说明

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `ACCLLM_ENCRYPTION` | `0` | `1` 开启 KV Cache 加密（import 时读取） |
| `ACCLLM_PIPELINE` | `1` | 加密开启时的 store 流水线开关；`0` 回退旧串行路径 |
| `ACCLLM_PIPELINE_DEPTH` | `2` | 流水线 slot 深度（最小 2） |

---

## 5. 测试与验证

### 5.1 单元测试

运行：

```bash
bash impl/910b2/scripts/run_pipeline_tests.sh
```

实测结果（2026-12-18）：

| 测试 | 结果 |
|---|---|
| `impl/910b2/tests/test_aes_ctr_async.py` | **2/2 passed** |
| `impl/910b2/tests/test_pipeline_store.py` | **5/5 passed** |
| `accllm_package/code/tests/test_aes_ctr.py`（既有回归） | **4/4 passed** |
| `accllm_package/code/tests/accllm-kvmonitor-verify.py` | 解密一致，字节差异 **7311336/7340032 (99.6%)** |

覆盖内容：

- **异步算子**：5 种 shape/dtype（含真实 KV `[2,28,256,256]` fp16、1D、float32、uint8）下
  `decrypt_out_async` 与旧同步接口逐字节一致，异步往返解密恢复原始数据；
- **异步 D2H**：`memcpy_d2h_async` 写入 `aclrtMallocHost` pinned 内存后字节完全一致；
- **流水线功能**：
  - 2 / 3 / 4 chunks、混合 shape（`[256,256,128,256,64]`）下，流水线密文 == legacy 密文逐字节；
  - 用 legacy `aes_ctr_encrypt` 解密流水线密文 == plain 路径明文（独立校验）；
  - 多轮重复 batch 验证 slot/event 复用正确；
  - 单 chunk 自动回退旧路径且解密正确；
  - plain 模式不进入加密流水线；
  - 默认配置检查：`ACCLLM_ENCRYPTION=1` 时 `_pipeline_enabled` 默认为 `True`、`depth >= 2`。
- **回归**：旧同步 crypto 单测与 KV 加密字节差异测试未受影响。

### 5.2 端到端（多 chunk）

运行：

```bash
DEVICE=0 MAX_TOKENS=24 bash impl/910b2/scripts/run_pipeline_e2e.sh
```

脚本用 `LMCACHE_CHUNK_SIZE=128` 让现有 ~492 token prompt 产生 3 个完整 chunk（384 tokens），
分别运行三种模式（Qwen2.5-7B-Instruct，max_model_len=1024，max_tokens=24）：

| 模式 | 是否加密 | pipeline | 日志中 store pipeline | 输出一致 | 结果 |
|---|---|---|---|---|---|
| PLAIN | 0 | 1（不生效） | 无 | 基线 | `Test completed successfully.` |
| ENCRYPTED + PIPELINE | 1 | 1 | `depth=2, copy_stream=1, chunks=3, first_shape=(2, 28, 128, 512)` | 与 plain 6/6 一致 | `Test completed successfully.` |
| ENCRYPTED + LEGACY | 1 | 0 | 无 | 与 plain 6/6 一致 | `Test completed successfully.` |

关键日志证据（来自 `/tmp/opencode/run_pipeline_e2e_clean.log`）：

```
Storing KV cache for 384 out of 384 tokens (skip_leading_tokens=0) for request 0-...
AccLLM KVMonitor: encryption enabled, AES-128 key generated on NPU
AccLLM KVMonitor: store pipeline enabled (depth=2, copy_stream=1, chunks=3, first_shape=(2, 28, 128, 512))
Stored 384 out of total 384 tokens. size: 0.0205 GB, cost 41.6057 ms, throughput: 0.4929 GB/s
```

同一次 clean 运行的汇总：

| 模式 | store cost | 吞吐 | Round1 | Round2 | Round2 变化 |
|---|---|---|---|---|---|
| PLAIN | 5.0579 ms | 4.0546 GB/s | 1.87 s | 1.53 s | -18.4% |
| ENCRYPTED + PIPELINE | 41.6057 ms | 0.4929 GB/s | 2.01 s | 1.72 s | -14.4% |
| ENCRYPTED + LEGACY | 62.5722 ms | 0.3277 GB/s | 2.13 s | 1.81 s | -15.2% |

说明：端到端 store cost 为单次请求测量，受同机其它任务/CPU 调度影响有波动
（另一次在 PD 服务占用 CPU/卡的时段运行，三种模式也全部通过且输出一致，
store cost 约为 plain 72.0 ms / pipeline 38.8 ms / legacy 74.1 ms）。
因此**性能定量结论以 5.3 的受控微基准为准**；e2e 主要证明：
流水线在多 chunk 真实推理中被触发、密文/解密链路正确、三种模式输出完全一致。

### 5.3 性能基准（受控微基准）

运行：

```bash
bash impl/910b2/scripts/run_pipeline_bench.sh
# JSON 结果：/workspace/kvcache-dev/benchmark_results/pipeline_benchmark.json
```

配置：真实 Qwen2.5-7B KV chunk 形状 `(2, 28, 256, 512)` fp16，单 chunk **14,680,064 bytes
（14.00 MiB）**；每项 warmup 2 次、测量 5 次取中位数；`ACCLLM_ENCRYPTION=1`、
`ACCLLM_PIPELINE=1`、depth=2。

#### 阶段耗时（单 chunk，中位数）

| 阶段 | 耗时 |
|---|---|
| `multi_layer_kv_transfer` 提取（event） | **0.094 ms** |
| AES 异步 out（event，仅内核） | **19.094 ms** |
| AES legacy 同步接口（wall，含同步/额外拷贝） | **19.268 ms** |
| 异步 D2H 到 pinned host（event） | **1.917 ms** |
| 三项和（提取+AES+D2H） | **21.105 ms** |

分析：AES 为绝对瓶颈（14.7MB / 19.1ms ≈ 734 MiB/s，与官方 910B 优化后算子吞吐吻合），
D2H 仅占 ~9%；因此流水线能隐藏的主要是 D2H（以及旧路径的同步/拷贝开销）。

#### legacy vs pipeline store 总耗时（中位数，5 次）

| chunks | legacy (ms) | pipeline (ms) | 节省 (ms) | 加速比 | legacy 吞吐 | pipeline 吞吐 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.680 | 20.658 | 0.023 | 1.001× | 0.661 GB/s | 0.662 GB/s |
| 2 | 41.517 | 39.828 | 1.689 | 1.042× | 0.659 GB/s | 0.687 GB/s |
| 4 | 82.348 | 77.573 | 4.775 | 1.062× | 0.664 GB/s | 0.705 GB/s |
| 8 | 164.475 | 153.988 | 10.488 | 1.068× | 0.665 GB/s | 0.710 GB/s |

解读：

- **1 chunk**：`len(memory_objs) < 2` 走旧路径，无收益也无退化（差异在噪声内）；
- **多 chunk**：收益随 chunk 数近似线性增长（每个间隔隐藏约 1.5~1.9 ms 的 D2H）；
- **理论上限**：`M` 个 chunk 最多隐藏 `(M-1) × T_d2h`；8 chunks 上限
  `7 × 1.917 = 13.42 ms`，实测隐藏 10.49 ms，重叠效率约 **78%**；
  剩余差距来自末尾 chunk 的 D2H 无法隐藏、slot 复用等待/流水线启动开销、
  host 提交与最终同步；
- **为何加速比只有 ~6.8%**：AES 单 chunk 需 ~19 ms，而 D2H 仅 ~1.9 ms；
  若未来进一步优化 AES 算子（或增大 chunk / D2H 占比），流水线收益会相应放大；
- 旧路径单 chunk 已包含一次同步 AES + 额外 `out→input` 设备拷贝，流水线改用
  out-of-place 异步接口后也消除了这部分开销（特别在 e2e 小 chunk 场景更明显）。

---

## 6. 开发过程记录（踩坑与修复）

1. **`torch.equal` 对密文 fp16 误报不等**：
   加密后字节被按 fp16 解释时可能出现 NaN，`torch.equal` 对 NaN 比较返回 False。
   所有密文正确性比较统一改为 `.view(torch.uint8)` 逐字节比较。
2. **独立单测构造 Connector 报 `Tried to instantiate dummy base class Stream`**：
   LMCache 父类使用 `torch.cuda.Stream()`，vLLM-Ascend 运行时才把它猴子补丁成
   `torch.npu.Stream`。单测/基准脚本中显式执行 `torch.cuda.Stream = torch.npu.Stream`。
3. **standalone 脚本中 `torch.tensor(..., device="npu")` 报 ACL 错误 507057**：
   未初始化默认 NPU 设备；脚本开头加 `torch.npu.set_device(...)` 解决。
4. **合成 kvcaches 使用 `num_layers=2` 触发误判**：
   `KVCacheFormat.detect` 对“长度为 2 且元素是 5D tensor 的 list”按 SGLang NPU
   `SEPARATE_KV` 处理，导致 kernel remote error；单测改用 `num_layers=4` 的 merged KV
   格式（`list` of `[2, nb, bs, nh, hd]`）验证。
5. **基准脚本预热只提交 1 chunk 时未初始化 pipeline slots**：
   `len<2` 会走旧路径；阶段测量改为直接初始化 pointers/key/slots。
6. **`workspace_size` 查询结果为 0**：当前算子无需 workspace；
   实现仍按通用情况支持 `ws_size>0`，Python 侧分配 `max(1, ws_size)` 的 uint8 tensor。
7. **`env.sh` 默认导出 `ACCLLM_ENCRYPTION=0`**：测试/基准脚本在 import 前显式
   `os.environ["ACCLLM_ENCRYPTION"] = "1"`，避免 `setdefault` 不生效。
8. **多 chunk e2e 首次失败为设备显存不足**：
   同机存在 PD 分离服务占用 ~57GB/卡，vLLM 启动报
   `Free memory on device (5.09/60.96 GiB) ... less than desired`；等待/换空闲卡后重跑通过。
9. **e2e 结果比较**：三次运行在 `LMCACHE_CHUNK_SIZE=128` 下各输出 6 条文本
   （Round1/Round2 各 3 条），脚本解析确认 plain / pipeline / legacy 完全一致。

---

## 7. 已知限制与后续方向

1. **只做了 store（NPU→CPU）路径**：load（CPU→NPU 解密/scatter）仍是逐 chunk 串行；
   后续可对称地用双 stream + 双缓冲实现 H2D 与解密的重叠。
2. **适用路径限制**：仅 flat 单组 `KV_2LTD` / `KV_MLA_FMT`；310P、multi-plane、
   mixed-group、DSA_C8 自动回退旧路径（与原加密支持范围一致）。
3. **至少需要 2 个 chunk**：单 chunk 无流水收益，自动回退旧路径。
4. **不能拆 chunk 做子块流水**：AES 算子固定 IV=0、counter 每次从 0 开始；
   若未来算子支持外部 IV/counter offset，可把单个大 chunk 拆成子块进一步流水/并行。
5. **shape 变化有 bubble**：最后一个不满 chunk 导致 shape 变化时会同步排空并重分配 slots；
   可通过按最大 shape 分配后在尾部切片来避免，但会增加少量复杂度。
6. **流水线最终仍需 host sync**：为保持 `batched_from_gpu` 返回后 CPU 密文立即可用的契约，
   末尾同步 `copy_stream`；若未来支持异步 store（`store_async`），可将完成事件继续后移。
7. **固定 IV 安全限制（既有问题，未改变）**：所有 chunk 使用同一 key/固定 IV；
   流水线不改变加密算法，安全增强需另行设计（每 chunk nonce / 密钥派生等）。

---

## 8. 快速复现

```bash
# 环境
source impl/910b2/scripts/env.sh

# 编译 C 扩展 + 部署 Python overlay
bash impl/910b2/scripts/build_c_extension.sh
cp -r impl/910b2/lmcache_ascend_overlay/lmcache_ascend /workspace/LMCache-Ascend/

# 单测（含既有回归）
bash impl/910b2/scripts/run_pipeline_tests.sh

# 性能基准
bash impl/910b2/scripts/run_pipeline_bench.sh

# 多 chunk 端到端（plain / encrypted+pipeline / encrypted+legacy）
DEVICE=0 MAX_TOKENS=24 bash impl/910b2/scripts/run_pipeline_e2e.sh
```
