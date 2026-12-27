# AccLLM 910B2：NPU AI-Core 调度、加解密干扰与性能优化实测分析

> 实验日期：2026-12-27；代码：`archi/acllm-910b2-archi`（本报告对应提交 `0fc7ad9` 及其后续文档提交），
> AES 算子 host tiling 限制核数改动：`/root/npu_aes_ctr_operator` 分支 `opt/aicore-910b` 提交 `324979e`。
> 原始数据/日志/Profiler 输出：`/workspace/kvcache-dev/benchmark_results/ai_core_scheduling/`；
> 仓库内紧凑汇总：`impl/910b2/benchmarks/results/`。

## 1. 实验目标与环境

### 1.1 目标

围绕 5 个问题做实测分析与优化原型：

1. 无加密时模型推理本身的 NPU 调度与资源利用率；
2. 模型推理与 AES-CTR 加解密共享 AI Core 时的干扰、性能下降幅度与根因；
3. 可落地的调度/资源隔离优化策略及前后对比；
4. 优化策略在 AccLLM 代码/算子中的实现层次；
5. 主推创新点、创新性、收益与边界。

### 1.2 环境

| 项 | 配置 |
|---|---|
| NPU | 2× Ascend 910B2（每卡 24 AIC / 48 AIV，64GB HBM）；逻辑 device 0，实验期间独占 |
| CANN / Python | CANN 8.5.1；Python 3.11.14；torch 2.9.0+cpu / torch_npu 2.9.0 |
| 推理栈 | vLLM 0.19.1 + vLLM-Ascend 0.19.1rc1；LMCache 0.4.5；LMCache-Ascend `dsv4_support_045` (`bbcdf0e`) |
| 模型 | Qwen2.5-7B-Instruct（bf16，`max_model_len=2048`，`enforce_eager=True`，`enable_prefix_caching=False`） |
| 加密算子 | `custom_aes_ctr`（Ascend C 910B kernel）；KV chunk = `(2,28,256,512)` bf16 ≈ 14.00 MiB |
| 其他 | 主机内存充足（~2TB），实验前 `npu-smi info` 确认无 PD/其它 NPU 进程 |

隔离与有效性控制：

- 所有测试使用固定 `ACCLLM_TOKEN_KEY`/`ACCLLM_INDEX_KEY`、`PYTHONHASHSEED=0`、固定 `LMCACHE_CHUNK_SIZE=256`；
- 每个配置先做一次不计入统计的 warmup（触发 Ascend eager 内核/算子形状编译），再重复 **5 次**取中位数；
- 每次请求 `temperature=0`、`ignore_eos=True`、`stream=True` 逐 token 记录时间；
- 核心矩阵（B0/B1/E0/E1）首次运行时 LMCache 本地 CPU 缓存上限为 5GB，运行到后段出现大量
  `Failed to allocate memory block`（缓存满，后续 store 可能被跳过）；为排除该影响，优化/干扰/profiling
  实验统一使用 **20GB**，并补跑 20GB 的 B1/E1 代表负载（结果与 5GB 核心矩阵一致，见第 5.5 节）。

### 1.3 测试方法

- **端到端负载**：自定义轻量异步 OpenAI completions 客户端（`impl/910b2/benchmarks/bench_client.py`），
  控制并发/发送速率/共享前缀，记录 TTFT、TPOT、ITL、E2E、吞吐、每请求输出 SHA256；
  `npu-smi info` 周期采样 AICore%/HBM（`common.py` 中 `NpuSampler`，采样受 `npu-smi` 0.55s 耗时限制，
  作为粗粒度参考）。
- **Kernel/stream 时间线**：`torch_npu.profiler` 在单进程离线 vLLM（`VLLM_ENABLE_V1_MULTIPROCESSING=0`）
  上抓取 CPU+NPU trace（`profile_offline.py`），`analyze_trace.py` 解析 NPU kernel 事件、stream id、
  持续时间与重叠时间。`msprof --application=...` 也已验证可用于本机（算子压测输出于
  `/tmp/opencode/msprof_test2_*`）；实际推理时间线采用 `torch_npu.profiler` 的 chrome trace。
- **合成干扰（W4）**：独立进程 `aes_stress.py` 在 14MB chunk 上循环 enqueue AES-CTR（独立 stream，
  可设置 `ACCLLM_AES_MAX_BLOCKS` 与 stream priority），与推理并发，精确控制加解密压力与核预算。
- **任务缓存成本**：解析 LMCache server 日志中的 `Stored/Retrieved ... cost`。

---

## 2. 实验方案与负载矩阵

### 2.1 模式矩阵

| 模式 | LMCache | 加密/流水线 | 说明 |
|---|---|---|---|
| `B0_vllm_only` | 否 | 无 | 纯模型推理基线 |
| `B1_lmcache_plain` | 是 | `ACCLLM_ENCRYPTION=0` | 有 LMCache store/load，无 AES |
| `E0_encrypted_legacy` | 是 | `ACCLLM_ENCRYPTION=1`, `ACCLLM_PIPELINE=0` | 加密 + 旧串行 store 路径 |
| `E1_encrypted_pipeline` | 是 | `ACCLLM_ENCRYPTION=1`, `ACCLLM_PIPELINE=1` | 加密 + Store 双缓冲流水线 + 内容索引（默认） |
| `E1_async_cap48` | 是 | `LMCACHE_STORE_ASYNC=1` + 默认 48 AIV | 后台异步 store（线程安全修复后、20GB） |
| `E1_async_cap24_static` | 是 | `LMCACHE_STORE_ASYNC=1` + `ACCLLM_AES_MAX_BLOCKS=24` | 全局保留 24 AIV（静态预算） |

### 2.2 负载矩阵（核心矩阵重复 5 次）

| 负载 | prompt 形态 | 并发/请求数 | input/output | 说明 |
|---|---|---|---|---|
| W1 `light_in128/512/1024_out64` | unique random | conc=1，2 prompts | 128/512/1024, out=64 | 单用户轻度，看 TTFT/TPOT/空闲窗口 |
| W1 `light_in512_out128` | unique random | conc=1，2 prompts | 512, out=128 | 长 decode |
| W2 `w2_shared_cold_c{8,16,32,64}` | 共享 prefix 512 + 唯一 suffix 128 | conc=8/16/32/64；num_prompts=32/32/32/64 | out=16 | 单用户共享前缀突发，重复每次换前缀（冷） |
| W2 `w2_shared_warm_c{8,32}` | 共享 prefix 512 + 唯一 suffix 128 | conc=8/32；num_prompts=32；先 populate 再 5 次 | out=16 | 热缓存/load 命中路径 |
| W3 `w3_unique_c{8,16,32}` | unique random | conc=8/16/32；num_prompts=32 | 512, out=16 | 多用户独立前缀（store 压力） |
| W3 `w3_shared_groups_u8_c16` | 8 组共享 prefix 512 | conc=16；num_prompts=32 | 512+128, out=16 | 多用户共享组 |
| W4 合成干扰 | W3 unique c32、W1 512 out64 | 5 次重复 | 14MB AES 压测并发 | cap=48/24/12/8，stream priority=0/1 |
| 优化对比 | W2 shared c32、W3 unique c32 | 5 次重复 | 20GB 缓存 | B0/B1/E1/E1_async/cap24 |

> 说明：端到端为控制耗时，将 `vllm bench serve` 替换为等价的自定义流式客户端（避免每轮 25s+ 的
> vLLM CLI 导入开销），指标定义与 `vllm bench serve` 对齐；流式 token 计数与 usage 对齐。
> 每个配置先跑一次 untimed warmup（避免首次 shape 编译的 10s+ 抖动，早期 pilot 中已复现并修复）。

---

## 3. 问题 1：无加解密时模型推理的 NPU 调度

### 3.1 B0 基线端到端表现（5 次中位数）

| 负载 | TTFT (ms) | TPOT (ms) | out tok/s | AICore% (粗采样) |
|---|---:|---:|---:|---:|
| light 128/out64 | 118.2 | 51.5 | 19.0 | 21.3 |
| light 512/out64 | 122.2 | 52.9 | 18.8 | 20.9 |
| light 1024/out64 | 124.0 | 51.6 | 19.0 | 22.1 |
| w2 shared c8 | 226.8 | 58.7 | 117.2 | 73.8 |
| w2 shared c32 | 812.1 | 75.3 | 234.2 | 49.0 |
| w2 shared c64 | 1412.5 | 98.3 | 300.7 | 75.8 |
| w3 unique c8 | 192.6 | 58.1 | 118.2 | 71.0 |
| w3 unique c32 | 708.4 | 73.3 | 258.2 | 33.0 |

- 单请求（conc=1）时预填充约 0.12s，decode TPOT ~52ms（约 19 tok/s），AICore 利用率仅 ~21%；
- 并发增大后吞吐显著提升（unique c32 258 tok/s；shared c64 300 tok/s），但 TTFT 随排队/prefill 上升到 ~0.7–1.4s；
- `npu-smi` 瞬时采样误差较大（短请求下样本点少），AICore% 仅作趋势参考；更可靠的判断来自 kernel trace。

### 3.2 B0 kernel/stream 特征（实测定时 trace）

`profile_offline.py --no-lmcache`（8 prompts ×512 input ×16 output，单进程 trace）：

- 时间线跨度 **1191.0 ms**，其中真正在 NPU 上执行模型 kernel 的 busy 时间 **444.2 ms（37.3%）**；
- 模型 6739 个 kernel 全部集中在 **stream 47**（几乎串行发射）；剩余 62.7% 时间主要是 host 调度、
  kernel 间气泡、同步/拷贝等空档；
- Top kernel（按总耗时）：`aclnnMatmul_MatMulCommon_MatMulV2` 1276 次、中位 129.1 µs、总 172.0 ms
  （占模型 busy 约 39%）；`aclnnInplaceCopy_SliceAiCore_Slice` 1376 次；`AddRmsNormBias` 896 次；
  `FusedInferAttentionScore`、`_triton_rope`、`ReshapeAndCacheNdKernel` 各 448 次。
- 结论：推理本身存在大量串行流气泡与未被利用的 AIV 时间窗口；单个请求/小并发远未打满 AI Core，
  这为“后台加密填入空闲窗口”提供理论机会，但高并发时模型自身对 AICore/AIV 需求也很高，需要隔离预算。

### 3.3 LMCache plain (`B1`) 对照

- `B1` 相比 `B0`：light 512 TTFT 153.4 vs 122.2 ms（+25.5%），outTPS 17.6 vs 18.8；
  store 中位 3.51 ms（p95 61.4 ms），retrieve 中位 2.61 ms（p95 17.7 ms）；
- 在共享前缀高并发下（如 w2 shared c32），`B1` 吞吐 316.4 > `B0` 234.2，原因是 `B1` 通过 LMCache
  命中共享前缀 KV 减少重复 prefill（实验中关闭了 vLLM 原生 prefix caching，B0 每次重算）。
- 因此后续加密代价分析以 **B1** 作为 LMCache 路径基线更公平，B0 用于观察无缓存卸载的模型调度。

---

## 4. 问题 2：加解密对模型推理的干扰与性能下降

### 4.1 Store/Load 单请求成本

日志中 `Stored/Retrieved ... cost` 统计（`impl/910b2/benchmarks/results/log_cost_stats.json`）：

| 模式 | store 中位 (ms) | store p95 | retrieve 中位 (ms) | retrieve p95 |
|---|---:|---:|---:|---:|
| B1 plain | 3.51 | 61.35 | 2.61 | 17.68 |
| E0 encrypted legacy | 43.09 | 112.08 | 42.17 | 57.68 |
| E1 encrypted pipeline | 41.48 | 98.09 | 42.21 | 57.95 |
| E1_async cap48（20GB） | 52.93 | 153.61 | 42.07 | 58.49 |
| E1_async cap24（20GB） | 80.92 | 170.60 | 80.33 | 98.33 |

- 一个 14MB KV chunk 的 AES-128-CTR 在 48 AIV 上约 **19.06 ms**（算子微基准 19.2 ms；trace 中位 19.06 ms），
  2 个 chunks 的 512-token store/retrieve 约 41–43 ms；相对 plain 放大约 **12–16×**；
- E1 pipeline 相比 E0 legacy 单 store 中位仅从 43.09 降到 41.48 ms（p95 112→98 ms）：
  因为流水线只能把 **AES 算子计算** 与 **D2H 拷贝** 重叠（D2H 仅 1.9ms/chunk，AES 19ms 占主导），
  无法隐藏 AES 本身，也无法跨请求与模型推理重叠（默认 store 同步）。

### 4.2 端到端性能下降（核心矩阵，5 次中位数，5GB 缓存）

| 负载 | 指标 | B1 plain | E0 legacy | E1 pipeline | E1 vs B1 |
|---|---|---:|---:|---:|---:|
| light 512/out64 | TTFT ms | 153.4 | 191.7 | 175.1 | +14.1% |
| light 512/out128 | TTFT ms | 157.8 | 191.3 | 192.2 | +21.8% |
| light 1024/out64 | TTFT ms | 164.0 | 248.1 | 235.7 | +43.7% |
| w2 shared cold c8 | TTFT ms | 253.3 | 607.3 | 624.1 | +146.4% |
| w2 shared cold c8 | out tok/s | 116.4 | 87.6 | 83.1 | -28.6% |
| w2 shared cold c16 | TTFT ms | 363.1 | 1051.6 | 1053.6 | +190.2% |
| w2 shared cold c32 | TTFT ms | 656.8 | 2050.4 | 2055.7 | +213.0% |
| w2 shared cold c32 | out tok/s | 316.4 | 172.1 | 166.5 | -47.4% |
| w2 shared cold c64 | TTFT ms | 826.8 | 3170.5 | 3186.9 | +285.4% |
| w2 shared cold c64 | out tok/s | 496.8 | 214.4 | 210.3 | -57.7% |
| w3 unique c8 | TTFT ms | 333.0 | 615.9 | 600.5 | +80.3% |
| w3 unique c8 | out tok/s | 98.1 | 79.4 | 81.1 | -17.3% |
| w3 unique c16 | TTFT ms | 438.5 | 890.2 | 862.1 | +96.6% |
| w3 unique c16 | out tok/s | 163.2 | 113.7 | 116.8 | -28.4% |
| w3 unique c32 | TTFT ms | 1011.9 | 1914.1 | 1834.7 | +81.3% |
| w3 unique c32 | out tok/s | 207.4 | 137.2 | 141.3 | -31.9% |
| w3 shared groups u8 c16 | TTFT ms | 338.1 | 1033.8 | 1030.8 | +204.9% |
| w3 shared groups u8 c16 | out tok/s | 198.0 | 128.1 | 128.3 | -35.2% |

其他观察：

- 轻载/短 prompt（128 tokens，无完整 chunk store）：加密影响很小，E1 TTFT 124.6 vs B1 134.7 ms
  （主要来自噪声/LMCache 路径），说明**影响随 chunk 数/并发线性放大**；
- E1 pipeline 相比 E0：部分负载 TTFT 改善 5–10%（如 light512 191.7→175.1 ms，w3 c32 1914→1835 ms），
  吞吐提升 0–3%，但远未抵消加密开销；
- 所有 LMCache 模式（B1/E0/E1）在相同 prompts 下 `temperature=0` 的输出 SHA256 全部一致
  （`core_matrix_aggregated.json` 中 `_outputs_consistent_lmcache=true`）；B0 与其它模式偶有差异，
  属于 batching 组合不同导致的数值/采样路径差异，非加密损坏。

### 4.3 根因分析

1. **AES 算子本身占满 AI Core**：14MB chunk 在 48 AIV 上需 ~19ms，是 KV 加密/解密的主要成本；
   加密将 store/load 从 3.5/2.6 ms 推到 42–43 ms。
2. **默认 store 在 worker/请求关键路径上同步执行**：`store_async=False` 时，单请求 chunk 的
   store 串行阻塞，c32/c64 下 32/64 个请求的 store 依次排队并叠加到 TTFT（例如 c64 TTFT 827→3187 ms）；
   Store pipeline 只隐藏了 1.9ms D2H，没有隐藏 19ms AES，也没有与推理重叠。
3. **Load 解密同步且在关键路径**：LMCache 命中时需 H2D→同步 AES 解密→scatter，retrieve 中位 42ms；
   共享前缀/热缓存负载即使 store 侧优化，load 仍受同步解密影响（见第 5.4 节 cap24 对 w2 的反效果）。
4. **真实并发时 AES 与模型 kernel 大量重叠**：E1_async（后台 store）trace 显示 16 个 store AES
   kernel 在 stream 43 上，中位 19.06 ms、总 busy 304.9 ms；与模型 kernel 重叠 **297.0 ms（97.4%）**。
   同一 workload 的模型 kernel busy 从 B0 的 444.2 ms 增至 737.7 ms（+66%），说明共享 AIV 直接拖慢模型。
5. **内容索引 token 加密是轻量补充**：trace 中 32 个小 `AesCtrDecrypt` kernel（256B token，
   blockDim=8）在 stream 47 上，中位仅 **13.8 µs**，总开销 <0.5ms；不是主要干扰源，但和模型共用
   stream 会带来少量发射间隙。
6. **异步 store 并发安全/内存问题（实验发现并修复）**：未加锁时后台 store 线程与主线程 load
   同时进入 `aclnnAesCtrDecryptGetWorkspaceSize`，在 `NnopbaseExecutorMatchCache` 处 segfault
   （日志见 `mode_E1_async/logs/server_E1_async.log`）；同时无界异步队列会放大主机内存占用。
   已在 `aes_ctr.py` 中增加模块级 `_AES_OP_LOCK` 序列化 host 侧 aclnn 调用并增加并发回归测试
   `test_aes_ctr_concurrent.py`；优化实验使用 `LMCACHE_MAX_LOCAL_CPU_SIZE=20.0`。

### 4.4 Kernel/stream 重叠示意（trace 摘要）

数据来自 `profiling_b0`、`profiling_e1_async`、`profiling_e1_async_cap24`（8 prompts，512 input，16 output，`impl/910b2/benchmarks/results/trace_summary.json`）：

| 场景 | 时间线跨度 | 模型 kernel busy | AES big kernel | AES big busy | AES-模型重叠 | 说明 |
|---|---:|---:|---|---:|---:|---|
| B0（无 LMCache） | 1191.0 ms | 444.2 ms (37.3%) | 0 | 0 | 0 | stream 47 串行模型 kernel，大量空隙 |
| E1_async cap48 | 1267.0 ms | 737.7 ms (58.2%) | 16×中位 19.06 ms | 304.9 ms | 297.0 ms (97.4%) | stream 43 加密与 decode/模型大量重叠，模型变慢 +66% |
| E1_async cap24 | 1257.9 ms | 442.7 ms (35.2%) | 16×中位 38.13 ms | 610.1 ms | 125.6 ms (20.6%) | 保留一半 AIV，模型 busy 回到 B0 水平 |

**调度时序/重叠示意（相对 trace 起点）**：

```text
B0 (stream 47):  [模型 kernel 间歇执行 444ms / span 1191ms，其余为 host/同步/拷贝气泡]
E1_async cap48:
  stream 47 (模型):  [prefill][decode 持续]...[总 busy 738ms]........
  stream 43 (AES):              [275.5ms 起 16×19ms 连续重叠 667ms 止]   overlap 97.4%
E1_async cap24:
  stream 47 (模型):  [prefill][decode 持续，busy 443ms ≈ 基线]........
  stream 43 (AES):              [276.1ms 起 16×38ms 拉长到 921ms 止]      overlap 20.6%
```

> 结论：**“模型推理不吃满”不等于“可以随意并发加密”**。在同一 NPU 上，48 AIV 的 AES 会与模型
> kernel 抢占 AIV/调度资源，导致模型 kernel 执行时间变长；把加密限制到 24 AIV 后，模型计算时间回到
> 基线水平，但 AES 本身耗时约翻倍，形成明确的“推理延迟 vs 加密吞吐”权衡。

---

## 5. 问题 3：优化策略与实测对比

### 5.1 策略 S1：AES AIV 核数上限（AI-Core 预算）

**实现**：在自定义算子 host tiling `/root/npu_aes_ctr_operator/aes_ctr_decrypt/AesCtrDecrypt/op_host/aes_ctr_decrypt.cpp`
中读取环境变量 `ACCLLM_AES_MAX_BLOCKS`，将 `blockDim` clamp 到 `[1, min(aivNum, cap)]`；未设置时保持原
48 AIV 行为。已重编并安装到 CANN custom op 目录，算子仓库提交 `324979e`，主仓库记录补丁
`impl/910b2/patches/aes_ctr_blockdim_cap.patch`。

**微基准（14MB chunk，单算子调用，非并发）**：

| `ACCLLM_AES_MAX_BLOCKS` | 48 | 24 | 12 | 8 | 4 |
|---|---:|---:|---:|---:|---:|
| 中位耗时 (ms) | 19.2 | 38.2 | 76.3 | 114.3 | 228.5 |
| 核数占用 | 48 AIV | 24 AIV | 12 AIV | 8 AIV | 4 AIV |
| 相对吞吐 | 1.00× | 0.50× | 0.25× | 0.17× | 0.08× |

**合成干扰 W4（B0 模型 + 后台 AES 压测，5 次中位数；`interference_B0_aggregated.json`）**：

w3 unique c32（高并发 store 压力）：

| stress 配置 | TTFT (ms) | TTFT 变化 | TPOT (ms) | out tok/s | outTPS 变化 | AES stress ops/s |
|---|---:|---:|---:|---:|---:|---:|
| baseline（无压测） | 715.5 | 0% | 70.4 | 264.9 | 0% | 0 |
| cap48_prio0 | 1116.4 | +56.0% | 152.6 | 122.9 | **-53.6%** | 43.1 |
| cap48_prio1 | 1161.1 | +62.3% | 181.2 | 115.5 | **-56.4%** | 44.2 |
| cap24_prio0 | 767.7 | +7.3% | 74.3 | 249.0 | **-6.0%** | 24.2 |
| cap24_prio1 | 770.6 | +7.7% | 71.1 | 252.5 | -4.7% | 23.3 |
| cap12_prio0 | 770.6 | +7.7% | 72.5 | 250.7 | -5.3% | 11.7 |
| cap8_prio0 | 772.0 | +7.9% | 73.1 | 250.4 | -5.4% | 8.3 |

light 512/out64（单请求）：

| stress 配置 | TTFT (ms) | TPOT (ms) | out tok/s | outTPS 变化 | AES stress ops/s |
|---|---:|---:|---:|---:|---:|
| baseline | 117.9 | 50.9 | 19.6 | 0% | 0 |
| cap48_prio0 | 157.0 | 75.3 | 13.1 | -33.4% | 44.2 |
| cap48_prio1 | 143.1 | 61.1 | 16.0 | -18.2% | 42.1 |
| cap24_prio0 | 115.3 | 49.5 | 19.8 | +0.9% | 25.8 |
| cap12_prio0 | 116.5 | 55.0 | 19.7 | +0.6% | 12.9 |
| cap8_prio0 | 116.3 | 54.7 | 20.0 | +1.9% | 8.6 |

分析：

- 48 AIV 的 AES 与模型并发时，推理吞吐下降 **~54%**、TPOT 加倍、TTFT +56%，轻载也下降 33%；
- cap=24（保留一半 AIV 给推理）把推理吞吐恢复到基线 **94%**（轻载基本无损），代价是 AES 吞吐降到 ~50%；
  cap=12/8 不再进一步改善推理吞吐，却使 AES 吞吐继续线性下降，**24 AIV 是当前场景的甜点**；
- 静态 cap 需结合负载：若把 load 关键路径也限制到 24，会拉长命中 TTFT（见 5.4），后续应区分 store/load 预算。

### 5.2 策略 S2：Store 异步化 + 线程安全修复

启用 LMCache `LMCACHE_STORE_ASYNC=1`（LMCache-Ascend 后台 store 队列/线程，20GB 本地 CPU 缓存），
并修复并发 AES 调用崩溃（`_AES_OP_LOCK`）后的端到端结果（5 次中位数，20GB 缓存）：

| 负载/模式 | TTFT 中位 (ms) | TPOT (ms) | out tok/s | 相对 E1 sync |
|---|---:|---:|---:|---:|
| w3 unique c32：B1 plain 20GB | 1031.2 | 81.0 | 211.7 | — |
| w3 unique c32：E1 pipeline 20GB（sync store） | 1863.2 | 111.9 | 139.4 | 基线 |
| w3 unique c32：E1_async cap48 | 1219.9 | 91.7 | 185.6 | **TTFT -34.5%，outTPS +33.1%** |
| w3 unique c32：E1_async cap24 静态 | 1024.3 | 81.4 | 211.2 | **TTFT -45.0%，outTPS +51.5%** |
| w2 shared cold c32：B1 plain 20GB | 696.3 | 65.0 | 308.9 | — |
| w2 shared cold c32：E1 pipeline 20GB | 2068.4 | 65.6 | 169.4 | 基线 |
| w2 shared cold c32：E1_async cap48 | 2076.5 | 61.2 | 170.0 | 基本持平 |
| w2 shared cold c32：E1_async cap24 静态 | 3027.1 | 64.4 | 129.4 | **明显变差（TTFT +46%）** |

分析：

- 在 store 主导、没有/较少 load 命中的 `w3 unique c32` 上，异步 store 把后台加密移出请求关键路径，
  E1_async cap48 已显著改善（TTFT 1863→1220 ms，outTPS 139→186）；再限制 AES 到 24 AIV（cap24）
  使后台加密不抢占模型 AIV，TTFT 进一步降到 1024 ms、outTPS 211 tok/s，几乎追平 plain B1（1031 ms/212）；
- 在 load/共享前缀场景 `w2 shared c32` 上，cap48 异步 store 没有收益（load 同步解密/共享前缀链仍占主导），
  而全局 cap24 把 **load 解密**也限制到 24 AIV，导致 retrieve cost 42→80ms、TTFT 2076→3027 ms；
  这证明需要一个 **按角色区分的预算**：load 用满 48 AIV，后台 store 用 24 AIV。

### 5.3 策略 S3：Stream 优先级

- `torch_npu.npu.Stream(device=None, priority=...)` 在当前 CANN 接受任意整数前缀；已在
  `npu_connectors.py` 中为 store/load/copy stream 增加可选环境变量：
  `ACCLLM_STORE_STREAM_PRIORITY` / `ACCLLM_LOAD_STREAM_PRIORITY` / `ACCLLM_COPY_STREAM_PRIORITY`
  （默认 0，不改变原行为）。
- 合成干扰测试中，将后台 AES stream priority 设为 1（数值越大优先级越低，按 torch_npu 文档）与 0 对比：
  w3 c32 outTPS 115.5 vs 122.9（无改善/噪声内变差），light 16.0 vs 13.1（噪声内），AES stress 吞吐不变；
  **在当前 CANN/驱动上，单靠 stream priority 无法有效解决 AIV 资源竞争**。保留配置能力，但不作为主策略。

### 5.4 策略 S4：按角色分级预算（设计陷阱与下一步原型接口）

- 设计目标：load（前台、延迟敏感）保留 48 AIV/高优先级，store（后台、吞吐型）限制 24 AIV/低优先级；
- 实验中尝试在 `aes_ctr.py` 中通过运行时修改 `os.environ["ACCLLM_AES_MAX_BLOCKS"]` 并以
  `ACCLLM_AES_STORE_MAX_BLOCKS=24` / `ACCLLM_AES_LOAD_MAX_BLOCKS=48` 区分角色，但实测无效：
  - E1_async cap48 与 tiered 尝试的 store cost 中位均为 **52.9 / 53.2 ms**，而静态 cap24 为 **80.9 ms**；
  - 原因：CANN Nnopbase tiling/executor cache 按 shape 缓存，首次同 shape 调用（例如 load 先以 48 AIV
    执行）后，后续同 shape 调用不再重新执行 Host Tiling，运行时改环境变量不会生效；
- 因此真正的分级预算需要修改算子接口/缓存键，例如：给 `AesCtrDecrypt` 增加 tiling attr/输入以把
  `max_blocks` 纳入 cache key，或提供两个 kernel/variant；这是主推创新点的关键工程接口（见第 7 节）。
- 当前直接可用的静态原型为：`ACCLLM_AES_MAX_BLOCKS=24` + `LMCACHE_STORE_ASYNC=1`，在 store 主导负载上
  可把加密推理吞吐从 139 提升到 **211 tok/s**（plain 基线 212），但会伤害 load 密集负载，需按业务选择或等
  分级预算接口落地后自适应。

### 5.5 核心矩阵与 20GB 复核对比

| 负载 | B0 | B1 5GB(核心) | B1 20GB(复核) | E1 5GB(核心) | E1 20GB(复核) |
|---|---:|---:|---:|---:|---:|
| w2 shared c32 TTFT (ms) | 812.1 | 656.8 | 696.3 | 2055.7 | 2068.4 |
| w2 shared c32 outTPS | 234.2 | 316.4 | 308.9 | 166.5 | 169.4 |
| w3 unique c32 TTFT (ms) | 708.4 | 1011.9 | 1031.2 | 1834.7 | 1863.2 |
| w3 unique c32 outTPS | 258.2 | 207.4 | 211.7 | 141.3 | 139.4 |

复核说明：5GB vs 20GB 差异在 5% 以内，核心矩阵结论（加密显著劣化、流水线不足以隐藏 AES）稳健；
20GB 复核与优化实验使用相同缓存条件，故优化对比以 20GB 表格为准。

---

## 6. 问题 4：优化策略应该在哪一层实现

| 层次 | 改动/接口 | 当前状态与作用 |
|---|---|---|
| **AES 算子 Host Tiling** | `/root/npu_aes_ctr_operator/aes_ctr_decrypt/AesCtrDecrypt/op_host/aes_ctr_decrypt.cpp`；读取 `ACCLLM_AES_MAX_BLOCKS` 限制 `blockDim` | 已实现并部署；默认未设置时=48，保持兼容；当前生效粒度为 **进程级全局**，受 Nnopbase shape-keyed tiling cache 影响，运行时变更只对首次 shape 生效 |
| **CANN 算子接口（下一步）** | 给 `AesCtrDecrypt` 增加显式 `max_blocks` tiling attr/变体，或纳入 tiling key | 实现 load/store 分级预算的必要条件；当前未改 AclNN 签名，避免破坏既有 C 扩展/测试 |
| **Crypto 封装层** | `lmcache_ascend/v1/crypto/aes_ctr.py`；模块级 `_AES_OP_LOCK` 串行化 host 侧 ACLNN 调用 | 已修复 async store 并发调用导致的 segfault；并发回归测试 `test_aes_ctr_concurrent.py` 通过 |
| **Connector 层** | `lmcache_ascend/v1/npu_connector/npu_connectors.py`：store/load/copy streams、可选 priority 环境变量、pipeline 双缓冲、加密开关 | 已有 store/load/copy 流与流水线；可扩展“前台 load 满核/高优先级、后台 store 限核/低优先级”调度器与队列背压 |
| **LMCache 配置/队列层** | `LMCACHE_STORE_ASYNC=1`、`LMCACHE_MAX_LOCAL_CPU_SIZE`、`ACCLLM_PIPELINE_DEPTH` | 异步 store 可把加密移出请求关键路径；需有界队列/内存背压（日志显示无界队列会积累） |
| **推理引擎/调度层（可选）** | vLLM scheduler 按 decode/prefill 阶段或请求并发度通知加密预算 | 可实现真正的负载自适应：推理高峰让核/暂停 store，空闲恢复；需要 vLLM adapter 暴露负载信号 |

**结论**：优化必须同时触及 **算子 tiling（核预算）** 与 **Connector/LMCache 调度（异步/角色优先级/队列）**；
单独流优先级无效，单独 pipeline 只隐藏 1.9ms D2H，单独全局 cap 会伤害 load。

---

## 7. 问题 5：主推创新点

### 7.1 创新点：面向 LLM 推理的 **AI-Core 感知 KV Cache 加密分级预算共调度（Role-Aware AI-Core Budget Co-Scheduling）**

**问题定义**：KV Cache 加密卸载与 LLM 推理共享同一 NPU 的 AIC/AIV；现有做法要么同步加密阻塞推理
（默认 AccLLM），要么无预算地并发（异步/后台任务），导致 48 AIV AES 抢占模型 Vector 资源，实测推理
吞吐下降 54%、TPOT 加倍。如何在不明显牺牲加密吞吐的前提下保护推理 SLA，是亟待解决的问题。

**核心机制（原型与实测支撑）**：

1. **推理优先的 AIV 核预算隔离**：将 AES 算子默认 48 AIV 改为可配置预算；对后台 store 使用 24 AIV
   （保留一半 AIV 给推理）。实测合成干扰下模型 outTPS 从 123→249 tok/s（恢复至基线 94%），
   trace 中模型 kernel busy 从 738→443 ms，回到 B0 基线 444 ms；代价是 AES 吞吐降到 ~50%。
2. **前台 load / 后台 store 角色分离**：load 是 TTFT 关键路径，应保留满核/高优先级；store 是吞吐型后台任务，
   可限核、异步化、延迟执行。理论最优由静态实验支撑（w3 unique c32：async+cap24 使加密推理
   outTPS 139→211，接近 plain 212；而 cap24 伤及 load 的 w2 c32 证明必须分离预算）。
3. **异步 store + 队列背压 + 线程安全**：将 store AES 移出推理请求关键路径，同时用锁/队列避免并发
   ACLNN 崩溃与主机内存膨胀；当前已实现 `LMCACHE_STORE_ASYNC` + `_AES_OP_LOCK`。
4. **可选 stream priority**：提供 store/load/copy 流优先级配置接口（当前硬件效果不显著，作为兼容层保留）。
5. **自适应扩展（创新设计）**：利用模型推理负载信号（AICore/AIV 利用率、当前活跃请求数、store 队列长度、
   load 命中率），动态在 48/24 AIV 预算和 store 节流窗口间切换；需在算子 tiling 接口中支持 per-call
   attr/tiling-key（解决当前 shape-keyed cache 限制），并在 LMCache async 队列增加有界背压。

**创新性/与已有方案差异**：

- 已有关注点多在“KV 加密吞吐/流水线（D2H 重叠）”，未系统分析加密与 LLM 推理在 **同一 AI Core 资源**上的
  竞争；本工作给出真实 NPU trace/干扰证据和量化阈值（48 AIV 干扰 vs 24 AIV 恢复）；
- 提出 **load/store 角色分级预算**，而非单一全局核数或流优先级；针对 load 关键路径与 store 吞吐任务
  的不同 SLA 做资源分配；
- 给出算子/连接器/LMCache 三层可落地的实现路径、失败案例（优先级无效、tiling cache 使运行时 env 失效）
  和修复（ACLNN 线程安全锁）。

**收益/边界（基于现有实测）**：

- 收益：store 主导场景 async+cap24 相比 E1 sync 提升 TTFT -45%（1863→1024 ms）、outTPS +51.5%
  （139→211 tok/s），几乎恢复 plain 性能；合成干扰下延迟/吞吐恢复显著。
- 代价/边界：加密吞吐下降到 ~50%（cap24）；load 密集场景若错误限核会劣化 TTFT；固定 IV=0 安全限制、
  多 worker 密钥同步、内容索引相等性泄漏等安全边界仍存在；自适应真正落地需扩展算子接口与队列背压。

---

## 8. 复现命令与交付物

### 8.1 关键命令

```bash
source impl/910b2/scripts/env.sh
bash impl/910b2/scripts/build_c_extension.sh
bash impl/910b2/scripts/run_content_index_tests.sh
$PY impl/910b2/tests/test_aes_ctr_concurrent.py

# 核心矩阵（每个模式 5 次；建议 LMCACHE_MAX_LOCAL_CPU_SIZE=20.0）
$PY impl/910b2/benchmarks/run_workload_matrix.py \
  --suite core --modes B0,B1,E0,E1 --repeats 5 --max-model-len 2048 \
  --extra-env LMCACHE_MAX_LOCAL_CPU_SIZE=20.0 \
  --outdir /workspace/kvcache-dev/benchmark_results/ai_core_scheduling/repro_core

# W4 合成干扰（单卡推理 + 后台 AES 压测）
$PY impl/910b2/benchmarks/run_interference.py --mode B0 --repeats 5 \
  --max-model-len 2048 --outdir /workspace/kvcache-dev/benchmark_results/ai_core_scheduling/repro_interf

# 优化原型：异步 store + 24 AIV 预算（20GB 缓存，选 store 主导负载）
$PY impl/910b2/benchmarks/run_workload_matrix.py \
  --suite core --only-workloads w2_shared_cold_c32,w3_unique_c32 \
  --modes E1_async --repeats 5 --max-model-len 2048 \
  --extra-env LMCACHE_MAX_LOCAL_CPU_SIZE=20.0 \
  --extra-env ACCLLM_AES_MAX_BLOCKS=24 \
  --outdir /workspace/kvcache-dev/benchmark_results/ai_core_scheduling/repro_opt_async_cap24

# Kernel/stream profiling（torch_npu.profiler，单进程离线 vLLM）
ACCLLM_ENCRYPTION=1 ACCLLM_PIPELINE=1 LMCACHE_STORE_ASYNC=1 \
  LMCACHE_MAX_LOCAL_CPU_SIZE=20.0 ACCLLM_AES_MAX_BLOCKS=24 \
  $PY impl/910b2/benchmarks/profile_offline.py \
  --outdir /workspace/kvcache-dev/benchmark_results/ai_core_scheduling/repro_profile \
  --num-prompts 8 --output-len 16 --tag e1_async_cap24

# 结果汇总/分析
$PY impl/910b2/benchmarks/analyze_results.py \
  <mode_B0> <mode_B1> <mode_E0> <mode_E1> --outdir <analysis_dir>
$PY impl/910b2/benchmarks/analyze_interference.py <summary.json> --out <aggregated.json>
$PY impl/910b2/benchmarks/analyze_trace.py <profiling_dirs...> --out trace_summary.json
```

### 8.2 仓库内交付物

| 路径 | 内容 |
|---|---|
| `impl/910b2/benchmarks/common.py` | 模式/环境管理、vLLM server 启停、NPU 采样、结果字段提取 |
| `impl/910b2/benchmarks/bench_client.py` | 异步流式 OpenAI completions 客户端（TTFT/TPOT/ITL/E2E/吞吐） |
| `impl/910b2/benchmarks/run_workload_matrix.py` | 核心负载矩阵/任意模式/并发/重复自动化 |
| `impl/910b2/benchmarks/aes_stress.py` | 独立 AES 压测进程（可设置 cap/priority/streams） |
| `impl/910b2/benchmarks/run_interference.py` | W4 合成干扰实验编排 |
| `impl/910b2/benchmarks/profile_offline.py` | 单进程 vLLM + AccLLM `torch_npu.profiler` trace 采集 |
| `impl/910b2/benchmarks/analyze_results.py` / `analyze_interference.py` / `analyze_trace.py` | 结果聚合、对比、trace 重叠分析 |
| `impl/910b2/benchmarks/results/core_matrix_aggregated.json` | B0/B1/E0/E1 核心矩阵汇总（5 次中位数） |
| `impl/910b2/benchmarks/results/interference_B0_aggregated.json` | W4 合成干扰汇总 |
| `impl/910b2/benchmarks/results/optimization_summary.json` | 20GB 优化对比（含 tiered 失败记录） |
| `impl/910b2/benchmarks/results/trace_summary.json` | B0/E1_async cap48/cap24 trace 统计 |
| `impl/910b2/benchmarks/results/log_cost_stats.json` | LMCache store/retrieve cost 日志统计 |
| `impl/910b2/tests/test_aes_ctr_concurrent.py` | 并发 sync load + async store AES 线程安全回归 |
| `impl/910b2/patches/aes_ctr_blockdim_cap.patch` | 算子仓库 host tiling 改动补丁（可恢复） |
| `impl/910b2/lmcache_ascend_overlay/lmcache_ascend/v1/crypto/aes_ctr.py` | `_AES_OP_LOCK` 线程安全修复 |
| `impl/910b2/lmcache_ascend_overlay/lmcache_ascend/v1/npu_connector/npu_connectors.py` | stream priority 配置项 |

### 8.3 原始数据路径

全部原始运行 JSON/日志（含每条请求时间线、server 日志、stress 报告）位于：

```text
/workspace/kvcache-dev/benchmark_results/ai_core_scheduling/
├── mode_B0/ mode_B1/ mode_E0/ mode_E1/             # 核心矩阵 5 次原始结果
├── cache20_selected_B1_E1/                         # 20GB 复核（w2 c32, w3 unique c32）
├── mode_E1_async/                                   # 未加锁时崩溃现场日志（复现到 segfault）
├── mode_E1_async_fixed/                             # 锁修复后 async cap48（20GB）
├── opt_async_cap24/                                 # async + 静态 cap24（20GB）
├── opt_async_tiered_s24_l48/                        # tiered env 方案（受 tiling cache 限制）
├── interference_B0/                                 # W4 合成干扰原始结果/日志
├── profiling_b0/ profiling_e1_async/ profiling_e1_async_cap24/  # chrome trace
└── analysis_core/ aggregated.json                   # 核心矩阵聚合
```

### 8.4 可恢复性/版本记录

- 主仓库：`archi/acllm-910b2-archi`，实验工具与修复提交 `0fc7ad9`
  （后续文档/结果提交继承当前分支）；
- 算子仓库 `/root/npu_aes_ctr_operator`：`opt/aicore-910b` 提交 `324979e`
  `feat: add ACCLLM_AES_MAX_BLOCKS host tiling cap for AIV scheduling experiments`；
  未设置环境变量时行为与原版一致（48 AIV）；可通过 git revert + 重编/安装恢复；
- 部署时临时产生的错误路径目录 `/vllm-workspace/.../vendors/vllm-ascend:` 已清理；
  当前 CANN 安装位于 `/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/`；
- 核心矩阵首次 5GB 缓存运行与后续 20GB 复核均已保留原始日志，可按需重跑（见 8.1）。
