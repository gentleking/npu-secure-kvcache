# AccLLM 在 2×Ascend 910B2 上的实现（AES-CTR AI-Core 算子）

本目录保存 AccLLM 在当前硬件上的完整实现与对 LMCache-Ascend 的修改。
加解密使用已部署的 Ascend C **AI-Core** 自定义算子 `custom_aes_ctr`（910b kernel）。

## 1. 环境（已核验）

| 组件 | 版本/位置 |
|---|---|
| NPU | 2× Ascend 910B2（物理 NPU 1/5，各 64GB HBM） |
| CANN | 8.5.1 `/usr/local/Ascend/cann-8.5.1` |
| Python | 3.11.14 `/usr/local/python3.11.14/bin/python3` |
| torch / torch_npu | 2.9.0+cpu / 2.9.0 |
| vLLM / vLLM-Ascend | 0.19.1 / 0.19.1rc1（editable，`/vllm-workspace`） |
| LMCache | 0.4.5（pip，`NO_CUDA_EXT`，`--no-deps` 后手动补依赖） |
| LMCache-Ascend | 分支 `dsv4_support_045`，commit `bbcdf0e`（editable） |
| 自定义算子 | `opp/vendors/custom_aes_ctr`（ascend910b kernel + libcust_opapi.so） |

> 选型原因：AccLLM 用进程内 `LMCacheAscendConnectorV1Dynamic`，它只存在于
> `dsv4_support_045`（与 LMCache 0.4.5 绑定）。`main` 已改为 MP 模式，不兼容。

## 2. 文件

- `lmcache_ascend_overlay/`：覆盖到 `/workspace/LMCache-Ascend/` 的实际可用源码
  - `lmcache_ascend/v1/crypto/{__init__,aes_ctr}.py`（AES-CTR 封装，`_op_dir` 指向 `/workspace/kvcache-dev`）
  - `lmcache_ascend/v1/npu_connector/npu_connectors.py`（移植加密逻辑的完整文件）
- `patches/lmcache_ascend_connector_910b.patch`：相对 dsv4 `bbcdf0e` 的 `npu_connectors.py` 增量 diff
- `scripts/`：可复现安装/构建/下载/验证脚本（见下）
- 原始 310P 代码包仍在仓库根 `accllm_package/`（未改动）

## 3. 关键修改（相对 dsv4 原始代码）

1. **`crypto/` 模块**：`aes_ctr_encrypt(tensor, key)` 就地加解密；`_op_dir=/workspace/kvcache-dev`（sys.path 父目录）。
2. **`npu_connectors.py`（`VLLMPagedMemNPUConnectorV2`）**：
   - import `os/numpy`、`aes_ctr_encrypt`；模块级 `_ENCRYPTION_ENABLED = ACCLLM_ENCRYPTION=="1"`。
   - `__init__` 增加 `_encryption_key/_npu_staging/_encryption_enabled`；新增 `_ensure_staging()`、`_init_encryption_key()`（`np.random.randint`→NPU，密钥不出 NPU）。
   - **`to_gpu()`（Load）**：`slot_mapping_npu` 优先，CPU 版搬到 NPU；统一走 NPU staging：
     `staging.copy_(memory_obj.tensor)` →（加密时 `aes` 解密）→ `multi_layer_kv_transfer(staging, …, False)`。
   - **`from_gpu()`（Store）**：`multi_layer_kv_transfer(staging, …, True)` →（加密时 `aes` 加密）→ `memory_obj.tensor.copy_(staging)`。
   - **统一 staging 中转**：c_ops 只接触 NPU 指针，规避 "host registered pointer" 要求（本机 LMCache 后端落在
     `non_cuda_equivalents`，CPU 内存非 host-registered）。同时弃用 fused/gpu_buffer 分支。
3. **不改** `_310p` 方法；**不套用** `vllm_ascend/_310p` 补丁（910B 不适用）。

## 4. 错误与可能原因（排障记录）

本节记录实现过程中遇到的**全部报错**：症状 → 可能原因 → 修复。按发生阶段分组。

### A. 运行环境 / 框架初始化

1. `ModuleNotFoundError: No module named 'torch'`
   - 场景：用系统 `python3` 运行测试。
   - 原因：系统 python 是 3.10，AccLLM 依赖装在 3.11.14。
   - 修复：用 `/usr/local/python3.11.14/bin/python3`（脚本里置顶 PATH / `$PY`）。

2. `ImportError: libhccl.so: cannot open shared object file`（import torch_npu 时）
   - 原因：未 source CANN，torch_npu 依赖 CANN 运行库。
   - 修复：`source /usr/local/Ascend/cann-8.5.1/set_env.sh`。

3. `_register_atb_extensions()` → `OSError: [Errno None] Could not load this library`（vllm-ascend worker）
   - 原因：未加载 ATB(`libatb.so`)，vllm-ascend worker init 需要它。
   - 修复：`source /usr/local/Ascend/nnal/atb/set_env.sh`。

4. `aclnnAddRmsNormBias or ... not in libopapi.so, or libopapi.so not found`
   - 原因：vllm-ascend 自带自定义算子（`_cann_ops_custom`）未进 `ASCEND_CUSTOM_OPP_PATH/LD_LIBRARY_PATH`。
   - 修复：`source /vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/vllm-ascend/bin/set_env.bash`。

### B. Triton（vllm-ascend 0.19 的 block_table 用 Triton 计算 slot_mapping）

5. `Triton is installed but 0 active driver(s) found` / `RuntimeError: 0 active drivers` /
   伴随 `UserWarning: [Errno 2] No such file or directory: 'ccec'`
   - 原因：`_get_bisheng_path()` 先找 `bisheng`；找不到时退回 `TRITON_NPU_COMPILER_PATH`（为空串）拼出字面量 `ccec`。即 `bisheng` 不在 PATH。
   - 修复：PATH 加 `cann-8.5.1/aarch64-linux/ccec_compiler/bin`（其 `bisheng -print-targets` 含 `hiipu64`）。

6. `TypeError: 'function' object is not subscriptable`（`block_table.py` 的 `_compute_slot_mapping_kernel[(grid)](...)`）
   - 原因：Triton 被判为不可用，`@triton.jit` kernel 退化成普通函数，不能 `[grid]` 调用。
   - 修复：同第 5 条（激活 Triton 驱动）。

7. `triton.compiler.errors.MLIRCompilationError [ConvertLinalgRToBinary] ... No such file or directory: 'npuc'`
   - 原因：`_get_npucompiler_path()` 在找不到 `bishengir-compile` 且 `TRITON_NPU_COMPILER_PATH` 为空串时返回字面量 `npuc`。
   - 修复：PATH 加 `cann-8.5.1/aarch64-linux/bin`（含 `bishengir-compile`）。

8. `ImportError: libtorch_npu.so / libtorch_python.so`（Triton 编译 `npu_utils.so` 时）
   - 原因：Triton 生成的 `npu_utils.so` 链接 torch/torch_npu 但无 rpath，运行库不可见。
   - 修复：`LD_LIBRARY_PATH` 加 `site-packages/torch/lib` 与 `site-packages/torch_npu/lib`。

### C. 依赖安装 / 编译

9. LMCache 安装时报 `OSError: CUDA_HOME environment variable is not set`
   - 原因：pip 拿到 sdist 触发 CUDA 扩展编译；aarch64 无 CUDA。
   - 修复：`NO_CUDA_EXT=1` + `--no-deps`（其依赖含 `cufile-python/cupy-cuda13x/nixl-cu13` CUDA 专用包）。

10. LMCache-Ascend 编译 `Failed to build c_ops.so`，底层 `prof_api.h: prof_common.h: No such file`
    - 原因：CANN 8.5 默认开 HIXL，HIXL 子模块的 include 路径不全。
    - 修复：`USE_HIXL=0`（本方案本地 CPU 后端不需要 HIXL）。

11. `ValueError: The file '/usr/local/Ascend/cann-8.5.1/../set_env.sh' is not found`
    - 原因：`setup.py` 在 `USE_HIXL=0`（判定 <8.5）时按旧布局找 `ASCEND_HOME_PATH/../set_env.sh`。
    - 修复：软链 `ln -s /usr/local/Ascend/cann-8.5.1/set_env.sh /usr/local/Ascend/set_env.sh`。

12. `can't copy '.../c_ops.cpython-311...so': doesn't exist`（实际编出 `cpython-310`）
    - 原因：`csrc/CMakeLists.txt` 用 `find_package(Python3)`，PATH 里 `python3` 指向系统 3.10。
    - 修复：确保 `python3.11` 在 PATH 首位后重编。

### D. 运行期（vLLM + LMCache-Ascend）

13. `ValueError: Free memory on device (4.76/60.96 GiB) ... less than desired ... 0.9`
    - 原因：显存被占用（本机遗留 PD 分离服务各占 ~57GB）。
    - 修复：停止占用进程（本次已按确认停止 PD 服务）后再启动。

14. EngineCore `OSError: Could not load this library: /workspace/kvcache-dev/aes_ctr_decrypt_op/_C.cpython-311..so`
    - 原因：**`libcust_opapi.so` SONAME 冲突** —— `custom_aes_ctr` 与 vllm-ascend 的 `op_api/lib/libcust_opapi.so` 同名；EngineCore 里先加载的会占位，AES `.so` 解析到错误的库，缺 `aclnnAesCtrDecrypt` 符号。
    - 修复：把 AES 侧库复制改名 `libcust_aes_opapi.so` 并 `patchelf --set-soname`；对 `_C*.so` 做
      `patchelf --replace-needed libcust_opapi.so libcust_aes_opapi.so` 和
      `--set-rpath '$ORIGIN/lib:<...>/torch_npu/lib'`。

15. `RuntimeError: Unable to retrieve device ptr, is this a host registered pointer ?`
    - 场景：`to_gpu()`/`from_gpu()` 调 `multi_layer_kv_transfer`，**plain 模式**亦复现。
    - 原因：`csrc/utils.h::get_kernel_ptr` 对 CPU 张量调用 `get_device_ptr`，要求是 **host-registered(pinned)** 内存；
      本机 lmcache 后端因 `torch.cuda.is_available()==False` 回退到 `non_cuda_equivalents`，分配的普通 CPU 内存未注册。
    - 修复：**统一经 NPU staging 中转**（`staging.copy_(memory_obj.tensor)` → c_ops 只处理 NPU 指针 →
      `memory_obj.tensor.copy_(staging)`），从根本上绕开 host-registered 要求；加密也在 staging 上加/解密。

16. 同一错误的另一诱因：`to_gpu()` 直接使用 **CPU 版 `slot_mapping`**
    - 原因：c_ops 需要设备上的 slot 指针。
    - 修复：`to_gpu()` 优先 `slot_mapping_npu`，否则把 CPU 版 `.to(kvcaches_device)`（与 `from_gpu` 保持一致）。

### E. 自定义 AES 算子本身

17. `vector core exception`（aivec error，retCode 0x31，日志 `blockDim=1`）
    - 场景：仅出现在 `accllm_package/code/aes_ctr_decrypt_op/test_aes_ctr_decrypt.py`，输入为**极小 2D 张量 + 2D key**（如 `(4,2048)`、key `(1,16)`）。
    - 可能原因：tiling 对极小数据只起 1 个 AI Core（blockDim=1 路径的内核缺陷），或内核假设 key 为一维。
    - 现状：**真实 KV 形态（大 tensor、1D key `[16]`）正常**（roundtrip 正确，字节差异 99.6%）。因此该自带脚本不能代表真实路径，真实验证见第 6 节。

### F. 物理设备

- 实际是 NPU 1/5；脚本用逻辑设备号 `--device 0/1`（`ASCEND_RT_VISIBLE_DEVICES`），不要按物理编号传。

## 5. 复现步骤

```bash
cd impl/910b2/scripts
bash install_stack.sh          # LMCache 0.4.5 + LMCache-Ascend(dsv4) 安装
bash build_c_extension.sh      # 编 C 扩展 + SONAME 修复
bash download_model.sh         # modelscope 下载 Qwen2.5-7B-Instruct
bash run_verify.sh             # crypto 4/4 + verify 字节差异
bash run_e2e.sh                # plain + encrypted 端到端
```

覆盖源码（等价于 build 脚本之前手动做）：
```bash
cp -r impl/910b2/lmcache_ascend_overlay/lmcache_ascend /workspace/LMCache-Ascend/  # 覆盖
```

## 6. 验证结果（本机实测）

> 说明：自带脚本 `test_aes_ctr_decrypt.py` 使用极小 2D 输入 + 2D key，会触发第 4.E 节的
> blockDim=1 内核异常，**它不代表真实路径**。真实路径用 1D key `[16]` + 大 KV chunk。

- 真实 KV 形态算子验证（自定义大张量测试）：`(16384,)` 与 `(2,28,256,256)` 加解密往返正确，字节差异 99.6%
- `test_aes_ctr.py`（crypto，1D key + 大 chunk）：**4/4 passed**
- `accllm-kvmonitor-verify.py`：解密一致，字节差异 **99.6%**（上述 99.6% 即来自此处/大张量测试）
- `accllm-kvmonitor-e2e.py`（Qwen2.5-7B-Instruct）：
  - plain：Round1 1.94s → Round2 1.56s（-19.7%），Test completed
  - encrypted：Round1 2.07s → Round2 1.76s（-15.1%），Test completed，日志出现 `AES-128 key generated on NPU`
  - 两模式生成文本 **完全一致**（加密对推理透明）

## 7. 已知限制

- 加密分支目前只处理标准 `KV_2LTD` flat 单组路径（Qwen2.5 适用）；DSA/mixed multi-plane 路径未加密。
- 统一 staging 中转对 plain 模式有额外一次 H2D/D2H 拷贝（正确性优先）。
- 未跑 `accllm-benchmark.py`（其硬编码的 0.6B/1.5B/7B 模型路径本机不存在）；可用 e2e 的 Round1/Round2 延迟做初步对比。

## 8. Store 加密流水线（`feat/910b2-pipelined`）

在本文档的 910B2 实现（同步加密 store）基础上，新增分支 `feat/910b2-pipelined`
实现 store 路径双缓冲流水线：**上一 chunk 加密后 D2H 传输至 CPU DRAM 的同时，
下一 chunk 在 NPU 上提取并加密**。

- 完整设计/机制/性能对比/测试结果见 [`910b2-pipeline.md`](910b2-pipeline.md)。
- 核心改动：
  - C 扩展新增异步 out 接口 `decrypt_out_async`、`workspace_size`、`memcpy_d2h_async`；
  - `VLLMPagedMemNPUConnectorV2` 增加双缓冲 slots + `copy_stream` + 事件同步；
  - 默认开启 `ACCLLM_PIPELINE=1`（`=0` 回退旧路径），`ACCLLM_PIPELINE_DEPTH=2`；
  - 单测：`tests/test_aes_ctr_async.py` 2/2、`tests/test_pipeline_store.py` 5/5；
  - 受控微基准（14MiB chunk）：8 chunks store 164.48ms → 153.99ms（+6.8%）；
  - 多 chunk e2e（chunk_size=128，3 chunks）：plain / encrypted+pipeline / encrypted+legacy
    三模式全部通过且输出 6/6 完全一致。

---

## 9. 架构图、数据流与安全元数据归属

本节汇总 AccLLM 在 910B2 上的组件架构、KV Cache 数据通路、内容索引/查找链路、
store 流水线时序，以及密钥/安全元数据在 NPU 侧与 CPU 侧的分工。
当前实现状态与 Layer 3 目标设计在图中分别标注。

### 9.1 总体组件架构与信任边界

```text
┌─────────────────────────────────── CPU / Host（不可信域） ─────────────────────────────────────┐
│                                                                                              │
│  vLLM V1 EngineCore (Scheduler / Worker)                                                      │
│    Request: prompt_token_ids (CPU 明文，Layer 1 待解决)                                        │
│    Attention / paged KV cache 存放于 NPU HBM                                                    │
│      │                                                                                        │
│      └─► LMCacheConnectorV1 proxy                                                             │
│            └─► LMCacheAscendConnectorV1Dynamic                                                │
│                  └─► vllm_v1_adapter (slot_mapping、lookup、store 调度)                        │
│                        └─► AscendLMCacheEngine                                                │
│                              ├─ TokenDatabase：token_ids → chunk_hash                         │
│                              │    · 当前：CPU builtin hash（无密钥，Layer 3 未实现）             │
│                              │    · 目标：调用 NPU token-hash op（K_idx 不出 NPU）              │
│                              ├─ CacheEngineKey(model_name, world_size, worker_id,             │
│                              │                  chunk_hash, dtype, tags/request_configs)     │
│                              └─ StorageManager                                                │
│                                   ├─ LocalCPUBackend：pinned host MemoryObj（密文）            │
│                                   ├─ LocalDiskBackend：磁盘文件（密文）                         │
│                                   └─ RemoteBackend / P2P / PD：密文 + key/元数据（非明文 KV）   │
│                                                                                              │
│  VLLMPagedMemNPUConnectorV2（NPU Connector，流水线所在层）                                      │
│    ├─ store 流水：slots{plain, cipher, workspace, encrypt_done, copy_done}                     │
│    │              store_stream（提取+AES）/ copy_stream（异步 D2H）                            │
│    ├─ load 路径：staging + load_stream + AES 解密 + c_ops scatter                              │
│    └─ crypto 封装：aes_ctr_encrypt / aes_ctr_encrypt_out_async / d2h_copy_async               │
│                                                                                              │
│  C extension：aes_ctr_decrypt_op/_C*.so（aclnn wrapper + aclrtMemcpyAsync）                    │
└──────────────────────────────────────┬───────────────────────────────────────────────────────┘
                              PCIe / HCCS │ 仅密文、索引结果、非秘密元数据跨边界
┌──────────────────────────────────────▼───────────────────────────────────────────────────────┐
│  NPU 侧（可信硬件域；密钥与明文 KV 所在）                                                       │
│                                                                                              │
│  NPU HBM：                                                                                    │
│    · vLLM paged KV cache（明文）                                                              │
│    · store staging：plain buffer（明文）/ cipher buffer（密文）                               │
│    · load staging：密文 buffer / 解密后明文 buffer                                             │
│    · Key tensors：K_kv（AES-128）、[目标] K_idx/salt（token hash）                              │
│    · pipeline workspace / events / c_ops pointer table                                        │
│                                                                                              │
│  Ascend C / AI Core 算子：                                                                    │
│    · lmcache_ascend.c_ops.multi_layer_kv_transfer（paged KV ↔ staging，提取/scatter）          │
│    · aclnnAesCtrDecrypt（custom_aes_ctr，AES-128-CTR 加/解密）                                 │
│    · [Layer 3 目标] NPU token-hash op（AES-ECB/PRF，K_idx 不出 NPU）                            │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 9.2 Store 数据流（NPU → CPU，加密；当前流水线分支）

```text
[CPU] cache_engine.store()
  │  tokens → chunk_hash → CacheEngineKey；storage_manager.allocate() 得 MemoryObj（pinned host）
  ▼
[CPU] gpu_connector.batched_from_gpu(memory_objs, starts, ends,
                                     kvcaches, slot_mapping, ordering_event)
  │
  │ 1) 初始化（在 store_stream 上）：
  │    · initialize_kvcaches_ptr / _initialize_pointers → kv_cache_pointers（NPU）
  │    · _init_encryption_key() → K_kv = _encryption_key（NPU tensor，不出 NPU）
  │    · 分配/复用 slots：plain / cipher / workspace + events
  │    · store_stream.wait_event(ordering_event)（KV 数据已就绪）
  │
  ├─► store_stream（计算流）──────────────────────────────────────────────────────────────┐
  │     for chunk i (slot = i % depth):                                                    │
  │       if slot 复用: store_stream.wait_event(slot.copy_done)                            │
  │       lmc_ops.multi_layer_kv_transfer(                                                │
  │           slot.plain, kv_cache_pointers, slot_mapping[start_i:end_i], ..., is_store=True)
  │           └─ NPU paged KV cache (明文) ──提取──► slot.plain (NPU 明文 staging)           │
  │       aes_ctr_encrypt_out_async(slot.plain, K_kv, slot.cipher, slot.workspace)          │
  │           └─ aclnnAesCtrDecrypt 在 AI Core 上 AES-128-CTR 加密 → slot.cipher (密文)     │
  │       slot.encrypt_done.record(store_stream)                                           │
  │                                                                                        │
  │     chunk i+1 的提取+加密可在 store_stream 继续排队，与 chunk i 的 D2H 并行               │
  └────────────────────────────────────────────────────────────────────────────────────────┘
  │
  └─► copy_stream（D2H 流）──────────────────────────────────────────────────────────────┐
        wait_event(slot.encrypt_done)                                                     │
        d2h_copy_async(memory_obj.tensor, slot.cipher)                                    │
          └─ aclrtMemcpyAsync(D2H)：NPU 密文 ──► CPU pinned host MemoryObj.tensor（密文）   │
        slot.copy_done.record(copy_stream)                                                │
      └──────────────────────────────────────────────────────────────────────────────────┘
  │
  │ 2) 收尾：copy_stream.synchronize() + store_stream.synchronize()
  ▼
[CPU] MemoryObj.tensor（密文，pinned CPU DRAM）
  │
  └─► storage_manager.batched_put(keys, memory_objs)
        ├─ LocalCPUBackend（LRU hot cache，CPU DRAM，密文）
        ├─ LocalDiskBackend（磁盘，密文）
        └─ RemoteBackend / P2P / PD（远程/跨机，密文 + CacheEngineKey 元数据）
```

> 旧串行路径（`ACCLLM_PIPELINE=0` 或单 chunk）：每个 chunk 内 `提取 → 同步 AES（含 out→staging 拷贝）→ D2H`，chunk 间不重叠。
> 明文 KV 只存在于 NPU HBM 的 paged cache / staging；**D2H 只搬密文**。

### 9.3 Load 数据流（CPU → NPU，解密；当前未做流水）

```text
[CPU] token_ids → chunk_hash → CacheEngineKey
  │
  ├─ StorageManager / lookup_client 查 key：
  │    hit → MemoryObj.tensor（密文，位于 pinned CPU / disk / remote）
  │    miss → NPU forward 计算 KV → 走 9.2 store 路径
  ▼
[NPU Connector] batched_to_gpu(memory_objs, starts, ends, kvcaches, slot_mapping)
  │ with torch.npu.stream(load_stream):
  │   staging.copy_(memory_obj.tensor)         # H2D：密文 → NPU staging
  │   aes_ctr_encrypt(staging, K_kv)           # NPU AI Core AES-CTR（CTR 对称 = 解密）
  │   lmc_ops.multi_layer_kv_transfer(
  │       staging, kv_cache_pointers, slot_mapping[start:end], ..., is_store=False)
  │                                            # 明文 scatter 回 paged KV cache
  │   [use_mla] memory_obj.metadata.fmt = KV_MLA_FMT
  │
  └─ load_stream.synchronize() / 等待完成，确保 Attention 读取前 KV 已就绪
  ▼
[NPU] vLLM Attention 使用 paged KV cache 明文（明文全程不离开 NPU）
```

### 9.4 内容索引与缓存查找数据流

> 注：本节末的 Layer 3 目标设计指 `K_idx`/salt 完全留在 NPU 的方案；
> `feat/910b2-encrypted-content-index` 另实现了“`K_token` 留 NPU 加密 token_ids + `K_idx` 在
> CPU 做 HMAC”的混合方案，见第 10 节与 `910b2-content-index.md`。

#### 原 LMCache 实现（未启用内容索引/`ACCLLM_ENCRYPTION=0`）

```text
[CPU] vLLM Request / prompt tokens（明文 token_ids）
  │
  ▼
LMCache TokenDatabase._hash_tokens（CPU builtin hash / hash_func，无密钥，前缀链式）
  │
  ▼
chunk_hash (int)  ──►  CacheEngineKey(
                         model_name, world_size, worker_id,
                         chunk_hash, dtype, tags/request_configs)
  │
  ▼
[CPU] StorageManager / LocalCPUBackend / LocalDiskBackend / Remote lookup
  │
  ├─ hit:  MemoryObj.tensor（密文） ──► 9.3 load：NPU 解密 → paged KV
  └─ miss: NPU 计算新 KV ──► 9.2 store：NPU 加密 → CPU 密文 ──► 写入缓存
```

当前安全缺口：
- `chunk_hash` 无密钥，可被字典攻击还原 token（Layer 3）；
- `token_ids` 明文在 CPU（Layer 1）；
- `K_kv` 目前每个 connector 随机生成，多卡尚未同步；`_init_encryption_key` 用 numpy（CPU）生成随机数后转 NPU，严格“密钥不出 NPU”仍需改进。

#### Layer 3 目标设计（NPU 计算 keyed token hash）

```text
[CPU] token_ids / vLLM input_ids
  │  (vLLM model runner 已有 input_ids 在 NPU；调度器路径需要时 H2D)
  ▼
[NPU] token-hash 接口：AES-ECB(K_idx, padded token blocks) / keyed PRF
  │      K_idx / salt 只存在 NPU，不 .cpu() / 不下发
  │
  └─ D2H：仅 8 字节 chunk_hash（索引结果）
  ▼
[CPU] chunk_hash ──► CacheEngineKey ──► StorageManager lookup
  │
  └─ hit: MemoryObj（密文）──► 9.3 load（K_kv 解密）
       miss: NPU forward ──► 9.2 store（K_kv 加密）
```

> 变体：也可由 NPU 输出“加密后的 idx/密文 token 数据”，CPU 再做 SHA-256 聚合；但它仍要求 NPU 参与每个 token chunk，D2H 数据更大，且要避免逐 token ECB 泄漏 / 接口 oracle 问题；不如“NPU 直接返回 8B chunk_hash”干净。若把 `K_idx` 直接下发 CPU，CPU 被读即可离线字典攻击，Layer 3 失效；若必须 host 计算 keyed hash，应至少把 `K_idx` 与 `K_kv` 独立派生，且接受该威胁模型降级。

### 9.5 Store 流水线时序（双缓冲事件与重叠）

```text
time ─────────────────────────────────────────────────────────────────────────────►

store_stream:  ┌ extract 0 ┐┌ AES 0 ┐┌ extract 1 ┐┌ AES 1 ┐┌ extract 2 ┐┌ AES 2 ┐ ...
               │           ││       ││           ││       ││           ││       │
               └───────────┘└───────┘└───────────┘└───────┘└───────────┘└───────┘
                                   │ encrypt_done0      │ encrypt_done1
                                   ▼                    ▼
copy_stream:                       └─ wait ─┌ D2H 0 ┐   └─ wait ─┌ D2H 1 ┐ ...
                                           └───────┘           └───────┘

slot 映射：chunk0=slot0, chunk1=slot1, chunk2=slot0（先 wait copy_done(slot0) 再复用）
结束：copy_stream.synchronize() → store_stream.synchronize() → 返回 → batched_put()
```

合并后的关键并发关系：

```text
┌─ store_stream:  chunk i+1 提取 + AES 加密 ─┐
│                                            │  同时进行
└─ copy_stream :  chunk i 异步 D2H ──────────┘
```

### 9.6 信任边界与密钥/元数据归属

```text
┌──────────────────────────── NPU 侧（必须保留秘密/明文）────────────────────────────┐
│  · K_kv（AES-128 KV 加密密钥，connector._encryption_key）                           │
│  · K_idx / salt（Layer 3 目标 token-hash 密钥）                                     │
│  · 根密钥 / KMS / TEE 密钥（未来远程证明方案）                                       │
│  · paged KV cache 明文、staging 明文、解密后 KV                                     │
│  · AES 内部 key schedule / keystream / counter 状态                                 │
│  · workspace / NPU events / pointer tables（运行时 NPU 内存）                        │
└──────────────────────────────────┬─────────────────────────────────────────────────┘
                                  │  跨边界允许：
                                  │  · 密文 KV chunk（必须）
                                  │  · chunk_hash（必须，索引结果）
                                  │  · CacheEngineKey / Storage metadata（必须）
                                  │  · slot_mapping / shape / dtype / layout（非秘密）
                                  │  · [未来] nonce / key_id / integrity tag（非秘密）
┌──────────────────────────────────▼─────────────────────────────────────────────────┐
│ CPU / Host、磁盘、远程（不可信域）                                                   │
│  · 密文 KV：MemoryObj.tensor（pinned CPU DRAM / disk / remote / P2P / PD）           │
│  · chunk_hash / CacheEngineKey / LRU、refcount、路径、size、fmt 等元数据              │
│  · token_ids / prompt（当前 vLLM 在 CPU，Layer 1 风险）                              │
│  · [当前残留风险] _init_encryption_key 用 numpy 在 CPU 暂存根随机数再转 NPU            │
│  · [禁止出现] K_kv、K_idx/salt、明文 KV、AES 内部密钥流                              │
└────────────────────────────────────────────────────────────────────────────────────┘
```

### 9.7 安全元数据逐项清单

| 元数据 / 密钥 | 作用 | 产生 / 保存位置 | 使用组件 | 必须 NPU？ | 可到 CPU？ | 当前状态 |
|---|---|---|---|---|---|---|
| `K_kv`（16B AES-128） | KV Cache AES-CTR 加/解密 | NPU tensor（`connector._encryption_key`） | `aes_ctr_decrypt_op` / `aclnnAesCtrDecrypt` | **是，绝不能到 CPU** | 否 | 当前 `numpy` 生成后转 NPU；每 connector 随机，多卡未同步 |
| `K_idx` / token hash salt | 计算 `chunk_hash` 的 keyed hash | 纯 NPU 方案在 NPU；当前混合方案（第 10 节）中 `K_idx` 在 CPU，另有独立 `K_token` 在 NPU | TokenDatabase / content_index | 纯 NPU 方案：是；混合方案：`K_token` 是 | 混合方案：`K_idx` 可到 CPU（Layer 3 降级为基于加密 token 的索引） | 混合方案已实现；纯 NPU 方案未实现 |
| `IV / counter` | AES-CTR 防 keystream 复用 | NPU kernel 内部（当前固定 0） | AES 算子 | 应以 NPU 生成/控制为主 | 唯一且非秘密的 nonce 可随密文放 CPU | 当前固定 IV=0，属于已知安全问题 |
| `chunk_hash` | 内容索引 / CacheEngineKey | 由 token hash 派生；当前 CPU 计算 | TokenDatabase、CacheEngineKey、StorageManager | 否（结果必须给 host） | **必须到 CPU** | 默认关闭时仍为无密钥 builtin hash；`ACCLLM_ENCRYPTION=1` 走第 10 节加密 token + HMAC 方案 |
| `CacheEngineKey` 字段 | 缓存寻址：`model_name/world_size/worker_id/chunk_hash/dtype/tags/request_configs` | CPU 内存 / CacheEngineKey | LMCache Lookup / StorageManager / 后端 | 否 | **可以且必须**（索引需要） | 已实现；不含密钥 |
| `token_ids` / prompt | 生成 token hash、请求语义 | vLLM Request（CPU） | Scheduler、Tokenizer、TokenDatabase | 理想 TEE 下不应长期留 CPU | 当前在 CPU；需 H2D 给 NPU hash | Layer 1 未解决 |
| `slot_mapping` / `block_table` | token → paged KV slot 映射 | vLLM/adapter（CPU → NPU tensor） | Connector、`multi_layer_kv_transfer` | 否（CPU 生成，NPU 使用） | 可以 | 已实现 |
| KV cache pointers / shape / dtype / layout / chunk_size | 定位 paged KV 与 chunk 布局 | CPU 元数据 + NPU pointer table | Connector、c_ops、StorageManager | 否（非秘密） | 可以 | 已实现 |
| 明文 KV tensor | 模型计算与加解密输入 | NPU HBM：paged KV / staging | c_ops、AES 算子、Attention | **是，加密模式下绝不 D2H** | 否 | 已实现（plain 调试模式除外） |
| 密文 KV tensor | 卸载/持久化/远程传输的数据 | NPU cipher buffer → CPU pinned / disk / remote | `aclrtMemcpyAsync`、StorageManager、load H2D | 否（密文可离开） | **必须**（离线缓存需要） | 已实现；当前无 MAC/完整性认证 |
| `MemoryObj` metadata（shape/dtype/fmt/size/refcount/path/LRU） | 对象管理与分配 | CPU StorageManager / backend | LocalCPUBackend / Disk / Remote | 否 | 可以 | 已实现 |
| `workspace` / events / staging slot | 异步算子执行与同步 | NPU HBM | C 扩展、Connector | 运行时在 NPU | 非秘密但无需 CPU | 已实现（流水线分支） |
| 未来 `key_id/version`、per-chunk nonce、auth tag | 密钥轮换、防重放、完整性 | NPU 生成/控制端 | 加解密/验证 | 密钥本身 NPU；version/nonce/tag 可公开 | 可以（非秘密元数据） | 未实现 |

### 9.8 归属总结与当前 gap

- **必须留在 NPU**：`K_kv`、`K_idx`/salt、根密钥/TEE key（未来）、明文 KV、解密后的 KV、AES 内部 keystream/counter 状态。
- **必须传给 CPU**：`chunk_hash`（索引结果，不是索引密钥）、`CacheEngineKey`/storage metadata、密文 KV chunk。
- **可以传 CPU 的非秘密运行时元数据**：`slot_mapping`、shape/dtype/layout、KV pointer 表、model/worker/dtype/tags、未来的唯一 nonce/key_id/integrity tag。
- **当前仍在 CPU 但有风险、需要 Layer 1/3 解决**：明文 `token_ids`/prompt；无密钥 `chunk_hash`；`_init_encryption_key` 在 CPU 用 numpy 生成密钥的过渡实现；当前 AES-CTR 无完整性认证且固定 IV。

---

## 10. 内容索引加密（`feat/910b2-encrypted-content-index`）

在 `feat/910b2-pipelined` 基础上新增分支 `feat/910b2-encrypted-content-index`，实现 Layer 3
内容索引保护：`ACCLLM_ENCRYPTION=1` 时自动启用。

- 方案：**NPU 用独立 `K_token` 确定性加密 token_ids 得到密文字节 `C`；CPU 用独立 `K_idx` 对
  `C || prefix_hash || extra_keys` 计算 HMAC-SHA256，取前 8 字节作为 64-bit `chunk_hash`**；
  `K_kv` 仍为 KV Cache AES-CTR 密钥，三把密钥职责分离。
- 兼容：`chunk_hash` 为 64-bit int，`CacheEngineKey`/`chunk_hash_hex` 结构不变；
  `ACCLLM_ENCRYPTION=0` 完全保留原 LMCache builtin hash 路径。
- 密钥配置：`ACCLLM_TOKEN_KEY`/`ACCLLM_TOKEN_KEY_FILE`（16B hex）、
  `ACCLLM_INDEX_KEY`/`ACCLLM_INDEX_KEY_FILE`（32B hex）；未配置时原型随机生成并 warning
  （仅单进程有效；多进程需共享同一组 key）。
- 备注：NPU 侧可提供计算哈希的算子/接口（`TokenHash` / `aclnnTokenHash*`；输入 token/prefix/
  metadata + key/key slot，输出 chunk_hash）作为后续替换后端，当前代码以
  `TokenHashProvider` 占位并在 `content_index.py` 文档中说明。
- 完整方案/接口/测试/性能/限制见 [`910b2-content-index.md`](910b2-content-index.md)。
- 实测：内容索引单测 **6/6**；多 chunk e2e plain 与 encrypted+content index+pipeline 均通过、
  输出 6/6 一致、日志出现 `AccLLM content index enabled ... hash_bits=64`；256-token chunk
  内容索引耗时 **0.411 ms**（NPU token 加密 0.391 ms + CPU HMAC 0.011 ms），4 chunks
  前缀链 **1.642 ms**。
