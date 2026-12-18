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
