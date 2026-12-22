# AccLLM 910B2 实现与部署

本文档描述 AccLLM 在 **2×Ascend 910B2** 上的工程实现、环境部署、自定义算子/C 扩展安装、
复现步骤与排障记录。架构方案与数据流见 [`architecture.md`](architecture.md)；
测试命令与性能数据见 [`testing.md`](testing.md)。

---

## 1. 环境（已核验）

| 组件 | 版本 / 位置 |
|---|---|
| NPU | 2× Ascend 910B2（64GB HBM/卡；物理卡号以 `npu-smi` 为准，脚本用逻辑设备号 `--device 0/1`） |
| CANN | 8.5.1 `/usr/local/Ascend/cann-8.5.1` |
| Python | 3.11.14 `/usr/local/python3.11.14/bin/python3` |
| torch / torch_npu | 2.9.0+cpu / 2.9.0 |
| vLLM / vLLM-Ascend | 0.19.1 / 0.19.1rc1（editable，`/vllm-workspace`） |
| LMCache | 0.4.5（pip，`NO_CUDA_EXT`，`--no-deps` 后手动补纯 Python 依赖） |
| LMCache-Ascend | 分支 `dsv4_support_045`，commit `bbcdf0e`（editable，`/workspace/LMCache-Ascend`） |
| 自定义 AES 算子 | `/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr`（ascend910b kernel + `libcust_opapi.so` + 头文件） |
| 算子源码 | `/root/npu_aes_ctr_operator`（AI Core 解密/加密算子、AI CPU、PyTorch C 扩展等） |
| 模型 | `/workspace/models/Qwen2.5-7B-Instruct`（modelscope 下载） |

> 版本选型原因：AccLLM 使用进程内 `LMCacheAscendConnectorV1Dynamic`，只存在于
> LMCache-Ascend 分支 `dsv4_support_045`（与 LMCache 0.4.5 绑定）；`main` 已改为 MP 模式，不兼容。
> dsv4 的 `npu_connectors.py` 为 2815 行，AccLLM overlay 以完整文件覆盖方式维护（基于 `bbcdf0e` 的修改见 patch）。

---

## 2. 仓库目录结构

```text
docs/                                    # 统一文档（本目录）
├── architecture.md                      # 架构/数据流/流水线/内容索引/安全元数据
├── implementation.md                    # 本文档：环境/部署/排障
├── testing.md                           # 测试命令与性能结果
└── reference/lmcache-analysis.md        # 历史 LMCache 源码分析（参考）

impl/910b2/                              # 910B2 全部实现（唯一维护目标）
├── README.md                            # 代码/脚本目录索引
├── lmcache_ascend_overlay/              # 覆盖到 /workspace/LMCache-Ascend/
│   └── lmcache_ascend/
│       ├── __init__.py                  # 新增 _patch_content_index()
│       ├── v1/crypto/{__init__,aes_ctr,content_index}.py
│       └── v1/npu_connector/npu_connectors.py  # 加密+流水线完整文件
├── code/aes_ctr_decrypt_op/             # 910B 本地 C 扩展源码（独立维护）
│   ├── __init__.py
│   ├── aes_ctr_decrypt_kernel.cpp
│   ├── setup.py
│   └── test_aes_ctr_decrypt.py
├── patches/
│   ├── lmcache_ascend_connector_910b.patch      # connector 相对 bbcdf0e 增量 diff
│   └── lmcache_ascend_content_index.patch       # __init__.py 内容索引 patch
├── scripts/                             # 环境/安装/构建/下载/验证/基准脚本
├── tests/                               # 单元测试、端到端与基准脚本
│   ├── test_content_index.py / bench_content_index.py
│   ├── test_aes_ctr_async.py
│   ├── test_pipeline_store.py / bench_pipeline_store.py
│   ├── test_aes_ctr.py                  # crypto 单测
│   ├── accllm-kvmonitor-verify.py       # KV 加密字节差异验证
│   └── accllm-kvmonitor-e2e.py          # vLLM + LMCache 端到端
└── (310P 代码已移出 910B 引用链)

accllm_package/                          # 310P 历史归档（代码保留，不再被 910B 引用/维护）
```

- `impl/910b2` 下的脚本/测试/C 扩展源码**不再引用 `accllm_package/`**；
  统一使用 `impl/910b2/code/aes_ctr_decrypt_op/` 与 `impl/910b2/tests/`。
- `accllm_package/` 仅作为 310P 历史代码归档保留，后续不再开发。

---

## 3. 关键代码修改

### 3.1 Overlay（LMCache-Ascend 侧）

覆盖部署：`cp -r impl/910b2/lmcache_ascend_overlay/lmcache_ascend /workspace/LMCache-Ascend/`

1. **`v1/crypto/aes_ctr.py` / `__init__.py`**
   - 旧同步 `aes_ctr_encrypt(tensor, key)`；
   - 新增异步 `aes_ctr_encrypt_out_async(tensor, key, out, workspace)`、`aes_ctr_workspace_size`、
     `d2h_copy_async(dst_cpu, src_npu)`；
   - 内容索引 API：`hash_token_chunk`、`encrypt_token_ids`、`compute_chunk_hash`、
     `initial_prefix_hash`、`content_index_enabled`。
2. **`v1/crypto/content_index.py`（Layer 3 内容索引）**
   - `K_token`（NPU 16B）/`K_idx`（CPU 32B）独立密钥加载（env/文件，未配置随机 + warning）；
   - `encrypt_token_ids`：token_ids → 小端 uint32 bytes → pad ≥256B/16B 对齐 → NPU AES-CTR 确定性加密 → `C`；
   - `compute_chunk_hash`：规范化消息 + HMAC-SHA256(K_idx) → 前 8B 大端 64-bit int；
   - `initial_prefix_hash`：基于 `K_idx` 的确定性 `NONE_HASH` sentinel；
   - `TokenHashProvider` 占位：备注 NPU `TokenHash` 算子/接口（`aclnnTokenHash*`）后续替换方案。
3. **`v1/npu_connector/npu_connectors.py`（`VLLMPagedMemNPUConnectorV2`）**
   - 加密开关 `ACCLLM_ENCRYPTION`；密钥 `_encryption_key`（`K_kv`，NPU tensor）；
   - Load `to_gpu()`：`slot_mapping_npu` 优先，统一 NPU staging：H2D →（加密时 AES 解密）→ c_ops scatter；
   - Store `from_gpu()`：统一 NPU staging 中转，避免 c_ops 对非 host-registered CPU 内存的指针要求；
   - **Store 流水线**：`_store_copy_stream` + 双缓冲 slots（plain/cipher/workspace/encrypt_done/copy_done），
     `store_stream`（提取+异步 AES）与 `copy_stream`（异步 D2H）重叠；默认 `ACCLLM_PIPELINE=1`，
     `ACCLLM_PIPELINE=0` 回退旧串行；只对加密开启、chunk 数 ≥2、标准 flat 路径生效；
   - 不改 load 路径流水；不套用 310P 专用逻辑（上游继承的 `is_310p()` 兼容分支保留但不作为目标）。
4. **`lmcache_ascend/__init__.py`（overlay）**
   - 新增 `_patch_content_index()`：`ACCLLM_ENCRYPTION=1` 时替换
     `lmcache.v1.token_database.TokenDatabase._hash_tokens` 与
     `ChunkedTokenDatabase._get_init_hash`；`=0` 不 patch，保持原 builtin hash；
   - 保留 Ascend 原有 `_patch_hash_token()`（Segment process_tokens 空 chunk 处理）。

### 3.2 C 扩展（`impl/910b2/code/aes_ctr_decrypt_op/`）

在原有同步 `decrypt` 基础上新增：

| 接口 | 说明 |
|---|---|
| `torch.ops.aes_ctr.decrypt(cyphertext, key) -> Tensor` | 同步接口（保留兼容），launch 后释放 executor |
| `torch.ops.aes_ctr.decrypt_out_async(cyphertext, key, out, workspace)` | 当前 NPU stream 异步 AES-CTR，输出到 out，不做 host 同步 |
| `torch.ops.aes_ctr.workspace_size(cyphertext, key, out) -> int` | 查询 aclnn workspace 大小（当前为 0） |
| `torch.ops.aes_ctr.memcpy_d2h_async(dst_cpu, src_npu)` | 当前 NPU stream `aclrtMemcpyAsync(D2H)` 到已注册 host 内存 |

`__init__.py` 导出 `npu_aes_ctr_decrypt`、`npu_aes_ctr_decrypt_out_async`、
`npu_aes_ctr_workspace_size`、`npu_memcpy_d2h_async`。

### 3.3 补丁文件

- `impl/910b2/patches/lmcache_ascend_connector_910b.patch`：
  `npu_connectors.py` 相对 dsv4 `bbcdf0e` 的增量 diff（含加密+流水线）；
- `impl/910b2/patches/lmcache_ascend_content_index.patch`：
  `lmcache_ascend/__init__.py` 相对 `bbcdf0e` 的增量 diff（`_patch_content_index`）。

---

## 4. 自定义算子与 C 扩展安装

### 4.1 Ascend C AES-CTR 算子（本机已部署）

- 算子源码：`/root/npu_aes_ctr_operator`（`aes_ctr_decrypt/`、`aes_ctr_encrypt/` 等）；
- 本机已部署到 CANN 自定义 vendor：
  `/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/`
  - `op_api/include/aclnn_aes_ctr_decrypt.h`
  - `op_api/lib/libcust_opapi.so`
  - `op_impl/ai_core/tbe/kernel/ascend910b/aes_ctr_decrypt/*.o` + config json
- 若需重编/重装（在 910B 上）：

```bash
source /usr/local/Ascend/cann-8.5.1/set_env.sh
cd /root/npu_aes_ctr_operator/aes_ctr_decrypt/AesCtrDecrypt
bash build.sh
cd build_out
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib:$LD_LIBRARY_PATH
./custom_opp_openEuler_aarch64.run
```

> 该 `.run` 安装包将 kernel/op_api 部署到 CANN `custom_aes_ctr` vendor；本机已安装并通过验证，日常无需重编。

### 4.2 编译 C 扩展并修复 SONAME 冲突

```bash
bash impl/910b2/scripts/build_c_extension.sh
```

脚本流程：
1. 将 `impl/910b2/code/aes_ctr_decrypt_op` 复制到 `/workspace/kvcache-dev/`；
2. `$PY setup.py build_ext --build-lib=.` 生成 `_C.cpython-311-aarch64-linux-gnu.so`；
3. **SONAME 修复**：`custom_aes_ctr` 与 vllm-ascend 的 `op_api/lib/libcust_opapi.so` 同名，
   vLLM EngineCore 中会抢占导致 `aclnnAesCtrDecrypt` 符号缺失；脚本复制为
   `lib/libcust_aes_opapi.so` 并 `patchelf --set-soname`，对 `_C*.so` 做
   `patchelf --replace-needed libcust_opapi.so libcust_aes_opapi.so` 与
   `--set-rpath '$ORIGIN/lib:.../torch_npu/lib'`；
4. `readelf -d` 确认 NEEDED/RUNPATH 正确。

### 4.3 依赖安装与模型下载

```bash
bash impl/910b2/scripts/install_stack.sh   # LMCache 0.4.5 + LMCache-Ascend dsv4 (USE_HIXL=0)
bash impl/910b2/scripts/download_model.sh  # modelscope 下载 Qwen2.5-7B-Instruct
```

`install_stack.sh` 要点：
- `NO_CUDA_EXT=1` + `--no-deps` 安装 `lmcache==0.4.5`（跳过 CUDA 专用依赖），再补
  `aiofile nvtx redis sortedcontainers prometheus_client==0.24.1`；
- clone LMCache-Ascend `dsv4_support_045`，checkout `bbcdf0e`，`USE_HIXL=0 pip install -e .`；
- CANN 8.5 HIXL 缺 `prof_common.h` 且本地 CPU 后端不需要 HIXL；`USE_HIXL=0` 时 setup.py 会找
  `/usr/local/Ascend/set_env.sh`，脚本会创建软链；
- 确保 `python3.11` 在 PATH 首位再编译，避免 `c_ops` 编成 cpython-310。

### 4.4 运行环境

```bash
source impl/910b2/scripts/env.sh
```

`env.sh` 配置：
- CANN `set_env.sh`、ATB `set_env.sh`、vllm-ascend `_cann_ops_custom/.../set_env.bash`；
- PATH 加入 `cann/aarch64-linux/bin`（`bishengir-compile`）与 `cann/aarch64-linux/ccec_compiler/bin`
  （`bisheng`，Triton 需要）；
- `LD_LIBRARY_PATH` 加入 torch/torch_npu lib、driver lib、`custom_aes_ctr/op_api/lib`；
- 默认 `PYTHONHASHSEED=0`、`ACCLLM_ENCRYPTION=0`、`ASCEND_RT_VISIBLE_DEVICES=0`。
- 关键开关：`ACCLLM_ENCRYPTION=1` 同时开启 KV 加密、store 流水线与内容索引；
  `ACCLLM_PIPELINE=0` 可回退旧串行 store；`ACCLLM_TOKEN_KEY(_FILE)`、`ACCLLM_INDEX_KEY(_FILE)`
  配置内容索引密钥（多进程需共享）。

---

## 5. 复现步骤

```bash
# 1) 环境
source impl/910b2/scripts/env.sh

# 2) 安装依赖（如尚未安装）+ 下载模型
bash impl/910b2/scripts/install_stack.sh
bash impl/910b2/scripts/download_model.sh

# 3) 编译 C 扩展（含 SONAME 修复）+ 部署 LMCache-Ascend overlay
bash impl/910b2/scripts/build_c_extension.sh
cp -r impl/910b2/lmcache_ascend_overlay/lmcache_ascend /workspace/LMCache-Ascend/

# 4) 验证（单测/回归/e2e/性能）
bash impl/910b2/scripts/run_verify.sh
bash impl/910b2/scripts/run_pipeline_tests.sh
bash impl/910b2/scripts/run_content_index_tests.sh
DEVICE=0 MAX_TOKENS=24 bash impl/910b2/scripts/run_content_index_e2e.sh
bash impl/910b2/scripts/run_pipeline_bench.sh
bash impl/910b2/scripts/run_content_index_bench.sh
```

完整测试命令与结果见 [`testing.md`](testing.md)。

---

## 6. 排障记录（症状 → 原因 → 修复）

### A. 环境/框架初始化

1. `ModuleNotFoundError: No module named 'torch'`
   - 原因：用了系统 python3（3.10）；修复：使用 `/usr/local/python3.11.14/bin/python3`（脚本 `$PY`）。
2. `ImportError: libhccl.so: cannot open shared object file`
   - 原因：未 source CANN；修复：`source /usr/local/Ascend/cann-8.5.1/set_env.sh`。
3. `_register_atb_extensions() → OSError ... Could not load this library`
   - 原因：未加载 ATB(`libatb.so`)；修复：`source /usr/local/Ascend/nnal/atb/set_env.sh`。
4. `aclnnAddRmsNormBias ... not in libopapi.so, or libopapi.so not found`
   - 原因：vllm-ascend 自定义算子未进 `ASCEND_CUSTOM_OPP_PATH`/`LD_LIBRARY_PATH`；
     修复：`source /vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/vllm-ascend/bin/set_env.bash`。

### B. Triton（vllm-ascend 0.19 block_table 计算 slot_mapping）

5. `Triton is installed but 0 active driver(s)` / `ccec` No such file
   - 原因：`bisheng` 不在 PATH；修复：PATH 加 `cann-8.5.1/aarch64-linux/ccec_compiler/bin`。
6. `TypeError: 'function' object is not subscriptable`
   - 原因：Triton 不可用导致 `@triton.jit` 内核退化；修复同 5。
7. `MLIRCompilationError ... No such file or directory: 'npuc'`
   - 原因：`bishengir-compile` 不在 PATH；修复：PATH 加 `cann-8.5.1/aarch64-linux/bin`。
8. `ImportError: libtorch_npu.so / libtorch_python.so`
   - 原因：Triton 生成的 `npu_utils.so` 找不到运行库；修复：`LD_LIBRARY_PATH` 加 torch/torch_npu lib。

### C. 依赖安装/编译

9. LMCache 安装报 `OSError: CUDA_HOME environment variable is not set`
   - 原因：pip 触发 CUDA 扩展编译；修复：`NO_CUDA_EXT=1` + `--no-deps`。
10. LMCache-Ascend 编译 `Failed to build c_ops.so`（`prof_common.h: No such file`）
    - 原因：CANN 8.5 HIXL submodule include 缺失；修复：`USE_HIXL=0`。
11. `ValueError: The file '/usr/local/Ascend/cann-8.5.1/../set_env.sh' is not found`
    - 原因：`USE_HIXL=0` 时 setup.py 按旧布局查找；修复：软链 `/usr/local/Ascend/set_env.sh`。
12. `can't copy '.../c_ops.cpython-311...so': doesn't exist`（实际编出 cpython-310）
    - 原因：`find_package(Python3)` 找到系统 3.10；修复：确保 python3.11 在 PATH 首位后重编。

### D. 运行期（vLLM + LMCache-Ascend）

13. `Free memory on device (...) less than desired GPU memory utilization (0.9)`
    - 原因：显存被其他进程占用；修复：等待/停止占用进程或换空闲卡。
14. EngineCore `OSError: Could not load ... /workspace/kvcache-dev/aes_ctr_decrypt_op/_C...so`
    - 原因：`libcust_opapi.so` SONAME 与 vllm-ascend 冲突，AES 符号缺失；
      修复：`build_c_extension.sh` 复制改名为 `libcust_aes_opapi.so` + patchelf（见 4.2）。
15. `RuntimeError: Unable to retrieve device ptr, is this a host registered pointer ?`
    - 原因：c_ops 对普通 CPU 内存要求 host-registered；本机 LMCache 后端回退到普通内存；
      修复：统一经 NPU staging 中转（H2D/密文处理/D2H），c_ops 只接触 NPU 指针。
16. 同一错误的另一诱因：`to_gpu()` 直接使用 CPU 版 `slot_mapping`
    - 修复：优先 `slot_mapping_npu`，否则搬到 `kvcaches_device`。

### E. 自定义 AES 算子

17. `vector core exception`（aivec retCode 0x31，blockDim=1）
    - 场景：仅 `impl/910b2/code/aes_ctr_decrypt_op/test_aes_ctr_decrypt.py` 使用极小 2D 输入 + 2D key；
    - 原因：极小数据 tiling 只起 1 AI Core（blockDim=1 内核缺陷）或 key 维度假设；
    - 现状：真实 KV 形态（大 tensor + 1D key `[16]`）正常；该脚本不代表真实路径。

### F. 设备编号

- 物理卡号以 `npu-smi info` 为准；脚本使用逻辑设备号 `--device 0/1`
  （`ASCEND_RT_VISIBLE_DEVICES`），不要直接按物理编号传。

### G. 流水线与内容索引开发问题

18. `torch.equal` 对密文 fp16 误报不等
    - 原因：密文字节按 fp16 解释可能出现 NaN，`torch.equal` NaN 比较返回 False；
      修复：密文比较统一 `.view(torch.uint8)` 字节比较。
19. 单测构造 Connector 报 `Tried to instantiate dummy base class Stream`
    - 原因：父类使用 `torch.cuda.Stream()`，vLLM-Ascend 运行时才 patch 为 `torch.npu.Stream`；
      修复：单测/基准脚本显式 `torch.cuda.Stream = torch.npu.Stream`。
20. standalone 脚本 `torch.tensor(..., device="npu")` 报 ACL 错 507057
    - 原因：未初始化默认 NPU 设备；修复：脚本开头 `torch.npu.set_device(...)`。
21. 合成 kvcaches `num_layers=2` 触发误判
    - 原因：`KVCacheFormat.detect` 对长度为 2 且元素为 5D tensor 的 list 按 SGLang
      `SEPARATE_KV` 处理；修复：单测用 `num_layers=4` merged KV 格式。
22. 基准脚本 1 chunk 预热未初始化 pipeline slots
    - 原因：`len<2` 走旧路径；修复：阶段测量直接初始化 pointers/key/slots。
23. `workspace_size` 返回 0
    - 原因：当前算子无需 workspace；实现仍支持 `ws_size>0`（分配 `max(1, ws_size)` uint8 tensor）。
24. `env.sh` 默认 `ACCLLM_ENCRYPTION=0`
    - 测试/基准脚本在 import 前显式设置 `ACCLLM_ENCRYPTION=1`，避免 `setdefault` 不生效。
25. 多 chunk e2e 显存不足
    - 原因：同机 PD 分离服务占用显存；修复：等待/换空闲卡后重跑。
26. 内容索引跨进程 hash 不一致
    - 原因：未配置相同 `K_token`/`K_idx` 或关闭加密时依赖 `PYTHONHASHSEED`；
      修复：多进程配置相同密钥；`ACCLLM_ENCRYPTION=1` 时内容索引 sentinel 不依赖 `PYTHONHASHSEED`。
27. 内容加密输入过小触发 AES 算子约束
    - 原因：现有 AES-CTR 算子要求 ≥256B；修复：`content_index` 确定性 pad 到 ≥256B 且 16B 对齐，
      并记录原始 token 数量参与 HMAC。

---

## 7. 相关文档

- 架构/流水线/内容索引方案：[`architecture.md`](architecture.md)
- 测试与性能结果：[`testing.md`](testing.md)
- LMCache 流程分析（历史参考）：[`reference/lmcache-analysis.md`](reference/lmcache-analysis.md)
