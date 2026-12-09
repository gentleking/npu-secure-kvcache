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

## 4. 环境关键坑（本机特有，均已解决）

- **Triton**：vllm-ascend 的 `block_table` 用 Triton `_compute_slot_mapping_kernel`。需：
  - PATH 加 `cann-8.5.1/aarch64-linux/ccec_compiler/bin`（`bisheng -print-targets` 含 `hiipu64`）
  - PATH 加 `cann-8.5.1/aarch64-linux/bin`（`bishengir-compile`，否则报 `No such file 'npuc'`）
  - LD_LIBRARY_PATH 加 `site-packages/torch/lib` 与 `torch_npu/lib`（否则 triton 编译 `npu_utils.so` 缺 `libtorch_npu/libtorch_python`）
- **ATB**：必须 `source /usr/local/Ascend/nnal/atb/set_env.sh`，否则 `_register_atb_extensions` 失败。
- **vllm-ascend 自定义算子**：必须 `source .../_cann_ops_custom/vendors/vllm-ascend/bin/set_env.bash`
  （提供 `aclnnAddRmsNormBias` 等）。
- **SONAME 冲突**：`custom_aes_ctr` 与 vllm-ascend 的 `op_api/lib/libcust_opapi.so` 同名，EngineCore 里互相抢占
  → AES `.so` 缺符号。修复：复制为 `libcust_aes_opapi.so` 并 `patchelf --set-soname`，再
  `patchelf --replace-needed` + `--set-rpath '$ORIGIN/lib:…torch_npu/lib'` 到 `_C*.so`。
- **LMCache 0.4.5 安装**：`NO_CUDA_EXT=1` + `--no-deps`（其依赖含 `cufile-python/cupy-cuda13x/nixl-cu13` CUDA 包）。
- **LMCache-Ascend 编译**：CANN 8.5 默认走 HIXL，但 HIXL 缺 `prof_common.h` → `USE_HIXL=0`（本地 CPU 后端不需要 HIXL）；
  并因 `_get_ascend_env_path` 旧路径逻辑，需要 `/usr/local/Ascend/set_env.sh` 软链。
  另外必须保证 `python3.11` 在 PATH 首位，否则 cmake 用系统 3.10 编出 `cpython-310` 的 `.so`。
- **物理卡**：实际是 NPU 1/5，脚本用逻辑 `--device 0`（`ASCEND_RT_VISIBLE_DEVICES`）。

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

- 算子冒烟：真实 KV 形态 `(16384,)` 与 `(2,28,256,256)` 加解密往返正确，字节差异 99.6%
  （注：极小 2D 输入 + 2D key 会触发 blockDim=1 的内核异常；crypto 走 1D key + 大 chunk，正常）
- `test_aes_ctr.py`：**4/4 passed**
- `accllm-kvmonitor-verify.py`：解密一致，字节差异 **99.6%**
- `accllm-kvmonitor-e2e.py`（Qwen2.5-7B-Instruct）：
  - plain：Round1 1.94s → Round2 1.56s（-19.7%），Test completed
  - encrypted：Round1 2.07s → Round2 1.76s（-15.1%），Test completed，日志出现 `AES-128 key generated on NPU`
  - 两模式生成文本 **完全一致**（加密对推理透明）

## 7. 已知限制

- 加密分支目前只处理标准 `KV_2LTD` flat 单组路径（Qwen2.5 适用）；DSA/mixed multi-plane 路径未加密。
- 统一 staging 中转对 plain 模式有额外一次 H2D/D2H 拷贝（正确性优先）。
- 未跑 `accllm-benchmark.py`（其硬编码的 0.6B/1.5B/7B 模型路径本机不存在）；可用 e2e 的 Round1/Round2 延迟做初步对比。
