# AGENTS.md

AccLLM：Ascend NPU 上 KV Cache 加密卸载。`accllm_package/` 是需**覆盖到外部仓库**的源码包，不是独立可运行工程。

## 仓库性质
- 这是 git 仓库（`main` → `git@github.com:gentleking/npu-secure-kvcache.git`），但无构建/CI/lint/测试框架。
- **910B2 上的完整实现与复现脚本在 `impl/910b2/`**（基础分支 `feat/910b2-aesctr-aicore`）；先读 `impl/910b2/docs/910b2-implementation.md`。
- **Store 加密流水线在分支 `feat/910b2-pipelined`**：默认 `ACCLLM_PIPELINE=1`（`=0` 回退旧串行路径），设计/机制/性能对比见 `impl/910b2/docs/910b2-pipeline.md`。
- **内容索引加密在分支 `feat/910b2-encrypted-content-index`**：随 `ACCLLM_ENCRYPTION=1` 开启；NPU 独立 `K_token` 加密 token_ids + CPU 独立 `K_idx` HMAC-SHA256 计算 64-bit `chunk_hash`；密钥 `ACCLLM_TOKEN_KEY(_FILE)`、`ACCLLM_INDEX_KEY(_FILE)`，详见 `impl/910b2/docs/910b2-content-index.md`。
- `accllm_package/code/` 按目标仓库路径拆分，须部署到外部仓库才能跑：
  - `code/lmcache_ascend/` → LMCache-Ascend；`code/vllm_ascend/` → vLLM-Ascend
  - `code/lmcache/` → 已装的 `lmcache` pip 包；`code/aes_ctr_decrypt_op/` → C extension 工程
- 发行包 `accllm_package_310p_to_910b.tar.gz` 被 `.gitignore` 忽略，以 `accllm_package/` 为准。
- 审查"改了哪些"看 `code/patches/*.diff`；代码与 docs 冲突以 `code/` 为准（`crypto/__init__.py` docstring 已过时，实际是自定义 NPU 算子）。

## 本机环境（已核验）
- **2× Ascend 910B2**，CANN 8.5.1；`npu-smi` 需 `LD_LIBRARY_PATH` 指向 `/usr/local/Ascend/driver/lib64/{common,driver}`。
- Python 3.11.14：`/usr/local/python3.11.14/bin/python3`；torch 2.9.0+cpu、torch_npu 2.9.0。**import torch_npu 前必须 `source /usr/local/Ascend/cann-8.5.1/set_env.sh`**，否则 `libhccl.so`/`libascend_hal.so` 报错。
- vLLM 0.19.1 + vLLM-Ascend 0.19.1rc1，均 editable，源码 `/vllm-workspace/{vllm,vllm-ascend}`。
- 自定义 AES 算子**已编译部署**（910b kernel + `libcust_opapi.so` + `aclnn_aes_ctr_decrypt.h`，位于 `opp/vendors/custom_aes_ctr/`）；算子源码 `/root/operator/npu_aes_ctr_operator`。**本机无需重编算子**。
- 本机已按 `impl/910b2` 安装并跑通：`lmcache` 0.4.5、LMCache-Ascend(dsv4)、C 扩展、Qwen2.5-7B。**跑 vLLM 前还需** `source nnal/atb/set_env.sh`、`source vllm-ascend/_cann_ops_custom/vendors/vllm-ascend/bin/set_env.bash`，并把 `cann/aarch64-linux/bin`、`cann/aarch64-linux/ccec_compiler/bin` 加入 PATH（Triton 需要，详见 `impl/910b2/docs`）。

## 版本选型（别克隆错分支）
- AccLLM 用进程内 `LMCacheAscendConnectorV1Dynamic`，只存在于 LMCache-Ascend 分支 **`dsv4_support_045`**。
- `main` 已改成 MP 模式（`LMCacheMPConnector`），**不兼容** AccLLM 的 in-process connector。
- 官方配对：`dsv4_support_045` ↔ **LMCache 0.4.5** ↔ vLLM ≥0.14（本机 0.19.1 满足）；回退 lmcache 0.4.4。
- dsv4 的 `npu_connectors.py` 是 2815 行（AccLLM 补丁基于 1989 行旧文件）→ **移植加密逻辑，禁止整文件覆盖**。
- lmcache 0.4.5 依赖含 `cufile-python`/`cupy-cuda13x`/`nixl-cu13`（CUDA 专用，NPU 装不上）→ 用 `--no-deps` 装本体再手动补纯 Python 依赖。

## 部署路径（与硬编码匹配）
`crypto/aes_ctr.py` 和 `code/tests/*.py` 硬编码 `/workspace/LMCache-Ascend`、`/workspace/kvcache-dev/aes_ctr_decrypt_op`、`custom_aes_ctr/op_api/lib`。把代码部署到这些路径即可直接运行；否则先改路径。

## 310P vs 910B
- `is_310p()` 决定走向：910B 返回 False → 走通用 `from_gpu()/to_gpu()`，**不用** `*_310p` 方法及其 stream/slot_mapping 修复。
- 910B 只用通用 `multi_layer_kv_transfer`，加密内建生效；**只改通用 `to_gpu/from_gpu`**。
- `vllm_ascend/_310p/model_runner_310p.py` 补丁**仅 310P 适用**，910B 不用。

## 关键开关（易错）
- `ACCLLM_ENCRYPTION=1` 开加密，import 时读一次，改后必须重启进程。
- `PYTHONHASHSEED=0` 必须在 import 任何模块前设置，否则多进程 hash 不一致、缓存永不命中。
- 端到端必须 `enable_prefix_caching=False`，否则前缀缓存截走请求、加密 store/load 不触发。
- 算子要求数据 ≥128 个 float16 元素（256B / 2 tiles），更小 chunk 失败。

## 构建与验证
- 环境前置：`source /usr/local/Ascend/cann-8.5.1/set_env.sh` 并 `export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib:$LD_LIBRARY_PATH`。
- 编译 C extension（在 `/workspace/kvcache-dev/aes_ctr_decrypt_op`）：
  ```
  python setup.py build_ext --build-lib=.
  cp aes_ctr_decrypt_op/_C.cpython-311-aarch64-linux-gnu.so .
  ```
- 验证顺序：`test_aes_ctr_decrypt.py`（算子）→ `test_aes_ctr.py`（crypto 4/4）→ `accllm-kvmonitor-verify.py`（字节差异>10%）→ `accllm-kvmonitor-e2e.py`（plain 与 `ACCLLM_ENCRYPTION=1`）→ `accllm-benchmark.py`。

## 已知问题
- 脚本用逻辑设备号 `--device 0/1`（`ASCEND_RT_VISIBLE_DEVICES`）；物理卡是 NPU 1/5。
- `from_gpu_310p()` 非加密分支可能间歇 `Unable to retrieve device ptr ... host registered pointer`（仅 310P，LMCache 会跳过该次 store）。
- `torch.npu.randint` 在 torch_npu 2.9.0 不存在，密钥用 `np.random.randint` 生成后转 NPU tensor。
