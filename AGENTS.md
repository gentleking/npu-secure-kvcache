# AGENTS.md

面向 AccLLM（Ascend NPU 上 KV Cache 加密卸载）310P→910B 的**迁移代码包**，不是可独立运行的仓库。

## 仓库性质（先看这里，否则会走错）
- 无 git、无构建/CI/lint/测试框架。`accllm_package/code/` 是按**目标仓库路径**拆分的源码覆盖包，需部署到别处才能运行。
- 目录 → 目标位置：
  - `code/lmcache_ascend/` → LMCache-Ascend 仓库
  - `code/vllm_ascend/` → vLLM-Ascend 仓库
  - `code/lmcache/` → 已安装的 `lmcache` pip 包（site-packages）
  - `code/aes_ctr_decrypt_op/` → 独立 C extension 工程
- 根目录 `accllm_package_310p_to_910b.tar.gz` 是发行包；以解压出的 `accllm_package/` 为准。
- 审查"改了哪些"看 `code/patches/*.diff`；代码与 docs 冲突时**以 `code/` 为准**（`crypto/__init__.py` docstring 已过时，实际是自定义 NPU 算子而非 v1 cryptography）。

## 移植前必须改的硬编码路径
- `crypto/aes_ctr.py` 和 `code/tests/*.py` 硬编码了源机器路径，移植时需替换：
  - `/workspace/LMCache-Ascend`、`/workspace/kvcache-dev/aes_ctr_decrypt_op`
  - `/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib`
  - `/usr/local/python3.11.14/...`

## Ascend C 算子缺失（最大的坑）
- 本包**不含** Ascend C 算子工程（原在 `/workspace/ascend-op-dev/aes_ctr_decrypt/`）。
- C extension 依赖 `aclnnAesCtrDecrypt.h` 和 `libcust_opapi.so`，需另行获取原工程在目标机重编译（910B 上把 `ASCEND_COMPUTE_UNIT` 改为 `ascend910b`）。
- 拿不到算子时唯一回退：CPU 侧 `pycryptodome` 解密（明文会暴露在 CPU 内存）。

## 310P vs 910B（不要照搬 310P 改动）
- `is_310p()` 决定代码走向：910B 返回 False → 走通用 `from_gpu()/to_gpu()`，**不使用** `*_310p` 方法及其 stream/slot_mapping 修复。
- 910B 内核用 `multi_layer_kv_transfer`（非 `_310p` 变体），加密逻辑已内建，自动生效。
- `vllm_ascend/_310p/model_runner_310p.py` 的改动**仅适用 310P**，910B 用的是 `model_runner.py`，此补丁不适用。

## 关键开关与前置条件（易错）
- `ACCLLM_ENCRYPTION=1` 开启加密；在模块 **import 时读取一次**，改动后必须重启进程。
- `PYTHONHASHSEED=0` 必须在 import 任何模块前设置，否则 vLLM 多进程下 hash 不一致导致缓存永不命中。
- 端到端必须 `enable_prefix_caching=False`，否则 vLLM 前缀缓存会截走请求，LMCache 的加密 store/load 路径根本不会触发。
- 自定义算子要求数据 ≥ 128 个 float16 元素（256B / 2 tiles），更小的 chunk 会失败。

## 构建与验证
- 依赖：Python 3.11.14、torch 2.9.0+cpu、torch_npu 2.9.0.post1、CANN 8.5.1。
- 编译 C extension：
  ```
  source /usr/local/Ascend/cann-8.5.1/set_env.sh
  export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib:$LD_LIBRARY_PATH
  python setup.py build_ext --build-lib=.
  cp aes_ctr_decrypt_op/_C.cpython-311-aarch64-linux-gnu.so .
  ```
- 验证顺序（逐级看 `code/tests/`）：`test_aes_ctr_decrypt.py`（算子）→ `test_aes_ctr.py`（crypto，应 4/4）→ `accllm-kvmonitor-verify.py`（字节差异>10%）→ `accllm-kvmonitor-e2e.py`（plain 与 `ACCLLM_ENCRYPTION=1` 两种）→ `accllm-benchmark.py`。
- **当前工作区无 torch/torch_npu/NPU**，以上命令只能在 Ascend 目标机上运行。

## 已知问题
- `from_gpu_310p()` 非加密分支可能间歇报 `Unable to retrieve device ptr ... host registered pointer`；LMCache 会跳过该次 store，不影响推理。
- `torch.npu.randint` 在 torch_npu 2.9.0 不存在，密钥用 `np.random.randint` 生成后转 NPU tensor。
