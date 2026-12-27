# AGENTS.md

AccLLM：Ascend 910B2 上 KV Cache 加密卸载（含 Store 加密流水线与加密 token 内容索引）。
**当前只维护 910B2 实现**；`accllm_package/` 为 310P 历史归档代码，不再开发，910B 代码/脚本不得引用。

## 仓库性质与文档
- git 仓库：`git@github.com:gentleking/npu-secure-kvcache.git`；当前开发分支 `archi/acllm-910b2-archi`；无 CI/lint/测试框架。
- 文档统一在 `docs/`：
  - [`docs/architecture.md`](docs/architecture.md)：架构/数据流/流水线/内容索引/安全元数据/限制
  - [`docs/implementation.md`](docs/implementation.md)：环境/部署/算子安装/排障
  - [`docs/testing.md`](docs/testing.md)：测试/性能结果
  - [`docs/ai_core_scheduling.md`](docs/ai_core_scheduling.md)：AI-Core 调度/加解密干扰/优化实测与创新点
  - [`docs/reference/lmcache-analysis.md`](docs/reference/lmcache-analysis.md)：LMCache 流程参考
- 910B 代码全部在 `impl/910b2/`：
  - `lmcache_ascend_overlay/` → 覆盖到 `/workspace/LMCache-Ascend/`
  - `code/aes_ctr_decrypt_op/` → C 扩展源码（独立维护，不引用 `accllm_package`）
  - `patches/` → 相对 LMCache-Ascend `dsv4_support_045`(bbcdf0e) 的增量 diff
  - `scripts/` / `tests/` / `benchmarks/` → 安装、部署、验证、基准、AI-Core 调度/干扰实验
- `aclllm_package/` 仅保留 310P 历史代码归档（见其 README），不再新增/修改功能。

## 本机环境（已核验）
- **2× Ascend 910B2**（物理卡号以 `npu-smi info` 为准；脚本用逻辑设备号 `--device 0/1` 即 `ASCEND_RT_VISIBLE_DEVICES`）。
- CANN 8.5.1；`npu-smi` 需 `LD_LIBRARY_PATH` 指向 `/usr/local/Ascend/driver/lib64/{common,driver}`。
- Python 3.11.14：`/usr/local/python3.11.14/bin/python3`；torch 2.9.0+cpu、torch_npu 2.9.0。
- import torch_npu 前必须 `source /usr/local/Ascend/cann-8.5.1/set_env.sh`，否则 `libhccl.so`/`libascend_hal.so` 报错。
- vLLM 0.19.1 + vLLM-Ascend 0.19.1rc1（editable，`/vllm-workspace/{vllm,vllm-ascend}`）。
- 自定义 AES 算子已编译部署：`/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/`
  （ascend910b kernel + `libcust_opapi.so` + `aclnn_aes_ctr_decrypt.h`）；算子源码 `/root/npu_aes_ctr_operator`。
  本机无需重编算子；C 扩展由 `impl/910b2/scripts/build_c_extension.sh` 编译并修复 SONAME 冲突。
- 本机已安装并跑通：`lmcache` 0.4.5、LMCache-Ascend（dsv4，`/workspace/LMCache-Ascend`）、
  C 扩展（`/workspace/kvcache-dev/aes_ctr_decrypt_op`）、Qwen2.5-7B（`/workspace/models/Qwen2.5-7B-Instruct`）。
- 跑 vLLM 前需 `source impl/910b2/scripts/env.sh`（内含 CANN/ATB/vllm-ascend 自定义算子 set_env、
  PATH 加 `cann/aarch64-linux/bin` 与 `cann/aarch64-linux/ccec_compiler/bin`、LD_LIBRARY_PATH 等）。

## 版本选型
- AccLLM 使用进程内 `LMCacheAscendConnectorV1Dynamic`，只存在于 LMCache-Ascend 分支
  **`dsv4_support_045`**（commit `bbcdf0e`，配合 LMCache 0.4.5 ↔ vLLM ≥0.14）。
- `main` 已改为 MP 模式（`LMCacheMPConnector`），不兼容。
- dsv4 的 `npu_connectors.py` 是 2815 行；910B 使用 `impl/910b2/lmcache_ascend_overlay/` 完整文件覆盖，
  修改后同步更新 `impl/910b2/patches/lmcache_ascend_connector_910b.patch`。
- `lmcache` 依赖含 CUDA 专用包（`cufile-python`/`cupy-cuda13x`/`nixl-cu13`）→
  `NO_CUDA_EXT=1 --no-deps` 安装再补纯 Python 依赖。

## 当前功能与关键开关
- `ACCLLM_ENCRYPTION=1`：同时开启 KV 加密（Layer 2）+ Store 流水线 + 内容索引（Layer 3 混合方案）；
  在 import 时读取，修改后必须重启进程。
- `ACCLLM_PIPELINE=1`（默认）/`=0`：Store 双缓冲流水线开关；`ACCLLM_PIPELINE_DEPTH=2`。
  仅对加密开启、chunk 数 ≥2、标准 flat 单组 `KV_2LTD`/`KV_MLA_FMT` 生效；单 chunk/其他格式回退旧路径。
- `ACCLLM_AES_MAX_BLOCKS`（默认未设置=48）：自定义 AES 算子 host tiling 限制 AIV blockDim 预算
  （需已安装带该补丁的 custom_aes_ctr；当前源 `/root/npu_aes_ctr_operator` 提交 `324979e`，
  主仓库补丁 `impl/910b2/patches/aes_ctr_blockdim_cap.patch`）；受 Nnopbase shape-keyed tiling cache 限制，
  运行时修改进程 env 仅对首次 shape 生效，需按进程启动设置。
- `ACCLLM_STORE_STREAM_PRIORITY` / `ACCLLM_LOAD_STREAM_PRIORITY` / `ACCLLM_COPY_STREAM_PRIORITY`
  （默认 0）：connector 可选 NPU stream priority（本机实测对 AIV 争抢无明显收益，保留接口）。
- `LMCACHE_STORE_ASYNC=1`（LMCache-Ascend 配置）：后台 store 路径；已用 `aes_ctr.py` `_AES_OP_LOCK`
  修复后台/前台并发调用 ACLNN AES segfault；异步实验建议 `LMCACHE_MAX_LOCAL_CPU_SIZE>=20`。
- `ACCLLM_TOKEN_KEY` / `ACCLLM_TOKEN_KEY_FILE`：`K_token`（16B hex，内容索引 token 加密，NPU 侧）；
- `ACCLLM_INDEX_KEY` / `ACCLLM_INDEX_KEY_FILE`：`K_idx`（32B hex，CPU HMAC 内容索引）；
  `K_token`/`K_idx`/`K_kv` 独立；多 worker/多卡/远程缓存需共享同一组 keys 否则缓存 miss；
  未配置时进程内随机生成并 warning（仅单进程测试有效）。
- `ACCLLM_ENCRYPTION=0` 时保持原 LMCache builtin hash 路径，`PYTHONHASHSEED=0` 需在 import 前设置；
  开启内容索引时 `NONE_HASH` 由 `K_idx` 确定性派生，不依赖 `PYTHONHASHSEED`。
- 端到端必须 `enable_prefix_caching=False`，否则 vLLM 前缀缓存截走请求、无 LMCache store/load。
- 自定义 AES 算子要求输入 ≥256B（128 fp16 元素）；内容索引 token 加密已做确定性 pad。

## 构建与验证
```bash
source impl/910b2/scripts/env.sh
bash impl/910b2/scripts/build_c_extension.sh
cp -r impl/910b2/lmcache_ascend_overlay/lmcache_ascend /workspace/LMCache-Ascend/
bash impl/910b2/scripts/run_verify.sh
bash impl/910b2/scripts/run_pipeline_tests.sh
bash impl/910b2/scripts/run_content_index_tests.sh
$PY impl/910b2/tests/test_aes_ctr_concurrent.py
# AI-Core 调度/干扰实测（详见 docs/ai_core_scheduling.md 第 8.1 节）
$PY impl/910b2/benchmarks/run_workload_matrix.py --suite core --modes B0,B1,E0,E1 --repeats 5 --max-model-len 2048
$PY impl/910b2/benchmarks/run_interference.py --mode B0 --repeats 5 --max-model-len 2048
DEVICE=0 MAX_TOKENS=24 bash impl/910b2/scripts/run_content_index_e2e.sh
bash impl/910b2/scripts/run_pipeline_bench.sh
bash impl/910b2/scripts/run_content_index_bench.sh
```
- 当前脚本/测试源码都在 `impl/910b2/scripts/` 与 `impl/910b2/tests/`；
  `impl/910b2` 下不应出现对 `accllm_package/` 的引用。

## 关键路径 / 硬编码
- 部署路径：`/workspace/LMCache-Ascend`、`/workspace/kvcache-dev/aes_ctr_decrypt_op`、
  `/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib`。
- `impl/910b2/lmcache_ascend_overlay/` 覆盖文件：
  `__init__.py`、`v1/crypto/*`、`v1/npu_connector/npu_connectors.py`。
- 若部署到其他路径需同步修改 `crypto/aes_ctr.py` 中 `_op_dir` 与测试脚本硬编码路径。

## 已知问题/限制
- 310P 不再维护（`aclllm_package/` 仅归档；上游继承的 `is_310p()` 兼容分支保留但非目标）。
- `K_kv` 当前每 connector 随机生成（用 numpy 生成后转 NPU），多卡/重启密钥同步待完善；
  `K_token`/`K_idx` 原型经 env/文件配置，生产应由 KMS/TEE/NPU 安全注入。
- `K_kv`/`K_token` 复用固定 IV=0 的 AES-CTR 算子存在 keystream 复用/确定性加密泄漏限制；
  后续可用 NPU `TokenHash` 算子/接口（`content_index.py` 的 `TokenHashProvider` 占位）改进。
- Layer 1 未解决：vLLM CPU 侧 `token_ids`/prompt 仍为明文。
- 当前 KV 密文无 MAC/完整性认证；开启内容索引后旧缓存 key 不兼容，需清空或新 namespace。
- 默认同步 store 的 AES 占 48 AIV 且阻塞请求；实测与模型并发可致推理吞吐 -54%；`ACCLLM_PIPELINE` 只隐藏 D2H。
  可 `ACCLLM_AES_MAX_BLOCKS=24` + `LMCACHE_STORE_ASYNC=1` 改善 store 主导负载，但静态 cap 同时限制 load
  （w2 shared c32 TTFT 劣化 +46%），load/store 分级预算需扩展算子 tiling attr/接口。
- 异步 store 后台/前台并发 ACLNN 调用必须经 `_AES_OP_LOCK`（已修复）；无界队列需控制
  `LMCACHE_MAX_LOCAL_CPU_SIZE`/队列长度。
- 自定义算子 `test_aes_ctr_decrypt.py` 的极小 2D 输入会触发 blockDim=1 内核异常，
  不代表真实路径；真实验证用 1D key `[16]` + 大 KV chunk。
