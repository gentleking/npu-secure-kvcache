# npu-secure-kvcache

AccLLM：面向 Ascend 910B2 的 LLM 推理 KV Cache 加密卸载实现。
模型推理产生的 KV Cache 在从 NPU HBM 卸载到 CPU DRAM 前加密，加载回 NPU 时解密；
KV 加密密钥不出 NPU，CPU 只能看到密文；同时在 `ACCLLM_ENCRYPTION=1` 时启用加密 token
内容索引（防止 CPU 侧直接通过明文 token hash 做字典攻击）与 Store 双缓冲加密流水线。

> 当前仅维护 **Ascend 910B2** 实现；`accllm_package/` 为 310P 历史代码归档，
> 不再被 910B 代码/脚本引用，也不再开发。

## 文档导航

| 文档 | 内容 |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | 完整方案：三层安全架构、组件/信任边界、Store/Load/内容索引数据流、Store 流水线实现、内容索引实现、安全元数据/密钥归属、已知限制 |
| [`docs/implementation.md`](docs/implementation.md) | 910B2 环境、代码结构、关键修改、自定义算子/C 扩展安装部署、复现步骤、排障记录 |
| [`docs/testing.md`](docs/testing.md) | 单元测试/回归/端到端/性能基准命令与当前实测结果 |
| [`docs/ai_core_scheduling.md`](docs/ai_core_scheduling.md) | AI-Core 调度/加解密干扰/优化策略实测分析、kernel/stream 重叠证据与创新点 |
| [`docs/reference/lmcache-analysis.md`](docs/reference/lmcache-analysis.md) | LMCache KV Cache 流程源码分析（历史参考） |

## 仓库结构

```text
README.md / AGENTS.md
docs/                                 # 统一文档
impl/910b2/                           # 910B2 全部实现（唯一维护目标）
├── lmcache_ascend_overlay/           # 覆盖到 /workspace/LMCache-Ascend/
├── code/aes_ctr_decrypt_op/          # C 扩展源码
├── patches/                          # 相对 LMCache-Ascend dsv4(bbcdf0e) 的增量补丁
├── scripts/                          # 安装/构建/验证/基准脚本
├── tests/                            # 单测/e2e/benchmark
├── benchmarks/                       # AI-Core 调度/干扰/优化 harness 与聚合结果
└── README.md                         # impl/910b2 目录索引
accllm_package/                       # 310P 历史代码归档（不再被 910B 引用）
```

## 当前能力

- **KV Cache 加密（Layer 2）**：AES-128-CTR 自定义 NPU 算子（`custom_aes_ctr`），
  `K_kv` 在 NPU 侧，Store/Load 统一经 NPU staging 中转。
- **Store 加密流水线**：双缓冲 + `store_stream`/`copy_stream` 重叠「上一 chunk D2H」与
  「下一 chunk 提取+加密」；默认开启（`ACCLLM_PIPELINE=1`，`=0` 回退旧串行）；8 chunks
  store 164.48ms → 153.99ms（+6.8%）。
- **内容索引加密（Layer 3 混合方案）**：随 `ACCLLM_ENCRYPTION=1` 开启；
  NPU 用独立 `K_token` 确定性加密 token_ids 得到 `C`，CPU 用独立 `K_idx` 对 `C + prefix_hash`
  计算 HMAC-SHA256，取前 8 字节为 64-bit `chunk_hash`（兼容现有 `CacheEngineKey`）；
  `ACCLLM_ENCRYPTION=0` 回退原 LMCache builtin hash。
- **NPU 哈希算子备注**：`content_index.py` 预留 `TokenHashProvider`，后续可用 NPU
  `TokenHash`（`aclnnTokenHash*`）算子/接口替换 CPU HMAC（见 `docs/architecture.md` 7.5 节）。

## 关键开关 / 密钥

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `ACCLLM_ENCRYPTION` | `0` | `1` 开启 KV 加密 + Store 流水线 + 内容索引（import 时读取） |
| `ACCLLM_PIPELINE` | `1` | 加密开启时 Store 流水线开关；`0` 回退旧串行路径 |
| `ACCLLM_PIPELINE_DEPTH` | `2` | 流水线 slot 深度（最小 2） |
| `ACCLLM_TOKEN_KEY` / `_FILE` | 随机 | 内容索引 token 加密密钥 `K_token`（16B hex） |
| `ACCLLM_INDEX_KEY` / `_FILE` | 随机 | 内容索引 HMAC 密钥 `K_idx`（32B hex） |
| `ACCLLM_AES_MAX_BLOCKS` | `48`（未设置） | AES 算子 AIV blockDim 上限（需重编/安装带补丁 custom op；按进程启动生效） |
| `ACCLLM_STORE/LOAD/COPY_STREAM_PRIORITY` | `0` | Connector 可选 stream priority（本机收益不明显，保留接口） |
| `ACCLLM_ENCRYPTION=0` 时 | - | `PYTHONHASHSEED=0` 保持多进程 builtin hash 一致 |

## 快速开始

```bash
source impl/910b2/scripts/env.sh
bash impl/910b2/scripts/install_stack.sh
bash impl/910b2/scripts/build_c_extension.sh
cp -r impl/910b2/lmcache_ascend_overlay/lmcache_ascend /workspace/LMCache-Ascend/
bash impl/910b2/scripts/download_model.sh

bash impl/910b2/scripts/run_verify.sh
bash impl/910b2/scripts/run_content_index_tests.sh
DEVICE=0 MAX_TOKENS=24 bash impl/910b2/scripts/run_content_index_e2e.sh
bash impl/910b2/scripts/run_pipeline_bench.sh
bash impl/910b2/scripts/run_content_index_bench.sh
```

## 当前验证摘要

- 单测：内容索引 6/6、异步算子 2/2、Store 流水线 5/5、crypto 4/4；verify 字节差异 99.6%。
- 多 chunk e2e（Qwen2.5-7B-Instruct，chunk_size=128）：plain 与 encrypted+content index+pipeline
  输出 6/6 完全一致，日志确认内容索引与 store 流水线生效。
- AI-Core 调度/干扰实测（详见 [`docs/ai_core_scheduling.md`](docs/ai_core_scheduling.md)）：
  AES 48 AIV 与模型并发时 w3 c32 推理 outTPS -54%（264.9→122.9）；cap=24 恢复至 249（-6%）；
  `LMCACHE_STORE_ASYNC=1 + ACCLLM_AES_MAX_BLOCKS=24` 使 w3 unique c32 outTPS 141→211（plain 212）、
  TTFT 1835→1024ms；trace 显示 AES/模型 kernel 重叠 97.4%→20.6%；并发 AES 线程安全已修复。
- 性能：8 chunks store 节省 10.49ms（+6.8%）；256-token 单 chunk 内容索引 0.411ms。
- 详细数据与命令见 [`docs/testing.md`](docs/testing.md)。

## 已知限制（摘要）

- 仅 910B2 支持；`K_kv`/`K_token` 固定 IV AES-CTR 存在已知安全限制（后续可由 NPU `TokenHash`
  CMAC/SIV 等改进）；当前 KV 密文无 MAC/完整性认证。
- Layer 1 未解决：vLLM CPU 侧 `prompt_token_ids` 仍为明文。
- 多 worker/多卡/远程缓存需共享同一 `K_token`/`K_idx`（以及 `K_kv` 同步仍待完善）；
  开启内容索引后旧缓存 hash 不兼容，需清空或新 namespace。
- 完整限制见 [`docs/architecture.md`](docs/architecture.md) 第 8 节。
