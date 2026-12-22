# AccLLM 内容索引加密（feat/910b2-encrypted-content-index）

本文记录 Layer 3（内容索引保护）在 910B2 上的落地实现：
在 `feat/910b2-pipelined` 基础上新增分支 `feat/910b2-encrypted-content-index`，
在 `ACCLLM_ENCRYPTION=1` 时自动启用：

> **NPU 用独立 `K_token` 确定性加密 token_ids 得到加密后 token 字节 `C`；
> CPU 用独立 `K_idx` 对 `C` + 前缀链 + 规范化元数据计算 HMAC-SHA256，
> 取前 8 字节作为 64-bit `chunk_hash`，继续走原 LMCache 索引/查找流程。**

---

## 1. 方案与数据流

```text
                     NPU 侧（K_token 只在 NPU）
token_ids(明文 chunk) + K_token
        │ 确定性加密（AES-CTR 自定义算子，固定 IV=0；输入 pad 到 >=256B）
        ▼
C = 加密后的 token_ids bytes
        │ D2H（只有密文 token 字节 + 长度等非秘密元数据）
        ▼
                     CPU 侧（K_idx 只在 CPU）
C + prefix_hash(8B) + extra_keys + domain/version token_count
        │ 规范化字节流 → HMAC-SHA256(K_idx, msg)
        ▼
chunk_hash = 前 8 字节大端 int（64-bit，兼容 CacheEngineKey.chunk_hash）
        │
        └─► CacheEngineKey(model/world/worker/chunk_hash/dtype/tags)
              └─► LMCache lookup / store / LocalCPU / Disk / Remote / P2P / PD
```

### 1.1 三把密钥职责分离

| 密钥 | 用途 | 位置 | 生命周期/当前原型 |
|---|---|---|---|
| `K_kv` | KV Cache AES-128-CTR 加/解密 | NPU tensor（npu_connectors） | 现有实现，不变 |
| `K_token`（新增独立） | 加密 token_ids 生成 `C` | NPU tensor（content_index） | 默认从 `ACCLLM_TOKEN_KEY`/文件加载；未配置时每进程随机生成（仅单进程/测试有效） |
| `K_idx` | CPU 侧内容索引 HMAC-SHA256 | CPU bytes | 默认从 `ACCLLM_INDEX_KEY`/文件加载；未配置时每进程随机生成 |

- `K_token` 与 `K_kv` 独立，不直接用 KV 加密密钥兼做 token 加密；
- `K_token` 与 `K_idx` 独立，互不复用；若检测到相同会打印 warning；
- 三把密钥均不写入日志；
- 配置项：
  - `ACCLLM_TOKEN_KEY`（32 hex chars = 16B）或 `ACCLLM_TOKEN_KEY_FILE`
  - `ACCLLM_INDEX_KEY`（64 hex chars = 32B）或 `ACCLLM_INDEX_KEY_FILE`

### 1.2 内容索引输入与输出（NPU/CPU 分工）

**NPU 侧（`encrypt_token_ids`）**

| 项 | 内容 |
|---|---|
| 输入 | 当前 chunk 的 `token_ids`（list/tensor，编码为小端 uint32）；`K_token`（NPU uint8[16]） |
| 处理 | 编码为 token bytes → 确定性 pad 到 ≥256B 且 16B 对齐（满足现有 AES-CTR 算子最小输入）→ 调用现有 NPU AES-128-CTR 自定义算子（固定 IV=0） |
| 输出 | `C`：加密后的 token_ids bytes（NPU → CPU D2H） |
| 约束 | 相同 token 序列 + 相同 `K_token` → 相同 `C`；不同 `K_token` → 不同 `C` |

**CPU 侧（`compute_chunk_hash`）**

| 项 | 内容 |
|---|---|
| 输入 | `C`（加密后 token bytes）、`prefix_hash`（前一块 hash，首块为确定性 `NONE_HASH` sentinel）、`extra_keys`、`token_count`、`K_idx` |
| 规范化消息 | `domain("AccLLM-ContentIndex-v1") || le32(token_count) || le32(len(C)) || le64(prefix_hash) || le32(len(extra)) || C || canonical(extra_keys)` |
| 处理 | `HMAC-SHA256(K_idx, message)`，取前 8 字节按大端转 int |
| 输出 | 64-bit `chunk_hash`（Python int），同时作为下一 chunk 的 `prefix_hash` |
| 初始 sentinel | `HMAC-SHA256(K_idx, "AccLLM-ContentIndex-NONE-HASH-v1")[:8]` 大端转 int；同 key 跨进程一致，不依赖 `PYTHONHASHSEED` |

**LMCache 侧**

- `ACCLLM_ENCRYPTION=1` 时，`lmcache_ascend/__init__.py` 的 `_patch_content_index()` 替换
  `TokenDatabase._hash_tokens` 与 `ChunkedTokenDatabase._get_init_hash`；
- `ChunkedTokenDatabase._prefix_hash` / `SegmentTokenDatabase.process_tokens` 继续走 `_hash_tokens`，
  自动使用新方案；`CacheEngineKey` 结构与 `chunk_hash_hex` 兼容；
- `ACCLLM_ENCRYPTION=0` 时不 patch，保持原 LMCache CPU builtin hash 行为；
- `mask`、`save_unfull_chunk`、`extra_keys`、`make_key=False`、`hashes` 透传语义保持；
  若上游直接提供 `hashes`，LMCache 仍直接使用该 hash（不经过内容索引）。

### 1.3 备注：可使用 NPU 侧提供的哈希算子/接口

当前实现为“NPU 加密 token_ids + CPU HMAC”，便于复用现有 AES 算子并保持
`CacheEngineKey.chunk_hash: int` 兼容。后续也可由 NPU 侧提供独立哈希算子/接口
（**`TokenHash`**）直接完成 keyed hash：

| 层级 | 建议接口 |
|---|---|
| Ascend C / ACLNN 算子 | `TokenHash`：`aclnnTokenHashGetWorkspaceSize` / `aclnnTokenHash` |
| C extension / PyTorch | `torch.ops.aes_ctr.token_hash`（或独立命名空间） |
| 建议输入 | NPU token_ids / prefix_hash / 规范元数据（domain、len、extra）；索引密钥或 key slot（NPU 侧） |
| 建议输出 | NPU tensor，64-bit/128-bit `chunk_hash`（host 只 D2H 取 hash） |

接入后可替换 `lmcache_ascend/v1/crypto/content_index.py` 中
`TokenHashProvider`（当前为占位；`available()` 返回 False），LMCache 侧调用契约不变。
独立 NPU `TokenHash` 还可避免当前 AES-CTR 固定 IV 的 keystream 复用问题（例如改用
AES-CMAC/确定性 SIV）。

---

## 2. 修改文件清单

| 文件 | 说明 |
|---|---|
| `impl/910b2/lmcache_ascend_overlay/lmcache_ascend/v1/crypto/content_index.py` | 新增：token 加密、规范化、CPU HMAC、keys 加载、`TokenHashProvider` 占位 |
| `impl/910b2/lmcache_ascend_overlay/lmcache_ascend/v1/crypto/__init__.py` | 导出 content index API |
| `impl/910b2/lmcache_ascend_overlay/lmcache_ascend/__init__.py` | 新增 `_patch_content_index()`，随 `ACCLLM_ENCRYPTION=1` 生效 |
| `impl/910b2/patches/lmcache_ascend_content_index.patch` | `__init__.py` 相对 dsv4 `bbcdf0e` 的增量补丁 |
| `impl/910b2/tests/test_content_index.py` | 内容索引单测（6/6） |
| `impl/910b2/tests/bench_content_index.py` | 内容索引性能基准 |
| `impl/910b2/scripts/run_content_index_tests.sh` | 一键单测 + 回归 |
| `impl/910b2/scripts/run_content_index_bench.sh` | 一键性能基准 |
| `impl/910b2/scripts/run_content_index_e2e.sh` | 多 chunk 端到端（plain vs encrypted+content index+pipeline） |
| `impl/910b2/docs/910b2-content-index.md` | 本文档 |

部署：

```bash
bash impl/910b2/scripts/build_c_extension.sh   # 未改 C 扩展，但可确保现有 _C.so 存在
cp -r impl/910b2/lmcache_ascend_overlay/lmcache_ascend /workspace/LMCache-Ascend/
```

---

## 3. 测试结果

### 3.1 单测与回归

运行：`bash impl/910b2/scripts/run_content_index_tests.sh`

| 测试 | 结果 |
|---|---|
| `impl/910b2/tests/test_content_index.py` | **6/6 passed** |
| `impl/910b2/tests/test_aes_ctr_async.py` | 2/2 passed |
| `impl/910b2/tests/test_pipeline_store.py` | 5/5 passed |
| `accllm_package/code/tests/test_aes_ctr.py` | 4/4 passed |
| `accllm_package/code/tests/accllm-kvmonitor-verify.py` | 解密一致，字节差异 99.6% |

`test_content_index.py` 覆盖：

- 内容索引随 `ACCLLM_ENCRYPTION=1` 启用、key 配置校验；
- 相同 token + 相同 `K_token` 加密确定性、不同 `K_token` 密文不同、密文 != 明文 token bytes；
- CPU HMAC 确定性、`K_idx`/`K_token`/prefix/extra/`token_count` 敏感性；
- `NONE_HASH` sentinel 确定性、`prefix_hash` 链；
- `TokenDatabase`/`ChunkedTokenDatabase` patch：`process_tokens` 输出 hash 与前缀链匹配、
  `CacheEngineKey.chunk_hash` 为 int 且 `chunk_hash_hex` 正常；
- 不同 `PYTHONHASHSEED` 子进程使用相同 keys 输出一致；
- `ACCLLM_ENCRYPTION=0` 子进程不 patch、回退原 builtin hash；
- NPU `TokenHashProvider` 占位接口与备注。

### 3.2 多 chunk 端到端

运行：`DEVICE=0 MAX_TOKENS=24 bash impl/910b2/scripts/run_content_index_e2e.sh`

配置：Qwen2.5-7B-Instruct，`LMCACHE_CHUNK_SIZE=128`，prompt ~492 tokens（384 tokens / 3 chunks），
固定 `K_token`/`K_idx`，`DEVICE=0`。

| 模式 | 日志关键项 | 输出一致 | 结果 |
|---|---|---|---|
| PLAIN（`ACCLLM_ENCRYPTION=0`） | 不出现 content index / encryption 日志 | 基线 | `Test completed successfully.` |
| ENCRYPTED + CONTENT INDEX + PIPELINE（`ACCLLM_ENCRYPTION=1`） | `AccLLM content index enabled: NPU token_ids encryption (K_token) + CPU HMAC-SHA256 (K_idx), hash_bits=64`；`store pipeline enabled (depth=2, copy_stream=1, chunks=3, ...)`；`AES-128 key generated on NPU`；Stored/Retrieved 384 tokens | 6/6 与 plain 完全一致 | `Test completed successfully.` |

Round 延迟（单次 clean 运行）：plain Round1 2.03s → Round2 1.61s；encrypted+index+pipeline
Round1 2.09s → Round2 1.76s（均命中 LMCache，prefix 链/content index 查找正常）。

### 3.3 性能基准

运行：`bash impl/910b2/scripts/run_content_index_bench.sh`
（JSON：`/workspace/kvcache-dev/benchmark_results/content_index_benchmark.json`）

单 chunk（256 tokens，9 次中位数）：

| 项 | 耗时 |
|---|---|
| NPU 加密 token_ids（含 H2D/D2H/同步） | **0.391 ms** |
| CPU HMAC（仅对已得密文 C） | **0.011 ms** |
| 完整内容索引（NPU 加密 + CPU HMAC） | **0.411 ms** |
| 原 CPU builtin hash | 0.003 ms |

多 chunk 前缀链（每请求）：

| chunks | tokens | 内容索引 | 原 builtin hash | 额外开销 |
|---:|---:|---:|---:|---:|
| 1 | 256 | 0.411 ms | 0.003 ms | 0.408 ms |
| 2 | 512 | 0.819 ms | 0.006 ms | 0.813 ms |
| 4 | 1024 | 1.642 ms | 0.011 ms | 1.631 ms |

分析：瓶颈是每次 NPU 加密调用的固定开销（~0.39 ms/chunk），CPU HMAC 仅 ~0.011 ms；
相对单 chunk KV Cache AES-CTR（14MiB chunk ~19 ms）和秒级推理延迟，额外开销占比很小
（~2% KV 加密耗时量级）。如未来 chunk 数很大，可把 NPU 加密/哈希合并为一个算子或批量处理进一步降低。

---

## 4. 已知限制与安全说明

1. **固定 IV 的 token 加密泄漏**：当前复用现有 AES-CTR 算子（固定 IV=0）加密 token_ids，
   相同 keystream 在不同 chunk 间复用，存在密文异或/模式泄漏风险；`K_token` 已与 `K_kv` 分离，
   但这不能消除固定 IV 问题。建议后续改用 NPU `TokenHash`（CMAC/SIV 等）或扩展算子支持
   确定性 tweak/IV。
2. **确定性加密的相等性泄漏**：相同 token chunk 加密结果相同，这是内容索引可命中的前提；
   CPU 读内存者能看到 `C` 的相等模式，但无 `K_token` 无法解密/构造候选密文（被动模型）。
3. **主动 oracle 风险**：若攻击者能主动调用 NPU token 加密/哈希接口，仍可用候选 token 做字典
   攻击；严格威胁模型需访问控制/TEE/远程证明。
4. **Layer 1 未解决**：当前 vLLM `Request.prompt_token_ids`/LMCache 调度路径仍在 CPU 持有明文
   token_ids；内容索引只保护索引链路（`C` + keyed hash），不覆盖 CPU 侧明文 token 的保护。
5. **密钥配置与多进程一致性**：原型通过环境变量/文件加载 `K_token`/`K_idx`，CPU 可能短暂
   看到配置文本；生产应由 KMS/TEE/NPU 安全注入。多 worker/多卡/P2P/PD/远程缓存必须共享相同
   `K_token`/`K_idx`，否则同一 prompt 索引不一致、缓存永 miss；未配置时每进程随机 key 仅用于
   单进程测试（会 warning）。旧缓存使用旧 hash/scheme，开启后需清空缓存或使用新 namespace。
6. **`chunk_hash` 64-bit 截断**：为兼容现有 `CacheEngineKey.chunk_hash: int` 取 HMAC 前 8 字节；
   碰撞概率约 2^-64（缓存场景可接受），可后续扩展 128-bit。
7. **`hashes` 透传**：若上游(vLLM)直接提供 `hashes`，LMCache 不使用内容索引算法；启用时需确保
   上游走 token 路径或不提供旧 hash。
8. **未修改 C 扩展/算子**：当前复用已有 `custom_aes_ctr` AES 算子；NPU `TokenHash` 独立算子/
   接口作为后续可选实现已在代码 `TokenHashProvider` 与本文档备注。
