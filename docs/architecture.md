# AccLLM 910B2 架构与实现方案

AccLLM 是面向昇腾 Ascend NPU 的 LLM 推理 KV Cache 加密卸载方案：模型推理产生的
KV Cache 在从 NPU HBM 卸载到 CPU DRAM 前加密，加载回 NPU 时解密；
KV 加密密钥不出 NPU，CPU 只能看到密文。当前代码只面向 **Ascend 910B2** 维护
（`accllm_package/` 为 310P 历史代码归档，不再被 910B 代码/脚本引用）。

本文档描述当前完整方案，包括总体架构、安全边界、Store/Load/内容索引数据流、
Store 双缓冲加密流水线、内容索引加密实现及已知限制。环境部署与排障见
[`implementation.md`](implementation.md)，测试/性能数据见 [`testing.md`](testing.md)。

---

## 1. 背景、目标与威胁模型

### 1.1 目标

| 目标 | 说明 |
|---|---|
| 加密卸载 | 所有写入 CPU DRAM 的 KV Cache 必须为密文 |
| 解密加载 | KV Cache 从 CPU 加载回 NPU 时自动解密为明文 |
| 密钥不出 NPU | `K_kv` / `K_token` 只在 NPU；CPU 不可见密钥 |
| 内容索引保护 | 加密 token_ids 后再计算内容索引，降低 CPU 侧 `chunk_hash` 泄露 token 的风险 |
| 高性能 | 加解密在 NPU AI Core 执行；Store 路径双缓冲流水线隐藏 D2H |
| 透明性 | LMCache StorageManager/后端只看到 key 与密文 MemoryObj |

### 1.2 威胁模型

- **CPU DRAM / 磁盘 / 远程存储不可信**：攻击者可读取其中的数据；
- **NPU 侧为可信硬件边界**：密钥与明文 KV 保存在 NPU HBM / AI Core；
- 当前实现保护 **KV Cache 明文**（Layer 2）与 **加密后的 token 内容索引**（Layer 3 混合方案）；
- vLLM `Request` 在 CPU 上的明文 `prompt_token_ids`（Layer 1：零化 + 远程证明/TEE）
  仍属于后续工作。

---

## 2. 三层安全架构

```text
┌──────────────────────────────────────────────────────────────┐
│  Layer 3: 内容索引保护（已实现混合方案）                        │
│    NPU 用 K_token 加密 token_ids → C；CPU 用 K_idx 对 C 算索引  │
│    可选后续：NPU TokenHash 算子直接计算 keyed hash             │
├──────────────────────────────────────────────────────────────┤
│  Layer 2: KV Cache 加密（已实现）                              │
│    AES-128-CTR on NPU，K_kv 不出 NPU，CPU 只见密文             │
├──────────────────────────────────────────────────────────────┤
│  Layer 1: Request 对象保护（未实现）                            │
│    token_ids/prompt 明文零化、远程证明 + TEE                    │
└──────────────────────────────────────────────────────────────┘
```

- **Layer 2**：KV Cache 在 NPU 上经 AES-128-CTR 加/解密（`K_kv`），
  Store 路径使用双缓冲流水线（见第 6 节）；
- **Layer 3**：`ACCLLM_ENCRYPTION=1` 时启用内容索引混合方案：
  NPU 以独立 `K_token` 确定性加密 token_ids 得到 `C`，CPU 以独立 `K_idx`
  计算 HMAC-SHA256 得到 64-bit `chunk_hash`（见第 7 节）；
  纯 NPU 的 `TokenHash` 算子/接口作为可选后续方案（第 7.5 节）；
- **Layer 1**：当前 vLLM CPU 侧仍持有明文 token_ids，属于已知 gap。

---

## 3. 总体组件架构与信任边界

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
│                              │    · 默认(关闭加密)：CPU builtin hash（无密钥）                 │
│                              │    · ACCLLM_ENCRYPTION=1：NPU K_token 加密 token_ids →       │
│                              │      CPU K_idx HMAC-SHA256 → 64-bit chunk_hash                │
│                              ├─ CacheEngineKey(model_name, world_size, worker_id,             │
│                              │                  chunk_hash, dtype, tags/request_configs)     │
│                              └─ StorageManager                                                │
│                                   ├─ LocalCPUBackend：pinned host MemoryObj（密文）            │
│                                   ├─ LocalDiskBackend：磁盘文件（密文）                         │
│                                   └─ RemoteBackend / P2P / PD：密文 + key/元数据（非明文 KV）   │
│                                                                                              │
│  VLLMPagedMemNPUConnectorV2（NPU Connector：加解密与流水线所在层）                              │
│    ├─ store 流水：slots{plain, cipher, workspace, encrypt_done, copy_done}                     │
│    │              store_stream（提取+AES）/ copy_stream（异步 D2H）                            │
│    ├─ load 路径：staging + load_stream + AES 解密 + c_ops scatter                              │
│    └─ crypto 封装：aes_ctr_encrypt / aes_ctr_encrypt_out_async / d2h_copy_async /             │
│                    content_index（token 加密 + CPU HMAC）                                       │
│                                                                                              │
│  C extension：impl/910b2/code/aes_ctr_decrypt_op/_C*.so（aclnn wrapper + aclrtMemcpyAsync）    │
└──────────────────────────────────────┬───────────────────────────────────────────────────────┘
                              PCIe / HCCS │ 仅密文、索引结果、非秘密元数据跨边界
┌──────────────────────────────────────▼───────────────────────────────────────────────────────┐
│  NPU 侧（可信硬件域；密钥与明文 KV 所在）                                                       │
│                                                                                              │
│  NPU HBM：                                                                                    │
│    · vLLM paged KV cache（明文）                                                              │
│    · store staging：plain buffer（明文）/ cipher buffer（密文）                               │
│    · load staging：密文 buffer / 解密后明文 buffer                                             │
│    · Key tensors：K_kv（AES-128 KV 加密）、K_token（AES-128 token 加密）                       │
│    · pipeline workspace / events / c_ops pointer table                                        │
│                                                                                              │
│  Ascend C / AI Core 算子：                                                                    │
│    · lmcache_ascend.c_ops.multi_layer_kv_transfer（paged KV ↔ staging，提取/scatter）          │
│    · aclnnAesCtrDecrypt（custom_aes_ctr，AES-128-CTR 加/解密；也用于 K_token 加密 token_ids）  │
│    · 当前使用 external custom vendor `custom_aes_ctr` 已部署算子                               │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. 数据流

### 4.1 Store 数据流（NPU → CPU，加密 + 流水线）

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
  │     chunk i+1 的提取+加密与 chunk i 的 D2H 并行                                          │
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

### 4.2 Load 数据流（CPU → NPU，解密；当前未做流水）

```text
[CPU] token_ids → chunk_hash → CacheEngineKey
  │
  ├─ StorageManager / lookup_client 查 key：
  │    hit → MemoryObj.tensor（密文，位于 pinned CPU / disk / remote）
  │    miss → NPU forward 计算 KV → 走 4.1 store 路径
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

### 4.3 内容索引与缓存查找数据流

#### 开启加密（`ACCLLM_ENCRYPTION=1`，当前混合方案）

```text
NPU：token_ids(当前 chunk) + K_token
      └─ 确定性加密（AES-CTR 算子，固定 IV=0，pad 到 >=256B）→ C（加密后 token_ids bytes）
      ──D2H（仅 C + 长度等非秘密元数据）──► CPU
CPU：C + K_idx + prefix_hash + extra_keys + domain/version token_count
      └─ 规范化字节流 → HMAC-SHA256(K_idx, msg) → 取前 8 字节 → 64-bit chunk_hash
      └─ CacheEngineKey(chunk_hash, model/world/worker/dtype/tags) → LMCache lookup/store
```

- LMCache `TokenDatabase._hash_tokens` / `ChunkedTokenDatabase._get_init_hash` 在
  `ACCLLM_ENCRYPTION=1` 时被替换为上述方案；`NONE_HASH` sentinel 由
  `HMAC-SHA256(K_idx, "AccLLM-ContentIndex-NONE-HASH-v1")[:8]` 确定性派生；
- 同一 token chunk 在不同前缀下通过 `prefix_hash` 链式区分；哈希输出 64-bit int 兼容现有
  `CacheEngineKey.chunk_hash`；
- 关闭加密（`ACCLLM_ENCRYPTION=0`）时保持原 LMCache CPU builtin hash 路径不变。

#### 未启用内容索引（`ACCLLM_ENCRYPTION=0`）

```text
[CPU] vLLM Request / prompt tokens（明文 token_ids）
  └─ LMCache TokenDatabase._hash_tokens（CPU builtin hash / hash_func，无密钥，前缀链式）
       └─ chunk_hash → CacheEngineKey → StorageManager lookup
            ├─ hit: MemoryObj.tensor（密文）→ 4.2 load：NPU 解密 → paged KV
            └─ miss: NPU 计算新 KV → 4.1 store：NPU 加密 → CPU 密文 → 写入缓存
```

### 4.4 Store 流水线时序（双缓冲事件与重叠）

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

关键并发关系：

```text
┌─ store_stream:  chunk i+1 提取 + AES 加密 ─┐
│                                            │  同时进行
└─ copy_stream :  chunk i 异步 D2H ──────────┘
```

---

## 5. 安全元数据与密钥归属

### 5.1 三把密钥职责

| 密钥 | 用途 | 位置 | 配置/当前原型 |
|---|---|---|---|
| `K_kv` | KV Cache AES-128-CTR 加/解密 | NPU tensor（`npu_connectors._encryption_key`） | 现有实现，connector 初始化时生成 |
| `K_token` | 确定性加密 token_ids 生成 `C` | NPU tensor（`content_index`） | `ACCLLM_TOKEN_KEY` / `ACCLLM_TOKEN_KEY_FILE`（16B hex）；未配置时随机生成并 warning |
| `K_idx` | CPU 侧内容索引 HMAC-SHA256 | CPU bytes | `ACCLLM_INDEX_KEY` / `ACCLLM_INDEX_KEY_FILE`（32B hex）；未配置时随机生成并 warning |

- 三把密钥相互独立；`K_token` 与 `K_kv` 不复用；`K_token` 与 `K_idx` 相同会 warning；
- 密钥不写入日志；原型从环境变量/文件加载（CPU 可能短暂看到配置文本，生产应由
  KMS/TEE/NPU 安全注入）；
- 多 worker/多卡/P2P/PD/远程缓存必须共享相同 `K_token`/`K_idx`，否则索引不一致、缓存 miss；
- 旧缓存使用旧 hash/scheme，开启后需清空缓存或使用新 namespace。

### 5.2 信任边界与元数据归属

```text
┌──────────────────────────── NPU 侧（必须保留秘密/明文）────────────────────────────┐
│  · K_kv（AES-128 KV 加密密钥，connector._encryption_key）                           │
│  · K_token（AES-128 token 加密密钥）                                                │
│  · 根密钥 / KMS / TEE 密钥（未来远程证明方案）                                       │
│  · paged KV cache 明文、staging 明文、解密后 KV                                     │
│  · AES 内部 key schedule / keystream / counter 状态                                 │
│  · workspace / NPU events / pointer tables（运行时 NPU 内存）                        │
└──────────────────────────────────┬─────────────────────────────────────────────────┘
                                  │  跨边界允许：
                                  │  · 密文 KV chunk（必须）
                                  │  · chunk_hash（必须，索引结果）
                                  │  · 加密后的 token_ids 密文 C（当前混合内容索引方案）
                                  │  · CacheEngineKey / Storage metadata（必须）
                                  │  · slot_mapping / shape / dtype / layout（非秘密）
                                  │  · [未来] nonce / key_id / auth tag（非秘密）
┌──────────────────────────────────▼─────────────────────────────────────────────────┐
│ CPU / Host、磁盘、远程（不可信域）                                                   │
│  · 密文 KV：MemoryObj.tensor（pinned CPU DRAM / disk / remote / P2P / PD）           │
│  · 加密后 token 密文 C + K_idx（内容索引混合方案；CPU 无 K_token 无法解密 C）          │
│  · chunk_hash / CacheEngineKey / LRU、refcount、路径、size、fmt 等元数据              │
│  · token_ids / prompt（当前 vLLM 在 CPU，Layer 1 风险）                              │
│  · [禁止出现] K_kv、K_token、明文 KV、AES 内部密钥流                                  │
└────────────────────────────────────────────────────────────────────────────────────┘
```

### 5.3 安全元数据逐项清单

| 元数据 / 密钥 | 作用 | 产生 / 保存位置 | 使用组件 | 必须 NPU？ | 可到 CPU？ | 当前状态 |
|---|---|---|---|---|---|---|
| `K_kv`（16B AES-128） | KV Cache AES-CTR 加/解密 | NPU tensor（`connector._encryption_key`） | `aes_ctr_decrypt_op` / `aclnnAesCtrDecrypt` | **是，绝不能到 CPU** | 否 | 已实现；`numpy` 生成后转 NPU，每 connector 随机，多卡未同步 |
| `K_token`（16B AES-128） | 加密 token_ids 得到 `C` | NPU tensor（`content_index`） | NPU AES-CTR 算子 | **是，绝不能到 CPU** | 否 | 已实现；与 `K_kv`/`K_idx` 独立 |
| `K_idx`（32B HMAC key） | 对 `C` + prefix 计算内容索引 | CPU bytes | `content_index.compute_chunk_hash` / `TokenDatabase` | 否（混合方案中允许在 CPU） | 可以 | 已实现；纯 NPU 方案见 7.5 |
| `IV / counter` | AES-CTR 防 keystream 复用 | NPU kernel 内部（当前固定 0） | AES 算子 | 应以 NPU 生成/控制为主 | 唯一且非秘密的 nonce 可随密文放 CPU | 当前固定 IV=0，属于已知安全问题 |
| `chunk_hash` | 内容索引 / CacheEngineKey | 由 token hash 派生；`ACCLLM_ENCRYPTION=1` 时 CPU HMAC 计算 | TokenDatabase、CacheEngineKey、StorageManager | 否（结果必须给 host） | **必须到 CPU** | 已实现 64-bit int；关闭加密时仍为 builtin hash |
| `CacheEngineKey` 字段 | 缓存寻址：`model_name/world_size/worker_id/chunk_hash/dtype/tags/request_configs` | CPU 内存 / CacheEngineKey | LMCache Lookup / StorageManager / 后端 | 否 | **可以且必须**（索引需要） | 已实现；不含密钥 |
| `token_ids` / prompt | 生成 token hash、请求语义 | vLLM Request（CPU） | Scheduler、Tokenizer、TokenDatabase | 理想 TEE 下不应长期留 CPU | 当前在 CPU；加密 token 时 H2D 到 NPU | Layer 1 未解决 |
| `C`（加密后 token_ids） | 内容索引哈希输入 | NPU 加密输出 → D2H | `content_index` / CPU HMAC | 否（密文可离开） | 可以（当前混合方案） | 已实现；确定性加密，避免逐 token ECB |
| `slot_mapping` / `block_table` | token → paged KV slot 映射 | vLLM/adapter（CPU → NPU tensor） | Connector、`multi_layer_kv_transfer` | 否（CPU 生成，NPU 使用） | 可以 | 已实现 |
| KV cache pointers / shape / dtype / layout / chunk_size | 定位 paged KV 与 chunk 布局 | CPU 元数据 + NPU pointer table | Connector、c_ops、StorageManager | 否（非秘密） | 可以 | 已实现 |
| 明文 KV tensor | 模型计算与加解密输入 | NPU HBM：paged KV / staging | c_ops、AES 算子、Attention | **是，加密模式下绝不 D2H** | 否 | 已实现（plain 调试模式除外） |
| 密文 KV tensor | 卸载/持久化/远程传输的数据 | NPU cipher buffer → CPU pinned / disk / remote | `aclrtMemcpyAsync`、StorageManager、load H2D | 否（密文可离开） | **必须**（离线缓存需要） | 已实现；当前无 MAC/完整性认证 |
| `MemoryObj` metadata | 对象管理与分配 | CPU StorageManager / backend | LocalCPUBackend / Disk / Remote | 否 | 可以 | 已实现 |
| `workspace` / events / staging slot | 异步算子执行与同步 | NPU HBM | C 扩展、Connector | 运行时在 NPU | 非秘密但无需 CPU | 已实现 |
| 未来 `key_id/version`、per-chunk nonce、auth tag | 密钥轮换、防重放、完整性 | NPU 生成/控制端 | 加解密/验证 | 密钥本身 NPU；version/nonce/tag 可公开 | 可以（非秘密元数据） | 未实现 |

**归属总结**

- **必须留在 NPU**：`K_kv`、`K_token`、根密钥/TEE key（未来）、明文 KV、解密后的 KV、AES keystream/counter 状态。
- **必须传给 CPU**：`chunk_hash`（索引结果）、`CacheEngineKey`/storage metadata、密文 KV chunk。
- **当前混合内容索引方案可传 CPU**：`C`（加密后 token_ids）、`K_idx`；`K_token` 仍在 NPU，CPU 读内存者无 `K_token` 无法还原 token（被动模型）。
- **当前仍在 CPU 但有风险**：明文 `token_ids`/prompt（Layer 1）；`K_token`/`K_kv` 原型配置/生成方式的 CPU 短暂可见性；固定 IV 与无完整性认证。

---

## 6. Store 加密流水线实现

### 6.1 目标与效果

旧实现单 chunk 串行：`提取 KV → 同步 AES → 拷贝回 staging → D2H`。流水线把
“上一 chunk D2H”与“下一 chunk 提取+加密”并行：

- 单 chunk（14.0 MiB）阶段耗时：提取 0.094 ms、AES 异步内核 19.094 ms、D2H 1.917 ms；
- 8 chunks store 总耗时 **164.48 ms → 153.99 ms**（节省 10.49 ms，**+6.8%** 吞吐）；
- 1 chunk 自动回退旧路径（无退化）；
- 理论上限隐藏 `(M-1) × T_d2h`（8 chunks 上限约 13.4 ms，实测隐藏约 78%）。

### 6.2 实现层级

流水线位于 **LMCache-Ascend NPU Connector 层（Python）**：
`lmcache_ascend/v1/npu_connector/npu_connectors.py` 的
`VLLMPagedMemNPUConnectorV2.batched_from_gpu()`。

```text
vLLM / LMCache cache_engine.store()
  └─ gpu_connector.batched_from_gpu(memory_objs, starts, ends)
       ├─ store_stream: c_ops 提取 → 异步 AES 加密
       └─ copy_stream : 异步 D2H 写入 CPU MemoryObj
  └─ storage_manager.batched_put()   ← 无改动，只看到完整密文
```

- LMCache Engine / StorageManager / vLLM 透明，`batched_from_gpu` 返回契约不变；
- NPU Connector 持有 kv cache 指针、slot_mapping、密钥、staging buffer、chunk 列表；
- Ascend C kernel 未改，仍按整 chunk 调用一次（算子固定 IV=0、counter 从 0 开始，
  不能拆 chunk 子块加密）。

### 6.3 C 扩展接口

文件：`impl/910b2/code/aes_ctr_decrypt_op/aes_ctr_decrypt_kernel.cpp`、`__init__.py`

| 接口 | 作用 |
|---|---|
| `torch.ops.aes_ctr.decrypt(cyphertext, key) -> Tensor` | 旧同步接口（内部 sync，兼容既有测试） |
| `torch.ops.aes_ctr.decrypt_out_async(cyphertext, key, out, workspace)` | 当前 NPU stream 异步 enqueue AES-CTR，输出到预分配 `out`，不做 host 同步 |
| `torch.ops.aes_ctr.workspace_size(cyphertext, key, out) -> int` | 查询 aclnn workspace 字节数（当前算子返回 0） |
| `torch.ops.aes_ctr.memcpy_d2h_async(dst_cpu, src_npu)` | 当前 NPU stream 上 `aclrtMemcpyAsync(D2H)` 到已注册 host 内存，不做 host 同步 |

实现要点：
- 异步接口去掉 `aclrtSynchronizeStream`，out-of-place 输出避免额外 14.7MB 设备拷贝，
  workspace 由 Python 预分配/持有（当前 0 字节，兼容 >0），executor 在 launch 后释放；
- `MixedMemoryAllocator` 的 host 内存由 `aclrtMallocHost` + `aclrtHostRegister` 注册，
  `aclrtMemcpyAsync` 对已注册内存才真正异步（未注册可能退化为同步）。

Python 封装：`lmcache_ascend/v1/crypto/aes_ctr.py`：
`aes_ctr_encrypt`（旧同步）、`aes_ctr_encrypt_out_async`、`aes_ctr_workspace_size`、`d2h_copy_async`。

### 6.4 Connector 双缓冲流水

开关（import 时读取一次，修改需重启）：

```python
_ENCRYPTION_ENABLED = os.environ.get("ACCLLM_ENCRYPTION", "0") == "1"
_PIPELINE_ENABLED = os.environ.get("ACCLLM_PIPELINE", "1") == "1"   # 默认开启
_PIPELINE_DEPTH = max(2, int(os.environ.get("ACCLLM_PIPELINE_DEPTH", "2")))
```

`VLLMPagedMemNPUConnectorV2` 状态：
- `_store_copy_stream`：独立 D2H stream；
- `_pipeline_slots`：每 slot 包含 `plain`、`cipher`、`workspace`、`encrypt_done`、`copy_done`；
- `_pipeline_key = (shape, dtype)`：shape/dtype 变化先同步排空再重新分配 slot；
- `_pipeline_logged`：首次启用打印一次 INFO 日志便于确认。

`batched_from_gpu` 路由：
- 加密开启、pipeline 开启、非 310P（代码保留上游兼容分支）、chunk 数 ≥ 2 时尝试流水；
- `_run_store_pipeline` 仅接管标准 flat 单组路径（排除 mixed/DSA_C8/multi-plane 带 per-group
  路径），并要求 memory_obj 存在且 fmt 匹配 `KV_2LTD`/`KV_MLA_FMT`；
- 条件不满足返回 `False`，回退旧逐块路径（`no_sync=True`，末尾同步）。

单 batch 流程：`slot = i % depth`；复用前 `store_stream.wait_event(copy_done)`；
在 `store_stream` 上 c_ops 提取 → 异步 AES → record `encrypt_done`；
在 `copy_stream` 上 wait `encrypt_done` → 异步 D2H → record `copy_done`；
host 不等待设备，继续提交下一 chunk；末尾 `copy_stream.synchronize()` + `store_stream.synchronize()`；
异常时同步两 stream 再抛出；use_mla 时设置 `KV_MLA_FMT`。

### 6.5 硬件依据与同步要点

- 910B2 多 stream 并发（已有 store/load/transport stream）；
- AES 在 AI Core（~19 ms / 14.7MB @ ~734 MiB/s），D2H 走搬运通道（~1.9 ms / 14.7MB ≈ 7.3 GB/s）；
- 事件依赖替代全局同步：`encrypt_done` 保证 D2H 读到完整 cipher；`copy_done` 保证 slot 复用安全；
  `ordering_event` 保证读取 KV 前 forward 完成；
- 最终同步不可省：`storage_manager.batched_put` 在返回后直接使用 CPU 密文。

### 6.6 AI-Core 调度与加解密干扰（实测摘要）

详见 [`ai_core_scheduling.md`](ai_core_scheduling.md)。核心结论：

- 无加密时 7B 推理模型 kernel 集中在单 stream，B0 trace 中 kernel busy 仅 444ms/1191ms（37%），存在大量
  host/同步气泡，但高并发时模型对 AIV 资源仍有强需求；
- 48 AIV AES 与模型并发时（合成干扰）w3 c32 推理 outTPS 264.9→122.9（-54%）、TPOT 70→153ms；trace
  显示 AES 与模型 kernel 重叠 97.4%，模型 kernel busy 444→738ms（+66%）；
- Store pipeline 只重叠 AES 与 1.9ms/chunk D2H，无法隐藏 19ms AES 或在请求间重叠，在线负载上
  加密使 TTFT 增 +14%~+285%、吞吐最高降 -58%；load 解密同步在关键路径（retrieve cost 2.6→42ms）；
- 优化：AES host tiling 支持 `ACCLLM_AES_MAX_BLOCKS` 限制 AIV 核数（默认未设置=48）；cap=24 时合成
  干扰 outTPS 恢复至 249（-6%），AES 吞吐约降半；`LMCACHE_STORE_ASYNC=1` + cap24 使 w3 unique c32
  TTFT 1863→1024ms、outTPS 139→211（接近 plain B1 212），但 cap24 同时限制 load 会劣化 w2 shared c32；
  因此需要 load/store 分级预算（当前受 Nnopbase shape-keyed tiling cache 限制，运行时改 env 不生效，
  需算子增加 per-call attr/变体）。异步 store 并发调用 ACLNN 会 segfault，已通过 `_AES_OP_LOCK` 修复；
  stream priority 环境变量已提供接口但本机实测无明显收益。

---

## 7. 内容索引实现

### 7.1 方案

`ACCLLM_ENCRYPTION=1` 时自动启用：

```text
NPU：token_ids(明文 chunk) + K_token（NPU 独立密钥）
      └─ 确定性加密（AES-CTR 算子，固定 IV=0；输入 pad 到 >=256B 且 16B 对齐）
      ▼
C = 加密后的 token_ids bytes ──D2H──► CPU
CPU：C + prefix_hash(8B) + extra_keys + token_count + K_idx
      └─ 规范化消息 → HMAC-SHA256(K_idx, msg) → 前 8B 大端 → 64-bit chunk_hash(int)
      └─ CacheEngineKey → LMCache lookup / store / 后端
```

- 输出 64-bit int 兼容现有 `CacheEngineKey.chunk_hash` / `chunk_hash_hex`；
- `ACCLLM_ENCRYPTION=0` 不 patch，保持原 builtin hash 行为。

### 7.2 NPU / CPU 输入输出

**NPU 侧 `encrypt_token_ids`**

| 项 | 内容 |
|---|---|
| 输入 | 当前 chunk `token_ids`（list/tensor，小端 uint32 编码）；`K_token`（NPU uint8[16]） |
| 处理 | 编码 token bytes → 确定性 pad 到 ≥256B 且 16B 对齐 → 调用现有 NPU AES-128-CTR 算子（固定 IV=0） |
| 输出 | `C`：加密后 token_ids bytes（D2H 回 CPU） |
| 约束 | 相同 token 序列 + 相同 `K_token` → 相同 `C`；不同 `K_token` → 不同 `C` |

**CPU 侧 `compute_chunk_hash`**

| 项 | 内容 |
|---|---|
| 输入 | `C`、`prefix_hash`（首块确定性 sentinel）、`extra_keys`、`token_count`、`K_idx` |
| 规范化消息 | `domain("AccLLM-ContentIndex-v1") || le32(token_count) || le32(len(C)) || le64(prefix_hash) || le32(len(extra)) || C || canonical(extra_keys)` |
| 处理 | `HMAC-SHA256(K_idx, msg)`，取前 8 字节大端转 int |
| 输出 | 64-bit `chunk_hash`（Python int），同时作为下一 chunk 的 `prefix_hash` |
| 初始 sentinel | `HMAC-SHA256(K_idx, "AccLLM-ContentIndex-NONE-HASH-v1")[:8]` 大端转 int；同 key 跨进程一致，不依赖 `PYTHONHASHSEED` |

**LMCache 集成**：
- `lmcache_ascend/__init__.py` 的 `_patch_content_index()`（`_patch_hash_token()` 之后）替换
  `TokenDatabase._hash_tokens` 与 `ChunkedTokenDatabase._get_init_hash`；
- `ChunkedTokenDatabase._prefix_hash` / `SegmentTokenDatabase.process_tokens` 继续走 `_hash_tokens`；
- `mask`、`save_unfull_chunk`、`extra_keys`、`make_key=False`、`hashes` 透传语义保持；
  若上游直接提供 `hashes`，LMCache 仍直接使用该 hash（不经过内容索引）。

### 7.3 性能（受控基准）

单 chunk（256 tokens，9 次中位数）：

| 项 | 耗时 |
|---|---|
| NPU 加密 token_ids（含 H2D/D2H/同步） | 0.391 ms |
| CPU HMAC（仅对已得密文 C） | 0.011 ms |
| 完整内容索引（NPU 加密 + CPU HMAC） | 0.411 ms |
| 原 CPU builtin hash | 0.003 ms |

每请求多 chunk 前缀链：

| chunks | tokens | 内容索引 | 原 builtin hash | 额外开销 |
|---:|---:|---:|---:|---:|
| 1 | 256 | 0.411 ms | 0.003 ms | 0.408 ms |
| 2 | 512 | 0.819 ms | 0.006 ms | 0.813 ms |
| 4 | 1024 | 1.642 ms | 0.011 ms | 1.631 ms |

瓶颈是每次 NPU 加密调用固定开销（~0.39 ms/chunk）；相对单 chunk KV AES ~19 ms 与秒级推理延迟
占比很小（~2% KV 加密耗时量级）。后续可把 NPU 加密/哈希合并为算子或批量处理进一步降低。

### 7.4 配置

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `ACCLLM_ENCRYPTION` | `0` | `1` 开启 KV 加密 + 内容索引 + store 流水线（import 时读取） |
| `ACCLLM_TOKEN_KEY` / `ACCLLM_TOKEN_KEY_FILE` | 未配置随机 | `K_token`（16B hex / 文件）；跨进程需共享 |
| `ACCLLM_INDEX_KEY` / `ACCLLM_INDEX_KEY_FILE` | 未配置随机 | `K_idx`（32B hex / 文件）；跨进程需共享 |

### 7.5 备注：可使用 NPU 侧计算哈希的算子/接口

当前实现是“NPU 加密 token_ids + CPU HMAC”，便于复用现有 AES 算子并保持
`CacheEngineKey.chunk_hash: int` 兼容。后续也可由 NPU 侧提供独立哈希算子/接口
（**`TokenHash`**）直接完成 keyed hash：

| 层级 | 建议接口 |
|---|---|
| Ascend C / ACLNN 算子 | `TokenHash`：`aclnnTokenHashGetWorkspaceSize` / `aclnnTokenHash` |
| C extension / PyTorch | `torch.ops.aes_ctr.token_hash`（或独立命名空间） |
| 建议输入 | NPU token_ids / prefix_hash / 规范元数据（domain、len、extra）；索引密钥或 key slot（NPU 侧） |
| 建议输出 | NPU tensor，64-bit/128-bit `chunk_hash`（host 只 D2H 取 hash） |

接入后可替换 `lmcache_ascend/v1/crypto/content_index.py` 中 `TokenHashProvider`
（当前占位，`available()` 返回 False），LMCache 调用契约不变。独立 NPU `TokenHash` 还可避免
当前 AES-CTR 固定 IV 的 keystream 复用问题（例如改用 AES-CMAC/确定性 SIV）。

---

## 8. 已知限制与后续方向

1. **Load 路径未做流水**：仅 store 用了双缓冲双 stream；load 仍是逐 chunk H2D→解密→scatter。
2. **适用路径限制**：Store 流水仅 flat 单组 `KV_2LTD`/`KV_MLA_FMT`；mixed/DSA_C8/multi-plane
   及其他平台回退旧路径（加密支持范围相同）。
3. **至少 2 个 chunk 才有流水收益**：单 chunk 回退旧路径。
4. **不能拆 chunk 做子块流水**：AES 算子固定 IV=0、counter 每次从 0 开始；需算子支持外部
   IV/counter offset 才能子块流水。
5. **shape 变化有 bubble**：不满 chunk 导致 shape 变化时会同步排空并重分配 slots。
6. **固定 IV 安全限制**：KV 加密与 token 加密当前复用固定 IV=0 的 AES-CTR 算子；
   存在 keystream 复用/确定性加密模式泄漏风险；`K_token`/`K_kv`/`K_idx` 分离降低影响但不能消除，
   建议后续 NPU `TokenHash`（CMAC/SIV）或扩展算子支持确定性 tweak/IV。
7. **确定性 token 加密相等性泄漏**：相同 token chunk 密文相同（索引可命中前提）；
   CPU 读内存者可看到 `C` 相等模式，但无 `K_token` 无法解密/构造候选密文（被动模型）。
8. **主动 oracle 风险**：若攻击者能主动调用 NPU token 加密/哈希接口，仍可用候选 token
   做字典攻击；严格威胁模型需访问控制/TEE/远程证明。
9. **Layer 1 未解决**：vLLM `Request.prompt_token_ids`/LMCache 调度路径仍在 CPU 持有明文 token_ids。
10. **密钥配置/多进程一致性**：原型通过环境变量/文件加载 `K_token`/`K_idx`，生产应由
    KMS/TEE/NPU 安全注入；多 worker/多卡/P2P/PD/远程缓存必须共享相同 keys；旧缓存 hash/scheme
    不兼容，开启后需清空缓存或新 namespace。
11. **`chunk_hash` 64-bit 截断**：HMAC 前 8 字节，碰撞概率约 2^-64（缓存场景可接受），可扩展 128-bit。
12. **`hashes` 透传**：上游直接提供 `hashes` 时 LMCache 不经过内容索引；启用时需确保上游走 token 路径。
13. **KV 完整性**：当前 KV 密文无 MAC/完整性认证；未来可加 AEAD/独立 MAC tag。
14. **`K_kv` 生成与同步**：`_init_encryption_key` 目前用 `numpy` 在 CPU 生成随机数后转 NPU，
    每 connector 随机、多卡未同步，严格“密钥不出 NPU”和多卡共享需后续 KMS/TEE/密钥派生改进。
15. **AI-Core 干扰与加密关键路径**：默认同步 store 会使 AES（~19ms/14MB chunk，48 AIV）串行阻塞
    请求/worker，并与模型抢占 AIV；`ACCLLM_PIPELINE` 只重叠 D2H（~1.9ms），不能隐藏 AES。
    可调 `ACCLLM_AES_MAX_BLOCKS`（需配合重编/安装自定义算子，默认 48）限制核数；但静态 cap 同时影响
    load，load/store 分级预算需扩展算子 tiling 接口（当前 Nnopbase 按 shape 缓存 tiling，运行时改 env 无效）。
16. **异步 store 线程安全/内存**：`LMCACHE_STORE_ASYNC=1` 时后台线程与主线程并发调用 ACLNN AES
    算子必须经 `aes_ctr.py` 的 `_AES_OP_LOCK` 串行化（已修复并加回归测试）；无界异步队列需限制
    `LMCACHE_MAX_LOCAL_CPU_SIZE`/队列长度避免主机内存膨胀。
