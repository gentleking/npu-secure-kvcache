# LMCache KV Cache 数据传输与管理流程分析

> **历史参考文档**：基于 LMCache v0.4.2 + LMCache-Ascend v0.4.4.dev0（main）、vLLM 0.18.0、Ascend 310P3 编写。
> 部分版本信息与 310P 路径已过时；当前 910B2 实现以 [`../architecture.md`](../architecture.md) 与
> [`../implementation.md`](../implementation.md) 为准。

---

## 目录

1. [整体架构](#1-整体架构)
2. [初始化流程](#2-初始化流程)
3. [KV Cache 数据结构](#3-kv-cache-数据结构)
4. [Token 哈希与 Chunk Key](#4-token-哈希与-chunk-key)
5. [KV Cache 页表结构](#5-kv-cache-页表结构)
6. [Lookup（查询）流程](#6-lookup查询流程)
7. [Load（加载）流程](#7-load加载流程)
8. [Store（存储）流程](#8-store存储流程)
9. [存储后端](#9-存储后端)
10. [GPU/NPU Connector](#10-gpunpu-connector)
11. [Ascend 适配层](#11-ascend-适配层)
12. [完整函数调用链总结](#12-完整函数调用链总结)

---

## 1. 整体架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                            vLLM Scheduler                               │
│  LMCacheConnectorV1.get_num_new_matched_tokens()  ←  lookup prefix     │
│  LMCacheConnectorV1.build_connector_meta()        →  metadata          │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │ connector_meta (via IPC)
                           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            vLLM Worker                                  │
│  LMCacheConnectorV1.start_load_kv()    →  engine.retrieve()            │
│  LMCacheConnectorV1.wait_for_save()    →  engine.store()               │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│   LMCacheEngine / AscendLMCacheEngine                                   │
│                                                                         │
│  ┌──────────────┐  ┌────────────────────┐  ┌─────────────────────────┐ │
│  │ TokenDatabase │  │   StorageManager   │  │   GPU/NPU Connector     │ │
│  │ (chunk/hash)  │  │  (backend dispatch)│  │  (GPU↔CPU data move)    │ │
│  └──────┬───────┘  └─────────┬──────────┘  └───────────┬─────────────┘ │
│         │                    │                          │               │
│         ▼                    ▼                          ▼               │
│  CacheEngineKey     OrderedDict backends           c_ops kernels        │
│  (chunk_hash)       ├── LocalCPUBackend ─────────► CPU pinned memory    │
│                     ├── LocalDiskBackend ─────────► disk files          │
│                     ├── P2PBackend ───────────────► remote NPU          │
│                     └── RemoteBackend ────────────► remote server       │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 初始化流程

### 2.1 vLLM 侧：Connector 创建

**文件**: `/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/factory.py:52`

`KVConnectorFactory.create_connector()` 根据 `KVTransferConfig.kv_connector` 动态加载 connector 类。对 `LMCacheAscendConnectorV1Dynamic`，通过 `kv_connector_module_path` 指定模块路径进行动态导入：

```python
# factory.py:116-122
connector_module = importlib.import_module(connector_module_path)
connector_cls = getattr(connector_module, connector_name)
```

**connector 模块**: `/workspace/LMCache-Ascend/lmcache_ascend/integration/vllm/lmcache_ascend_connector_v1.py:25`

```python
class LMCacheAscendConnectorV1Dynamic(LMCacheConnectorV1Dynamic):
    def __init__(self, vllm_config, role):
        super().__init__(vllm_config=vllm_config, role=role)
    # 仅继承，无额外逻辑
```

**vLLM 内置 connector**: `/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py:72`

`LMCacheConnectorV1` 在 `__init__` 中创建 `self._lmcache_engine`，即真正的实现类实例。在 dev 模式下使用 `lmcache.integration.vllm.vllm_v1_adapter.LMCacheConnectorV1Impl`。

> **Ascend 关键**: `lmcache_ascend/__init__.py` 的 `_patch_vllm_v1_adapter()`（第 379 行）在 import 时会将 `LMCacheConnectorV1Impl` 替换为 `LMCacheAscendConnectorV1Impl`。

### 2.2 LMCacheManager 初始化

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/integration/vllm/vllm_v1_adapter.py:441`

`LMCacheConnectorV1Impl.__init__`:
```python
def __init__(self, vllm_config, role, connector=None):
    self._manager = LMCacheManager(config, vllm_config, role, connector)
```

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/manager.py:51`

`LMCacheManager.__init__` 根据 role 分流：
- **scheduler**: `_init_scheduler_components()`（line 130）→ 创建 `LMCacheEngine`（dummy 模式）+ `LookupClient`
- **worker**: `_init_worker_components()`（line 161）→ 创建 `LMCacheEngine`（完整模式）+ `LookupServer` + `OffloadServer`

### 2.3 LMCacheEngine 创建

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/manager.py:283`

`_create_lmcache_engine()`:
1. 构建 `LMCacheMetadata`（包含 kv_shape, kv_dtype, world_size 等）
2. 创建 `GPUConnectorInterface`（Ascend 上为 `VLLMPagedMemNPUConnectorV2`）
3. 调用 `LMCacheEngineBuilder.get_or_create()` → 创建 `AscendLMCacheEngine`

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/cache_engine.py:70`

```python
class AscendLMCacheEngine(LMCacheEngine):
    def __init__(self, ...):
        super().__init__(...)
        self._async_store_queue = queue.Queue()
        self._pending_store_requests = {}
        self._store_thread = None
```

### 2.4 KV Cache 注册

**文件**: `/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py:158`

`register_kv_caches()` 在 vLLM 分配好 KV cache tensor 后被调用，将 GPU/NPU 上的 paged KV cache tensor 引用传给 LMCache：

```python
def register_kv_caches(self, kv_caches, ...):
    self._lmcache_engine.register_kv_caches(kv_caches, ...)
```

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/integration/vllm/vllm_v1_adapter.py:735`

`register_kv_caches()` 将 `kv_caches`（dict 映射 layer_name → tensor）保存到 `self.kv_caches`，然后调用 `self._manager.post_init()`。

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/manager.py:492`

`post_init()` → `engine.post_init()` → `StorageManager.__init__()` + health monitor 启动。

---

## 3. KV Cache 数据结构

### 3.1 `LMCacheMetadata`

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/metadata.py:17`

```python
@dataclass
class LMCacheMetadata:
    model_name: str                    # 模型名称
    world_size: int                    # 分布式 world size
    local_world_size: int              # 本地 world size
    worker_id: int                     # 全局 rank
    local_worker_id: int               # 本地 rank
    kv_dtype: torch.dtype              # KV cache 数据类型
    kv_shape: tuple                    # (num_layers, kv_size, chunk_size, num_kv_heads, head_size)
    use_mla: bool                      # 是否 MLA
    role: Optional[str]                # "scheduler" 或 "worker"
    chunk_size: int                    # 默认 256
    kv_layer_groups_manager: ...       # 层组管理
    engine_id: Optional[str]           # RPC 引擎 ID
```

### 3.2 `CacheEngineKey`

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/utils.py:340`

```python
@dataclass(slots=True)
class CacheEngineKey:
    model_name: str                    # 模型名称
    world_size: int                    # TP/PP world size
    worker_id: int                     # GPU worker ID
    chunk_hash: int                    # 内容哈希（基于 token prefix）
    dtype: torch.dtype                 # 数据类型
    request_configs: Optional[dict]    # 请求配置标签
    tags: Optional[tuple] = None       # 从 request_configs 构建的标签元组
```

**哈希和相等性**（line 364-387）：
```python
def __hash__(self):
    return hash((self.model_name, self.world_size, self.worker_id,
                 self.chunk_hash, self._dtype_str, self.tags))

def __eq__(self, other):
    return (self.model_name == other.model_name and
            self.world_size == other.world_size and
            self.worker_id == other.worker_id and
            self.chunk_hash == other.chunk_hash and
            self._dtype_str == other._dtype_str and
            self.tags == other.tags)
```

**序列化**（line 389）`to_string()`:
```
model_name@world_size@worker_id@chunk_hash_hex@dtype_str[@tag%value...]
```

### 3.3 `LayerCacheEngineKey`

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/utils.py:504`

继承 `CacheEngineKey`，增加 `layer_id: int` 字段，使得每个 layer 的 KV cache chunk 都有独立 key。`split_layers(num_layers)` 方法将一个 `CacheEngineKey` 拆分为 N 个 `LayerCacheEngineKey`。

### 3.4 运行时的实际 kv_shape 值

基于测试脚本的 model config（DeepSeek-R1-Distill-Qwen-1.5B，Qwen2 架构）：

```
num_layers     = 28
num_kv_heads   = 2
head_size      = 128
chunk_size     = 256
kv_shape       = (28, 2, 256, 2, 128)
              # (num_layers, kv_size, chunk_size, num_kv_heads, head_size)
hidden_dim     = num_kv_heads * head_size = 256
```

LMCache 日志输出验证：
```
num_layer: 28, chunk_size: 256, num_kv_head (per gpu): 2, head_size: 128,
hidden_dim (D) for KV (per gpu): 256, use mla: False, kv shape: (28, 2, 256, 2, 128)
```

---

## 4. Token 哈希与 Chunk Key

### 4.1 TokenDatabase

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/token_database.py`

#### `ChunkedTokenDatabase`（line 269）— 默认实现

**`process_tokens(tokens, ...)`**（line 339）：核心方法，将 token 序列分割为 chunk 并生成哈希 key。

流程：
```
输入: [token_1, token_2, ..., token_N]
  │
  ▼
_chunk_tokens(tokens)  ── 按 chunk_size=256 切分
  │
  ▼
_prefix_hash(chunks)   ── 链式前缀哈希
  │
  ▼
_make_key_by_hash(hash) ── 构建 CacheEngineKey
  │
  ▼
输出: [(start_0, end_0, key_0), (start_1, end_1, key_1), ...]
```

**`_chunk_tokens(tokens)`**（line 305）：
```python
def _chunk_tokens(self, tokens):
    chunk_size = self.config.chunk_size  # 默认 256
    for i in range(0, tokens.shape[0], chunk_size):
        yield tokens[i:i + chunk_size]
    # 若 save_unfull_chunk=False（默认），丢掉最后一个不完整的 chunk
```

**`_prefix_hash(token_chunks)`**（line 329）：
```python
def _prefix_hash(self, token_chunks):
    prefix_hash = self._get_init_hash()  # = NONE_HASH（全 0 或 vLLM 提供的 hash）
    for token_chunk in token_chunks:
        prefix_hash = self._hash_tokens(token_chunk, prefix_hash)
        yield prefix_hash
    # 每个 chunk 的 hash 依赖前面所有 chunk（rolling hash）
```

**`_hash_tokens(tokens, prefix_hash, extra_keys)`**（line 242）：
```python
def _hash_tokens(self, tokens, prefix_hash, extra_keys=None):
    canon = (prefix_hash or NONE_HASH, tuple(tokens), tuple(extra_keys or ()))
    return self.hash_func(canon)
    # hash_func 来源: vLLM（sha256_cbor / sha256_cbor_64bit / builtin hash）
```

**`_make_key_by_hash(chunk_hash)`**（line 207）：
```python
def _make_key_by_hash(self, chunk_hash):
    return CacheEngineKey(
        self.model_name, self.world_size, self.worker_id,
        chunk_hash, self.kv_dtype, self.request_configs
    )
```

#### NONE_HASH（line 31, 66-82）

前缀哈希的初始值，要么是 0，要么由 vLLM 的 `v1.core.kv_cache_utils.init_none_hash()` 提供。所有进程必须使用相同的 NONE_HASH。

### 4.2 Chunk 与 Key 的关系示例

假设 prompt="Hello, my name is"（6 tokens），chunk_size=256：

```
Chunk 0: tokens[0..5] = [Hello, my, name, is]
  prefix_hash = hash(NONE_HASH, [Hello,my,name,is])
  key_0 = CacheEngineKey(model, world_size, worker_id, prefix_hash, float16, {})
  └── 对应存储中的一条 KV cache 条目（28 层，每层 6 tokens 的 KV）
```

---

## 5. KV Cache 页表结构

LMCache 和 vLLM 共同构成了一套**多层地址映射结构**，覆盖从"token 内容 → 逻辑 chunk → 物理内存"的完整寻址路径。

### 5.1 各层映射总览

```
Token 序列 [t0, t1, t2, ...]
  │
  │  ChunkedTokenDatabase.process_tokens()  (token_database.py:339)
  ▼
chunk_hash_0, chunk_hash_1, ...        ← 虚拟页号（基于内容哈希）
  │
  │  CacheEngineKey(chunk_hash=chunk_hash, model_name=..., ...)
  ▼
CacheEngineKey                          ← 页表项（含地址空间标识）
  │
  │  hot_cache: dict[CacheEngineKey → MemoryObj]  (local_cpu_backend.py:45)
  ▼
MemoryObj(tensor, ref_count, pinned)    ← 物理页帧描述符
  │
  │  .tensor
  ▼
CPU Pinned Memory                       ← 物理内存页
  │
  │  multi_layer_kv_transfer_310p() via slot_mapping
  ▼
NPU Paged KV Cache (vLLM 管理)          ← 最终物理存储
```

### 5.2 层级 1：Token 内容 → Chunk Hash（虚拟页号）

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/token_database.py:329`

Token 序列被切分为固定大小（默认 256 tokens）的 chunk，每个 chunk 通过链式前缀哈希生成唯一 `chunk_hash`：

```python
def _prefix_hash(self, token_chunks):
    prefix_hash = self._get_init_hash()    # NONE_HASH（类似页表根指针）
    for token_chunk in token_chunks:
        prefix_hash = self._hash_tokens(token_chunk, prefix_hash)  # 链式
        yield prefix_hash
    # 每个 chunk_hash 依赖前面所有 chunk（rolling / 前缀特性）
```

**类比**：`chunk_hash` 相当于**虚拟页号（VPN）**，基于内容命名而非地址命名——相同的 prefix tokens 会产生相同的 `chunk_hash`，使得跨请求的 KV cache 可以复用。

### 5.3 层级 2：CacheEngineKey → MemoryObj（页表）

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/local_cpu_backend.py:45`

```python
class LocalCPUBackend(AllocatorBackendInterface):
    def __init__(self, ...):
        self.hot_cache: OrderedDict = cache_policy.init_mutable_mapping()
        # dict[CacheEngineKey → MemoryObj]
```

这层映射等价于操作系统页表：`CacheEngineKey` 是页表项（含地址空间标识），`MemoryObj` 是物理页帧。

#### CacheEngineKey（页表项）

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/utils.py:340`

```python
@dataclass(slots=True)
class CacheEngineKey:
    model_name: str       # 模型名（类似「地址空间 ID」/ ASID）
    world_size: int       # TP/PP world size（类似「地址空间扩展」）
    worker_id: int        # 来源 rank（类似「NUMA 节点 ID」）
    chunk_hash: int       # ← Token 内容哈希（类似「虚拟页号」VPN）
    dtype: torch.dtype    # 数据类型（类似「页属性」）
    request_configs: dict # 标签配置（类似「页元数据」）
    tags: tuple           # 从 request_configs 构建（类似「页标记位」）
```

**哈希和相等性**（line 364-387）—— 类比页表项的匹配过程：

```python
def __hash__(self):
    return hash((self.model_name, self.world_size, self.worker_id,
                 self.chunk_hash, self._dtype_str, self.tags))

def __eq__(self, other):
    return (self.model_name == other.model_name and         # 同一地址空间？
            self.world_size == other.world_size and
            self.worker_id == other.worker_id and
            self.chunk_hash == other.chunk_hash and         # 同一虚拟页号？
            self._dtype_str == other._dtype_str and
            self.tags == other.tags)
```

**序列化**（line 389）`to_string()` — 类比页表项的磁盘/网络序列化格式：
```
model_name@world_size@worker_id@chunk_hash_hex@dtype_str[@tag%value...]
```

#### MemoryObj（物理页帧）

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/memory_management.py`

```python
class MemoryObj:
    tensor: torch.Tensor     # ← CPU 物理内存 buffer（类似「物理页帧」）
    ref_count: int           # 引用计数（类似页表项的 use / accessed 位）
    pinned: bool             # 是否 pin 住（类似「锁定页」/ MLOCK）
    metadata: dict           # 额外元数据（类似页描述符的私有数据）

    def can_evict(self) -> bool:
        return self.ref_count == 0 and not self.pinned
    # can_evict() 类似操作系统的 page_referenced() + PG_locked 检查
```

#### 映射示例

假设 prompt="Hello, my name is Zhiyu"（6 tokens）：

```
hot_cache 内容（简化表示）:
  ┌────────────────────────────────────────────────────────────────────┐
  │ CacheEngineKey                    →  MemoryObj                      │
  ├────────────────────────────────────────────────────────────────────┤
  │ ("deepseek-ai/DeepSeek-R1...",    │  tensor: npu_float16[28, 2,    │
  │  world_size=1, worker_id=0,       │          256, 2, 128]          │
  │  chunk_hash=0xABC123,             │  ref_count: 1                  │
  │  dtype=float16, tags=None)        │  pinned: False                 │
  ├────────────────────────────────────────────────────────────────────┤
  │ ("deepseek-ai/DeepSeek-R1...",    │  tensor: npu_float16[28, 2,    │
  │  world_size=1, worker_id=0,       │          256, 2, 128]          │
  │  chunk_hash=0xDEF456,             │  ref_count: 0                  │
  │  dtype=float16, tags=None)        │  pinned: False                 │
  └────────────────────────────────────────────────────────────────────┘
```

### 5.4 LayerCacheEngineKey：分层扩展（多级页表）

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/utils.py:504`

当启用 `use_layerwise=True` 时，使用 `LayerCacheEngineKey` 将每个 layer 的 KV chunk 分拆为独立条目：

```python
@dataclass(slots=True)
class LayerCacheEngineKey(CacheEngineKey):
    layer_id: int = 0          # ← 按 layer 索引（类似「多级页表索引」）

    def split_layers(self, num_layers):
        for i in range(num_layers):
            yield LayerCacheEngineKey(..., layer_id=i)
```

**类比**：`CacheEngineKey` 相当于一级页表（按 chunk 索引），`LayerCacheEngineKey.layer_id` 相当于二级页表（按 layer 索引）。寻址变为 `(chunk_hash, layer_id) → MemoryObj`。

### 5.5 vLLM slot_mapping：NPU 侧页表

NPU 上的 paged KV cache 由 vLLM 管理，通过 `slot_mapping` 将逻辑位置映射到 NPU paged memory 的具体 slot。LMCache 直接消费这个映射：

**Ascend adapter 传递 slot_mapping**: `/workspace/LMCache-Ascend/lmcache_ascend/integration/vllm/vllm_v1_adapter.py:108`

```python
slot_mapping_npu = slot_mapping.to("npu", non_blocking=True)
engine.store(..., slot_mapping_npu=slot_mapping_npu)
```

**NPU connector 消费 slot_mapping**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/npu_connector/npu_connectors.py:789`

```python
lmc_ops.multi_layer_kv_transfer_310p(
    memory_obj.tensor,           # CPU 页
    kv_cache_pointers,           # NPU 页表指针数组（每一页的基地址）
    slot_mapping[start:end],     # ← 页表项：page_index * block_size + offset
    direction=NPU_to_CPU,        # 传输方向
    ...
)
```

`kv_cache_pointers` 本身就是 vLLM paged KV cache 各 page 的 data pointer 数组，相当于 NPU 侧的**页表基址数组**。`slot_mapping[start:end]` 是**页表项**，指出每个 token 所属的 page index 和 block 内偏移。

### 5.6 物理内存与页面置换

#### 分配器（类物理内存管理器）

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/local_cpu_backend.py:346`

```python
def initialize_allocator(self, ...):
    self.allocator = MixedMemoryAllocator(
        max_size=self.max_local_cpu_size,  # 物理内存上限（类似「最大物理内存」）
        alignment=256,                     # 对齐
        pinned=True,                       # 使用 pinned memory（类似「不可换出」）
        numa_node=self.numa_node,          # NUMA 亲和性
    )
```

#### LRU 页面置换

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/local_cpu_backend.py:489`

`allocate()` 在内存不足时触发 LRU eviction（类似页面置换算法）：

```python
def allocate(self, shape, dtype, eviction=True, busy_loop=False):
    while True:
        try:
            buffer = self.allocator.allocate(shape, dtype)  # 分配物理页
            break
        except MemoryError:
            if not eviction:
                raise
            # ← LRU 页面置换
            evict_keys = self.cache_policy.get_evict_candidates(
                self.hot_cache, num_candidates=1
            )
            if not evict_keys:
                if busy_loop:
                    time.sleep(0.001)  # 忙等待
                    continue
                raise
            self.batched_remove(evict_keys)  # 逐出并释放物理内存
```

**LRU 策略**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/cache_policy/lru.py:68`

```python
def get_evict_candidates(self, cache_dict, num_candidates):
    candidates = []
    for key, mem_obj in cache_dict.items():  # 从最旧（OrderedDict 队首）开始
        if not mem_obj.can_evict():           # 检查是否可以逐出
            continue                          # ref_count>0 或 pinned → 跳过
        candidates.append(key)                 # 选为置换候选
        if len(candidates) >= num_candidates:
            break
    return candidates
```

`can_evict()` 检查 `ref_count == 0 and not pinned`，类似操作系统的 `PageReferenced()` + `PageLocked()` 检查。

### 5.7 类比总结

| 操作系统概念 | vLLM | LMCache |
|------------|------|---------|
| **地址空间** | 每个 request 的 block 空间 | `model_name + world_size + worker_id` |
| **虚拟页号 (VPN)** | `logical_block_number` | `chunk_hash`（内容寻址） |
| **页表** | `block_manager` 内部映射 | `hot_cache: dict[CacheEngineKey → MemoryObj]` |
| **页表项 (PTE)** | `slot_mapping` + block table | `CacheEngineKey` |
| **物理页帧** | NPU paged KV cache slot | CPU pinned memory `MemoryObj.tensor` |
| **物理内存管理器** | vLLM `BlockManager` | `MixedMemoryAllocator` |
| **页面置换算法** | （无，OOM 则失败） | **LRU**（可配置: LFU/FIFO/MRU） |
| **锁定页** | （无） | `MemoryObj.pinned` |
| **引用计数** | （无） | `MemoryObj.ref_count` |
| **多级页表** | （单级） | `LayerCacheEngineKey`（chunk → layer 二级） |
| **TLB/缓存** | （无） | `LocalCPUBackend.hot_cache` 本身就是缓存 |
| **缺页中断** | （无） | `allocate()` 内 `MemoryError → eviction` |
| **页表遍历** | `slot_mapping[token_id]` | `batched_contains()` 顺序扫描后端 |

### 5.8 工作流中的页表操作

#### Lookup（页表遍历）

```
get_num_new_matched_tokens(token_ids)
  → token_database.process_tokens(token_ids)     ← 计算 VPN（chunk_hash）
  → storage_manager.batched_contains(keys)         ← 遍历页表
    → LocalCPUBackend.contains(key)                ← 检查 PTE 是否存在
      → key in self.hot_cache?                     ← TLB 查找
      → MemoryObj.can_evict()?                     ← 页是否有效
```

#### Load（物理页寻址 + 数据加载）

```
retrieve(tokens, ...)
  → batched_get(keys)                             ← 获取页表项对应的物理页
    → LocalCPUBackend.get_blocking(key)            ← 返回 MemoryObj（物理页）
      → hot_cache[key].ref_count_up()              ← 增加引用（类似 get_page()）
  → gpu_connector.batched_to_gpu(objs, ...)        ← 物理页数据搬运
    → multi_layer_kv_transfer(..., slot_mapping)   ← 通过 NPU 页表 scatter
  → memory_obj.ref_count_down()                    ← 释放引用（类似 put_page()）
```

#### Store（物理页分配 + 数据存储 + 页表插入）

```
store(tokens, ...)
  → process_tokens(tokens, make_key=True)          ← 计算 VPN
  → storage_manager.allocate(keys)                 ← 分配物理页
    → LocalCPUBackend.allocate()
      → MixedMemoryAllocator.allocate()            ← 分配 CPU pinned memory
      → (OOM) LRU eviction → retry                 ← 页面置换
  → gpu_connector.batched_from_gpu(objs, ...)      ← NPU→CPU 数据拷贝
  → storage_manager.batched_put(keys, objs)         ← 插入页表
    → LocalCPUBackend.submit_put_task(key, obj)
      → hot_cache[key] = obj                       ← PTE 写入页表
      → obj.ref_count_up(); policy.update_on_put() ← 更新页表元数据
```

---

## 6. Lookup（查询）流程

### 6.1 概述

Lookup 在 vLLM **scheduler 侧**执行，在模型 forward 之前查询 LMCache 中已有多少 prefix tokens 可以复用。

### 6.2 完整函数调用链

```
vLLM Scheduler
  │
  ├── LMCacheConnectorV1.get_num_new_matched_tokens(request, num_computed_tokens)
  │   (vllm/lmcache_connector.py:258)
  │   → self._lmcache_engine.get_num_new_matched_tokens(request, ...)
  │
  ├── LMCacheConnectorV1Impl.get_num_new_matched_tokens()
  │   (vllm_v1_adapter.py:1212)
  │   → self.lookup_client.lookup(token_ids, lookup_id=req_id)
  │   → 保存结果到 self.load_specs[req_id] = LoadSpec(...)
  │   → 返回 need_to_allocate（已缓存的 token 数）
  │
  ├── (vLLM 根据 need_to_allocate 分配 block)
  │
  ├── LMCacheConnectorV1.update_state_after_alloc(request, num_external_tokens)
  │   (vllm_v1_adapter.py:1349)
  │   → self.load_specs[req_id].can_load = True
  │
  └── LMCacheConnectorV1.build_connector_meta(scheduler_output)
      (vllm_v1_adapter.py:1422)
      → 构建 LMCacheConnectorMetadata(requests=[ReqMeta(...)])
```

### 6.3 LookupClient.lookup() 内部

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/lookup_client/lmcache_lookup_client.py:86`

```python
def lookup(self, token_ids, lookup_id=None):
    chunk_hashes = self.token_database.process_tokens(token_ids, make_key=False)
    results = self._send_lookup(chunk_hashes, request_id)
    return min(results)
```

**本地 bypass 模式**（`LMCacheBypassLookupClient`，line 18-99）：在 scheduler 和 worker 同进程时，直接调用 `lmcache_engine.lookup()`。

### 6.4 LMCacheEngine.lookup()

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/cache_engine.py:1050`

```python
def lookup(self, tokens, ...):
    processed = self.token_database.process_tokens(tokens, ...)
    hit_count, _ = self.storage_manager.batched_contains(
        [key for _, _, key in processed]
    )
    return hit_count * self.chunk_size
```

### 6.5 StorageManager.batched_contains()

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/storage_manager.py:877`

```python
def batched_contains(self, keys):
    for backend_name, backend in self.get_active_storage_backends():
        for i, key in enumerate(keys):
            if not backend.contains(key):
                break
        if i > 0:
            return i, {backend_name: keys[:i]}
    return 0, {}
```

### 6.6 LocalCPUBackend.contains()

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/local_cpu_backend.py:118`

```python
def contains(self, key, pin=False):
    if key in self.hot_cache:
        memory_obj = self.hot_cache[key]
        if memory_obj.can_evict():
            return False
        if pin:
            memory_obj.ref_count_up()
            self.keys_in_request.append(key)
        return True
    return False
```

---
## 7. Load（加载）流程

### 7.1 概述

Load 在 vLLM **worker 侧**模型 forward 阶段执行，将 LMCache 中缓存的 KV 从 CPU 拷贝到 NPU paged memory。

### 7.2 完整函数调用链

```
vLLM Worker forward()
  │
  └── LMCacheConnectorV1.start_load_kv(forward_context)
      (vllm/lmcache_connector.py:178)
      → self._lmcache_engine.start_load_kv(forward_context)
      │
      ├── LMCacheAscendConnectorV1Impl.start_load_kv()
      │   (ascend vllm_v1_adapter.py:47)
      │   → self._wait_for_save_done = False
      │   → super().start_load_kv()   # LMCacheConnectorV1Impl.start_load_kv()
      │
      └── LMCacheConnectorV1Impl.start_load_kv()
          (vllm_v1_adapter.py:745)
          → 从 parent 获取 LMCacheConnectorMetadata
          → 对每个 load_spec.can_load=True 的请求：
            → engine.retrieve(tokens, mask, kv_caches, slot_mapping, ...)
```

### 7.3 LMCacheEngine.retrieve()

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/cache_engine.py:754`

```python
def retrieve(self, tokens, mask, kv_caches, slot_mapping, ...):
    # 1. 通过 token_database 获取需要 retrieve 的 chunk key
    processed = self.token_database.process_tokens(tokens, ...)

    # 2. 从存储后端批量获取 CPU MemoryObj
    memory_objs, starts, ends = self._process_tokens_internal(processed)

    # 3. 通过 GPU/NPU Connector 将数据从 CPU 拷贝到 GPU paged memory
    self.gpu_connector.batched_to_gpu(
        memory_objs, starts, ends,
        kv_caches=kv_caches, slot_mapping=slot_mapping, ...
    )

    # 4. 释放 CPU MemoryObj 引用
    for memory_obj in memory_objs:
        memory_obj.ref_count_down()
```

### 7.4 GPU/NPU Connector: CPU → NPU 传输

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/npu_connector/npu_connectors.py:884`

`VLLMPagedMemNPUConnectorV2.batched_to_gpu()`:
```python
def batched_to_gpu(self, memory_objs, starts, ends, kv_caches, slot_mapping, ...):
    # 对每个 chunk，调用传输内核
    for memory_obj, start, end in zip(memory_objs, starts, ends):
        if self.is_310p:
            self.to_gpu_310p(memory_obj, start, end, ...)
        else:
            self.to_gpu(memory_obj, start, end, ...)
```

**`to_gpu()`**（line 731）：使用 `lmc_ops.multi_layer_kv_transfer()` 进行 NPU 内核调用，将 CPU pinned memory 中的 KV 数据通过 slot_mapping 写入 NPU 上的 paged KV cache tensor。

**`to_gpu_310p()`**（line 814）：310P3 专用实现。

### 7.5 Layerwise Load（layerwise 模式）

当启用 `use_layerwise=True` 时，使用 `retrieve_layer()`（`cache_engine.py:902`）以 generator 方式逐层流水线加载：

```
engine.retrieve_layer() → generator:
  yield 1: storage_manager.layerwise_batched_get()  # 为所有层分配 CPU memory
  yield 2: gpu_connector.batched_to_gpu()            # 逐层拷贝到 NPU
  yield 3: ... (下一层)
```

Worker 通过 `wait_for_layer_load(layer_name)`（`vllm_v1_adapter.py:955`）推进 generator。

---

## 8. Store（存储）流程

### 8.1 概述

Store 在 vLLM **worker 侧** forward 完成后执行，将新计算的 KV cache 从 NPU paged memory 拷贝到 CPU pinned memory 并存入存储后端。

### 8.2 非 Layerwise 模式（默认）

```
vLLM Worker forward() 完成
  │
  └── LMCacheConnectorV1.wait_for_save()
      (vllm/lmcache_connector.py:218)
      → self._lmcache_engine.wait_for_save()
      │
      ├── LMCacheAscendConnectorV1Impl.wait_for_save()
      │   (ascend vllm_v1_adapter.py:53)
      │   → 创建 torch.npu.Event() 用于顺序同步
      │   → 将 slot_mapping 拷贝到 NPU store_stream
      │   → 对每个 save_spec.can_save=True 的请求：
      │     engine.store(tokens, ..., ordering_event=event, slot_mapping_npu=...)
      │
      └── AscendLMCacheEngine.store()
          (ascend cache_engine.py:449)
          → 若 async_store=True：enqueue 到后台 worker 线程
          → 若 async_store=False：直接调用 _run_store_pipeline()
```

### 8.3 AscendLMCacheEngine._run_store_pipeline()

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/cache_engine.py:178`

```
_run_store_pipeline(tokens, mask, kv_caches, slot_mapping, ...)
  │
  ├── 1. token_database.process_tokens(tokens, make_key=True)
  │    → [(start_0, end_0, key_0), (start_1, end_1, key_1), ...]
  │
  ├── 2. storage_manager.allocate(keys, shapes, dtypes)
  │    → 在 LocalCPUBackend 的 allocator 中分配 CPU pinned memory
  │    → 若内存不足，触发 LRU eviction
  │
  ├── 3. gpu_connector.batched_from_gpu(memory_objs, starts, ends, ...)
  │    → 使用 lmc_ops.multi_layer_kv_transfer() 将 NPU paged KV 拷贝到 CPU MemoryObj
  │    → 使用 NPU store_stream + ordering_event 保证顺序
  │
  └── 4. storage_manager.batched_put(keys, memory_objs)
       → LocalCPUBackend.batched_submit_put_task(keys, memory_objs)
         → 对每个 key: hot_cache[key] = memory_obj
         → 更新 LRU policy
         → 发送 ADMIT 消息给 controller（若有）
       → 其他后端（disk/remote）异步拷贝
```

### 8.4 GPU/NPU Connector: NPU → CPU 传输

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/npu_connector/npu_connectors.py:1075`

`VLLMPagedMemNPUConnectorV2.batched_from_gpu()`:
```python
def batched_from_gpu(self, memory_objs, starts, ends, slot_mapping, ...):
    # 使用 no_sync=True 批量提交，最后单次 sync 减少开销
    for memory_obj, start, end in zip(memory_objs, starts, ends):
        self.from_gpu(memory_obj, start, end, slot_mapping=slot_mapping,
                      stream=self.store_stream, ...)
    # 同步 NPU stream
    self.store_stream.synchronize()
```

**`from_gpu()`**（line 789）：
```python
def from_gpu(self, memory_obj, start, end, slot_mapping, stream=None, ...):
    lmc_ops.multi_layer_kv_transfer_310p(
        memory_obj.tensor,         # CPU destination tensor
        kv_cache_pointers,         # NPU paged KV cache pointers
        slot_mapping[start:end],   # block→slot mapping
        self.kvcaches[0].device,   # NPU device
        self.page_buffer_size,
        direction_flag=0,          # 0 = GPU→CPU
        self.use_mla,
        self.num_kv_head, self.head_size, self.block_size,
        self.kv_format.value,
    )
```

`direction_flag=0` 表示 GPU→CPU（store），`direction_flag=1` 表示 CPU→GPU（load）。

### 8.5 异步 Store（Ascend 特有）

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/cache_engine.py:449`

```python
def store(self, tokens, ...):
    if self.async_store:
        # 将 store 请求入队到后台 worker 线程
        self._async_store_queue.put((tokens, mask, kv_caches, slot_mapping, ...))
        # 记录 pending request ID 用于后续查询完成状态
        for req_id in ... :
            self._pending_store_requests[req_id] = ...
        return  # 不阻塞！
    else:
        self._run_store_pipeline(tokens, ...)
```

后台 worker 线程（`_store_worker_loop`，line 136）从队列取出任务并调用 `_run_store_pipeline()`。`get_finished_stores()`（line 343）返回已完成 store 的 request ID 列表。

---

## 9. 存储后端

### 9.1 StorageManager

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/storage_manager.py:215`

`StorageManager` 维护一个 `OrderedDict` 的存储后端（按优先级排序），负责统一调度。

#### CreateStorageBackends（后端创建）

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/__init__.py:113`

后端按优先级注册到 `OrderedDict`：

| 优先级 | 后端 | 条件 | 用途 |
|--------|------|------|------|
| 1 | `PDBackend` | `config.enable_pd` | 预填充-解码分离传输 |
| 2 | `LocalCPUBackend` | `max_local_cpu_size > 0` | CPU 热缓存 + 内存分配器 |
| 3 | `P2PBackend` | `config.enable_p2p` | 跨节点 NPU 直连传输 |
| 4 | `NixlStorageBackend` | NVIDIA NIXL 启用 | NVIDIA IXX 网络 |
| 5 | `LocalDiskBackend` | 指定 `local_disk` 路径 | 磁盘文件缓存 |
| 6 | `GdsBackend` | 指定 `gds_path` | GPU Direct Storage |
| 7 | `RemoteBackend` | 指定 `remote_url` | 远程 LMCache 服务器 |
| 8 | Plugins | `storage_plugins` 配置 | 动态外部后端 |

#### 关键方法

| 方法 | 行号 | 功能 |
|------|------|------|
| `contains(keys)` | 877 | 前缀匹配，连续检查各后端 |
| `get(key, ...)` | 429 | 顺序扫描后端，首次命中返回；remote/disk 命中时写回 CPU |
| `batched_get(keys, ...)` | 474 | 批量 get |
| `allocate(keys, shapes, ...)` | 336 | 在 allocator_backend 中分配内存 |
| `batched_put(keys, memory_objs)` | 378 | 将 MemoryObj 写入所有后端 |
| `async_lookup_and_prefetch()` | 631 | 异步预取，逐 tier 流水线加载 |

### 9.2 LocalCPUBackend（CPU 热缓存）

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/local_cpu_backend.py:38`

#### 核心数据结构

```python
class LocalCPUBackend(AllocatorBackendInterface):
    def __init__(self, ...):
        self.hot_cache: OrderedDict = cache_policy.init_mutable_mapping()
        # OrderedDict[CacheEngineKey, MemoryObj]
        # key: 按 LRU 顺序排列（最近使用在末尾）

        self.cpu_lock = threading.Lock()
        self.keys_in_request: List[CacheEngineKey] = []
```

#### 关键方法

| 方法 | 行号 | 说明 |
|------|------|------|
| `contains(key, pin)` | 118 | 检查 hot_cache，可选 pin 住 chunk |
| `submit_put_task(key, memory_obj)` | 141 | 将 kv 加入 hot_cache，更新 LRU，发送 ADMIT |
| `batched_submit_put_task(keys, objs)` | 180 | 批量 put |
| `get_blocking(key)` | 202 | 从 hot_cache 获取，ref_count_up |
| `allocate(shape, dtype, ...)` | 489 | 分配 CPU 内存，不足时触发 evict |
| `batched_allocate(batch_size, ...)` | 592 | 批量分配 |
| `remove(key)` | 265 | 从 hot_cache 移除，发送 EVICT |
| `clear()` | 778 | 清空所有可 evict 条目 |

#### CPU 内存分配（line 346-438）

```python
def initialize_allocator(self, ...):
    if self.use_p2p:
        self.allocator = PagedCpuGpuMemoryAllocator(...)
    else:
        self.allocator = MixedMemoryAllocator(
            max_size=self.max_local_cpu_size,
            alignment=256,
            pinned=self.pin_memory,
            numa_node=self.numa_node,
        )
```

分配失败时触发 **eviction loop**（line 547-561）：
```python
while True:
    try:
        buffer = self.allocator.allocate(shape, dtype)
        break
    except MemoryError:
        evict_keys = self.cache_policy.get_evict_candidates(
            self.hot_cache, num_candidates=1
        )
        if not evict_keys:
            raise
        self.batched_remove(evict_keys)
```

#### 引用计数与 Pin

`MemoryObj`（`/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/memory_management.py`）：
- `ref_count_up()` / `ref_count_down()`：引用计数，减到 0 时释放
- `pin()` / `unpin()`：pin 住的 chunk 不可被 evict
- `can_evict()`：检查是否可以被 evict（`ref_count == 0 and not pinned`）

### 9.3 LRU 淘汰策略

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/cache_policy/lru.py:16`

```python
class LRUCachePolicy(CachePolicy):
    def init_mutable_mapping(self):
        return OrderedDict()  # 插入顺序 = 访问顺序

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)  # 移到末尾 = 最近使用

    def get_evict_candidates(self, cache_dict, num_candidates):
        candidates = []
        for key, mem_obj in cache_dict.items():  # 从前（最旧）开始遍历
            if not mem_obj.can_evict():
                continue  # 跳过被 pin 或引用中的
            candidates.append(key)
            if len(candidates) >= num_candidates:
                break
        return candidates
```

其他策略：FIFO（`fifo.py`）、LFU（`lfu.py`，基于 `sortedcontainers.SortedDict`）、MRU（`mru.py`，反向迭代）。

### 9.4 后端 Dispatch 策略

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/storage_backend/storage_manager.py:1103`

```python
def get_active_storage_backends(self, ...):
    for backend_name, backend in self.storage_backends.items():
        if self._freeze and backend_name != "LocalCPUBackend":
            continue                    # freeze 模式：只用 CPU
        if backend_name in self._bypassed_backends:
            continue                    # 健康检查失败的跳过
        if location and backend_name != location:
            continue                    # 指定位置的精确匹配
        yield backend_name, backend
```

**Lookup 写回策略**（line 429 get 方法）：从 disk/remote 命中后，数据写回到 `LocalCPUBackend`（hot cache），后续访问更快。

---

## 10. GPU/NPU Connector

### 10.1 接口层级

```
GPUConnectorInterface（抽象接口）
  /usr/local/.../lmcache/v1/gpu_connector/gpu_connectors.py:34
  │
  ├── to_gpu(memory_obj, start, end, ...)       CPU → GPU（单 chunk）
  ├── from_gpu(memory_obj, start, end, ...)     GPU → CPU（单 chunk）
  ├── batched_to_gpu(obs, starts, ends, ...)    批量 CPU → GPU
  └── batched_from_gpu(obs, starts, ends, ...)  批量 GPU → CPU
```

### 10.2 Ascend NPU Connector 实现

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/npu_connector/npu_connectors.py:423`

#### `VLLMPagedMemNPUConnectorV2`（非 layerwise 默认实现）

| 方法 | 行号 | 说明 |
|------|------|------|
| `_initialize_pointers()` | 495 | 检测 kv_format，提取 data pointer |
| `to_gpu(memory_obj, start, end)` | 731 | CPU→NPU，调用 `multi_layer_kv_transfer` |
| `from_gpu(memory_obj, start, end)` | 789 | NPU→CPU，使用 NPU store_stream |
| `batched_to_gpu(obs, starts, ends)` | 884 | 批量 CPU→NPU |
| `batched_from_gpu(obs, starts, ends)` | 1075 | 批量 NPU→CPU（no_sync=true，最后一次性 sync） |
| `to_gpu_310p(memory_obj, ...)` | 814 | 310P3 专用实现 |
| `from_gpu_310p(memory_obj, ...)` | 846 | 310P3 专用实现 |

#### 核心传输函数

`multi_layer_kv_transfer_310p`（通过 `lmcache_ascend.c_ops` Python 绑定调用 C++ Ascend 内核）:

```python
lmc_ops.multi_layer_kv_transfer_310p(
    memory_obj.tensor,           # CPU tensor (destination/source)
    kv_cache_pointers,           # NPU paged KV cache pointer 数组
    slot_mapping[start:end],     # page→slot 映射
    self.kvcaches[0].device,     # NPU device
    self.page_buffer_size,       # page buffer size
    direction_flag,              # 0=GPU→CPU (store), 1=CPU→GPU (load)
    self.use_mla,                # 是否 MLA
    self.num_kv_head,            # KV head 数
    self.head_size,              # head 维度
    self.block_size,             # block size
    self.kv_format.value,        # KV format enum
)
```

`direction_flag` 控制数据传输方向：
- **0**: GPU→CPU（from_gpu，store 方向）
- **1**: CPU→GPU（to_gpu，load 方向）

### 10.3 KV Format 检测

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/kv_format.py:92`

```python
class KVCacheFormat(IntEnum):
    UNDEFINED = 0       # 未检测
    MERGED_KV = 1       # K+V 合并 [2, num_blocks, block_size, num_heads, head_dim]
    SEPARATE_KV = 2     # K/V 分离 (K_tensor, V_tensor)
    MLA_KV = 3          # MLA 格式 (k_cache, v_cache)
    DSA_KV = 4          # DSA 稀疏注意力
```

`detect(kv_caches)`（line 92-159）：根据 tensor tuple 长度、shape、ninstances 自动检测。

---

## 11. Ascend 适配层

### 11.1 Patch 机制

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/__init__.py`

通过 monkey-patch 替换上游 LMCache 的 CUDA 实现为 Ascend NPU 实现。Patch 在 `import lmcache_ascend` 时自动执行（line 532-581）：

| 序号 | Patch 函数 | 行号 | 替换内容 |
|------|-----------|------|----------|
| 1 | `_patch_config()` | 28 | 添加 Ascend 特有配置项（p2p_use_npu, store_async 等） |
| 2 | `_patch_ops()` | 224 | 将 `lmcache.c_ops` 替换为 `lmcache_ascend.c_ops` |
| 3 | `_patch_gpu_connector()` | 317 | 替换 `CreateGPUConnector` → `CreateNPUConnector` |
| 4 | `_patch_vllm_v1_adapter()` | 379 | 替换 `LMCacheConnectorV1Impl` → `LMCacheAscendConnectorV1Impl` |
| 5 | `_patch_cache_engine()` | 401 | 替换 `LMCacheEngine` → `AscendLMCacheEngine` |
| 6 | `_patch_storage_backend_init()` | 249 | 替换 `CreateStorageBackends` |
| 7 | `_patch_transfer_channel()` | 271 | 替换 `get_correct_device` 返回 NPU |
| 8 | `_patch_cacheblend()` | 282 | 替换 `LMCBlenderBuilder` |
| 9 | `_patch_multi_process()` | 292 | 替换 `CudaIPCWrapper` → `AscendIPCWrapper` |
| 10 | `_patch_kv_layer_group()` | 302 | 替换 `KVLayerGroupsManager.build_kv_layer_groups` |
| 11 | `_patch_get_vllm_torch_dev()` | 362 | 替换 `torch.cuda` → `torch.npu` |
| 12 | `_patch_hash_token()` | 420 | OpenEuler 非确定性 hash 修复 |
| 13 | `_patch_lookup_client()` | 440 | 替换 `LMCacheLookupClient.lookup` |
| 14 | `_patch_sys_detection()` | 454 | 修复 NUMA 检测 |
| 15 | `_patch_rpc_utils()` | 499 | 缩短 ZMQ socket 路径 |

### 11.2 AscendLMCacheEngine（异步 Store）

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/cache_engine.py:70`

继承 `LMCacheEngine`，主要增强：

```python
class AscendLMCacheEngine(LMCacheEngine):
    def __init__(self, ...):
        super().__init__(...)
        self._async_store_queue = queue.Queue()
        self._pending_store_requests = {}
        self._store_thread = None

    def _ensure_store_worker(self):     # line 113
        # 在后台线程中启动 _store_worker_loop
        self._store_thread = threading.Thread(target=self._store_worker_loop, ...)
        self._store_thread.start()

    def _store_worker_loop(self):       # line 136
        while True:
            req = self._async_store_queue.get()
            self._run_store_pipeline(*req)
            self._pending_store_requests[req_id] = True

    def store(self, ...):               # line 449
        if self.async_store:
            self._async_store_queue.put((...))
            return  # 非阻塞
        return self._run_store_pipeline(...)  # 阻塞

    def get_finished_stores(self):      # line 343
        # 返回已完成 store 的 request ID 列表
        return [rid for rid in self._pending_store_requests if ...]
```

### 11.3 LMCacheAscendConnectorV1Impl（NPU Stream 同步）

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/integration/vllm/vllm_v1_adapter.py:32`

```python
class LMCacheAscendConnectorV1Impl(LMCacheConnectorV1Impl):
    def wait_for_save(self, ...):       # line 53
        # 对每个待保存请求：
        for req_id in save_requests:
            # 1. 创建 NPU event 用于同步
            ordering_event = torch.npu.Event()

            # 2. 将 slot_mapping 拷贝到 NPU store_stream
            slot_mapping_npu = slot_mapping.to("npu", non_blocking=True)
            store_stream.record_event(ordering_event)

            # 3. 调用 engine.store() 传入 event 和 NPU slot_mapping
            self._manager.engine.store(
                tokens=tokens,
                ordering_event=ordering_event,    # ← NPU event
                slot_mapping_npu=slot_mapping_npu, # ← NPU tensor
                ...
            )
```

### 11.4 CreateNPUConnector（NPU Connector 工厂）

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/npu_connector/__init__.py:35`

```python
def CreateNPUConnector(config, metadata, engine, layout_hints=None):
    num_gpus = torch.npu.device_count()
    local_rank = metadata.worker_id % num_gpus
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    if engine == EngineType.VLLM:
        if config.use_layerwise:
            if config.enable_blending:
                return VLLMBufferLayerwiseNPUConnector(...)
            return VLLMPagedMemLayerwiseNPUConnector(...)
        return VLLMPagedMemNPUConnectorV2(...)  # ← 默认路径

    elif engine == EngineType.SGLANG:
        ...
```

---

## 12. 完整函数调用链总结

### 初始化

```
LLM(model, kv_transfer_config=...)
  → LLMEngine.from_engine_args()
    → EngineCoreClient.make_client()
      → SyncMPClient.__init__()
        → KVConnectorFactory.create_connector()
          → import lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1
            → import lmcache_ascend → 执行所有 _patch_*()
              → LMCacheAscendConnectorV1Dynamic.__init__(vllm_config, role)
                → LMCacheConnectorV1Dynamic.__init__()
                  → LMCacheConnectorV1.__init__()
                    → LMCacheConnectorV1Impl.__init__(vllm_config, role, self)
                      → LMCacheManager.__init__()
                        → LMCacheEngineBuilder.get_or_create()
                          → AscendLMCacheEngine.__init__()
        → register_kv_caches(kv_caches)
          → LMCacheConnectorV1Impl.register_kv_caches()
            → self._manager.post_init()
              → engine.post_init()
                → StorageManager.__init__()
```

### Lookup（查询）

```
vLLM Scheduler
  → LMCacheConnectorV1.get_num_new_matched_tokens(request, num_computed_tokens)
    → LMCacheConnectorV1Impl.get_num_new_matched_tokens() [vllm_v1_adapter.py:1212]
      → LookupClient.lookup(token_ids, lookup_id=req_id)
        → TokenDatabase.process_tokens(token_ids) → chunk 哈希列表
        → 发送哈希到各 rank
          → LMCacheEngine.lookup(tokens) [cache_engine.py:1050]
            → token_database.process_tokens() → (start, end, CacheEngineKey)
            → storage_manager.batched_contains(keys) [storage_manager.py:877]
              → LocalCPUBackend.contains(key) [local_cpu_backend.py:118]
                → key in hot_cache dict? → MemoryObj.can_evict()? → return True/False
      → 返回匹配的 chunk 数
```

### Load（加载）

```
vLLM Worker forward()
  → LMCacheConnectorV1.start_load_kv(forward_context)
    → LMCacheAscendConnectorV1Impl.start_load_kv() [ascend vllm_v1_adapter.py:47]
    → LMCacheConnectorV1Impl.start_load_kv() [vllm_v1_adapter.py:745]
      → engine.retrieve(tokens, mask, kv_caches, slot_mapping) [cache_engine.py:754]
        → token_database.process_tokens() → 需要 retrieve 的 chunk key
        → storage_manager.batched_get(keys) [storage_manager.py:474]
          → LocalCPUBackend.get_blocking(key) → MemoryObj [local_cpu_backend.py:202]
        → gpu_connector.batched_to_gpu(memory_objs, starts, ends, ...)
          → VLLMPagedMemNPUConnectorV2.batched_to_gpu() [npu_connectors.py:884]
            → lmc_ops.multi_layer_kv_transfer_310p(cpu_tensor, npu_ptr, slot_mapping,
                                                    direction=CPU_to_NPU)
        → memory_obj.ref_count_down()
```

### Store（存储）

```
vLLM Worker forward() 完成
  → LMCacheConnectorV1.wait_for_save()
    → LMCacheAscendConnectorV1Impl.wait_for_save() [ascend vllm_v1_adapter.py:53]
      → 创建 NPU event + 将 slot_mapping 拷贝到 NPU
      → engine.store(tokens, mask, kv_caches, slot_mapping, ordering_event, ...)
        → AscendLMCacheEngine.store() [ascend cache_engine.py:449]
          → (若 async) enqueue 到后台 worker 线程
          → _run_store_pipeline() [ascend cache_engine.py:178]
            → token_database.process_tokens() → (start, end, CacheEngineKey)
            → storage_manager.allocate(keys, ...) → CPU MemoryObj
              → LocalCPUBackend.allocate() → MixedMemoryAllocator.allocate()
                → (若不足) LRU eviction loop
            → gpu_connector.batched_from_gpu(memory_objs, starts, ends, ...)
              → VLLMPagedMemNPUConnectorV2.batched_from_gpu() [npu_connectors.py:1075]
                → lmc_ops.multi_layer_kv_transfer_310p(cpu_tensor, npu_ptr, slot_mapping,
                                                        direction=NPU_to_CPU)
            → storage_manager.batched_put(keys, memory_objs) [storage_manager.py:378]
              → LocalCPUBackend.batched_submit_put_task(keys, objs) [local_cpu_backend.py:180]
                → hot_cache[key] = memory_obj（ref_count_up, LRU update）
                → BatchedMessageSender.send(ADMIT)
```

### 数据流图示

```
                      NPU Paged KV Cache
                             │
              ┌──────────────┴──────────────┐
              │  store (from_gpu)            │  load (to_gpu)
              │  direction=NPU→CPU           │  direction=CPU→NPU
              ▼                              ▼
     ┌────────────────┐           ┌────────────────┐
     │  CPU MemoryObj │◄─────────►│  CPU MemoryObj │
     │ (pinned memory)│           │ (pinned memory)│
     └───────┬────────┘           └────────┬───────┘
             │                             │
             ▼                             ▼
     ┌────────────────┐           ┌────────────────┐
     │ StorageManager │           │ StorageManager │
     │ batched_put()  │           │ batched_get()  │
     └───────┬────────┘           └────────┬───────┘
             │                             │
             ▼                             ▼
     ┌─────────────────────────────────────────┐
     │          LocalCPUBackend                 │
     │     hot_cache: OrderedDict               │
     │     {CacheEngineKey: MemoryObj, ...}     │
     │                                          │
     │     LRU eviction → MixedMemoryAllocator  │
     └──────────────────────────────────────────┘
```

---

## 参考

- 测试脚本: `/workspace/kvcache-dev/deepseek-r1-distill-qwen1-5b-lmcache.py`
- LMCache 源码: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/`
- LMCache-Ascend 源码: `/workspace/LMCache-Ascend/lmcache_ascend/`
- vLLM connector: `/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py`
