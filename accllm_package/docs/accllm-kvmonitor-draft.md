# AccLLM KVMonitor 设计方案草案

## KV Cache 加密存储设计

> 目标：所有写入 CPU DRAM 的 KV cache 均加密存储，NPU 加载时解密。
> 密钥仅在 NPU 侧管理，CPU 不可知。

---

## 目录

1. [背景与约束](#1-背景与约束)
2. [现有数据流分析](#2-现有数据流分析)
3. [方案讨论](#3-方案讨论)
   - 3.1 [方案 A：LMCacheEngine 层加解密](#31-方案-almcacheengine-层加解密)
   - 3.2 [方案 B：Storage Backend 层加密后端](#32-方案-bstorage-backend-层加密后端)
   - 3.3 [方案 C：GPU/NPU Connector 层加解密（最终选择）](#33-方案-cgpunpu-connector-层加解密最终选择)
   - 3.4 [方案 D：MemoryObj 级别透明加解密](#34-方案-dmemoryobj-级别透明加解密)
4. [选定方案详细设计](#4-选定方案详细设计)
   - 4.1 [数据流改造](#41-数据流改造)
   - 4.2 [代码改动](#42-代码改动)
   - 4.3 [密钥管理](#43-密钥管理)
   - 4.4 [性能分析](#44-性能分析)
   - 4.5 [流水线优化](#45-流水线优化)
5. [验证方案](#5-验证方案)
6. [待确认问题](#6-待确认问题)

---

## 1. 背景与约束

### 安全需求

- CPU DRAM 上的 KV cache 必须以 **密文** 形态存储
- NPU 加载时需要 **解密** 为明文用于 attention 计算
- NPU 上的 paged KV cache 始终为 **明文**
- **密钥不能离开 NPU**（不在 CPU 内存中出现）

### 性能需求

- 加解密在 NPU 上执行，利用 NPU 计算单元
- 尽量减少额外的 DMA 拷贝次数
- 不能阻塞 NPU 计算流水线

### 现有条件

- NPU 解密算子：`torch_npu.aes_ctr_encrypt(tensor, key) → tensor`
- AES-CTR 模式，加解密为同一操作（XOR with keystream）
- LMCache v0.4.2 + LMCache-Ascend v0.4.4.dev0 + vLLM 0.18.0

---

## 2. 现有数据流分析

### Store 路径（NPU → CPU）

```
NPU paged KV cache
  │
  ├── from_gpu()          (npu_connectors.py:789)
  │   ├── multi_layer_kv_transfer()     → CPU memory_obj.tensor（明文）
  │   └── fused_multi_layer_kv_transfer() → CPU memory_obj.tensor（明文）
  │
  ├── from_gpu_310p()     (npu_connectors.py:675)
  │   ├── multi_layer_kv_transfer_310p() → NPU tmp_gpu_buffer（明文）
  │   └── memory_obj.tensor.copy_(tmp_gpu_buffer)  → CPU（明文）
  │
  └── batched_from_gpu()  (npu_connectors.py:1075)
      └── 循环调用 from_gpu() / from_gpu_310p()
```

### Load 路径（CPU → NPU）

```
CPU memory_obj.tensor
  │
  ├── to_gpu()            (npu_connectors.py:731)
  │   └── multi_layer_kv_transfer(memory_obj.tensor, ...) → NPU paged（明文）
  │
  ├── to_gpu_310p()       (npu_connectors.py:610)
  │   ├── tmp_gpu_buffer.copy_(memory_obj.tensor)  → NPU（明文）
  │   └── multi_layer_kv_transfer_310p(tmp_gpu_buffer, ...) → NPU paged（明文）
  │
  └── batched_to_gpu()    (npu_connectors.py:884)
      └── 循环调用 to_gpu() / to_gpu_310p()
```

### 加密介入点

```
Store:  NPU paged → c_ops kernel → [=== 在此加密 ===] → CPU memory_obj.tensor
Load:   CPU memory_obj.tensor → [=== 在此解密 ===] → c_ops kernel → NPU paged
```

**关键**：加密必须在 `memory_obj.tensor.copy_()` 之前（Store）、`memory_obj.tensor` 被 c_ops 读取之前（Load），且操作在 NPU tensor 上完成。

---

## 3. 方案讨论

### 3.1 方案 A：LMCacheEngine 层加解密

**思路**：在 `LMCacheEngine.store()` 和 `LMCacheEngine.retrieve()` 中，对 CPU MemoryObj 的 tensor 进行 Python 层加解密。

```
store() (cache_engine.py:363):
  gpu_connector.batched_from_gpu() → memory_objs（CPU 明文）
  for obj in memory_objs:
      encrypt_inplace(obj.tensor)          # ← Python 层加密
  storage_manager.batched_put(keys, objs)

retrieve() (cache_engine.py:754):
  storage_manager.batched_get(keys) → memory_objs（CPU 密文）
  for obj in memory_objs:
      decrypt_inplace(obj.tensor)          # ← Python 层解密
  gpu_connector.batched_to_gpu(memory_objs, ...)
```

| 维度 | 评估 |
|------|------|
| 改动范围 | 2 个函数，~10 行，集中在 `cache_engine.py` |
| 覆盖所有后端 | ✅ 对所有 backend（CPU/disk/remote）生效 |
| **密钥位置** | ❌ **CPU 内存**（密钥在 Python 层传入） |
| **CPU 可见明文** | ❌ **是**（`memory_obj.tensor` 在 Python 层可读可写） |
| 性能 | ❌ Python 层逐 tensor 遍历，非 NPU 计算 |

**结论**：不符合密钥不出 NPU、CPU 不可信的安全约束，**淘汰**。

---

### 3.2 方案 B：Storage Backend 层加密后端

**思路**：创建 `EncryptedCPUBackend` 包装 `LocalCPUBackend`，在 `submit_put_task()` 时加密、`get_blocking()` 时解密。

```python
class EncryptedCPUBackend(AllocatorBackendInterface):
    def __init__(self, inner: LocalCPUBackend):
        self.inner = inner

    def submit_put_task(self, key, memory_obj):
        encrypted_obj = self._encrypt(memory_obj)   # 加密 tensor
        self.inner.submit_put_task(key, encrypted_obj)

    def get_blocking(self, key):
        obj = self.inner.get_blocking(key)
        return self._decrypt(obj)                   # 解密 tensor
```

| 维度 | 评估 |
|------|------|
| 关注点分离 | ✅ 加密逻辑独立，不侵入 Connector 或 Engine |
| 改动范围 | 新增 1 个文件 + 修改 `CreateStorageBackends()` |
| **密钥位置** | ❌ 仍在 backend 层，属 **CPU 侧** |
| **CPU 可见明文** | ❌ 是（加密前/解密后 tensor 在 Python 层） |
| 覆盖所有后端 | ❌ 每个后端需要单独包装 |
| 工作量 | ❌ 需要实现完整 `AllocatorBackendInterface` 接口 |

**结论**：关注点分离设计优秀，但密钥管理和 CPU 明文暴露问题未解决，**淘汰**。

---

### 3.3 方案 C：GPU/NPU Connector 层加解密（最终选择）

**思路**：修改 `VLLMPagedMemNPUConnectorV2` 的 `from_gpu()` / `to_gpu()` 系列方法，引入 **NPU staging buffer**，在数据离开 NPU 前加密、到达 NPU 后解密。

```
Store:
  NPU paged → c_ops → NPU staging buffer（明文, 连续排布）
                       → aes_ctr_encrypt() on NPU（密文）
                       → .copy_() to CPU（D2H, 密文）

Load:
  CPU → .copy_() to NPU staging buffer（H2D, 密文）
        → aes_ctr_encrypt() on NPU（解密, 明文）
        → c_ops → NPU paged（按 slot_mapping 散列）
```

| 维度 | 评估 |
|------|------|
| **密钥位置** | ✅ **NPU tensor**，永不 `.cpu()` |
| **CPU 可见明文** | ✅ **否**（加密在 NPU 上完成后再 D2H） |
| 改动范围 | 1 个文件 `npu_connectors.py`，~50 行 |
| 覆盖后端 | ✅ 对所有 backend（CPU/disk/remote）透明生效 |
| 批量路径 | ✅ `batched_from/to_gpu()` 自动继承 |
| 性能 | 多一次 staging 拷贝（NPU↔NPU），加解密为 NPU element-wise |
| 额外 NPU 显存 | 1 个 staging buffer，与最大 chunk 等大（~256KB） |

**结论**：满足全部安全约束，改动集中，**选定为最终方案**。

---

### 3.4 方案 D：MemoryObj 级别透明加解密

**思路**：修改 `MemoryObj` 类，setter 加密、getter 解密。

```python
class EncryptedMemoryObj:
    @property
    def tensor(self):
        return decrypt(self.inner.tensor)

    @tensor.setter
    def tensor(self, value):
        self.inner.tensor = encrypt(value)
```

| 维度 | 评估 |
|------|------|
| 透明性 | ✅ 调用方完全无感知 |
| 改动范围 | 2~3 个文件 |
| **性能** | ❌ Python property 每次读取都解密，开销极大 |
| **密钥位置** | ❌ MemoryObj 在 CPU 侧，密钥在 Python 层 |
| **CPU 可见明文** | ❌ 解密后的 tensor 仍在 CPU |
| 批量路径 | ❌ 每个访问点都需适配 |

**结论**：性能和安全均不达标，**淘汰**。

---

### 3.5 方案对比总结

| 维度 | A: Engine 层 | B: Backend | **C: Connector（选定）** | D: MemoryObj |
|------|:-----------:|:----------:|:-----------------------:|:------------:|
| 密钥在 NPU | ❌ | ❌ | **✅** | ❌ |
| CPU 不可见明文 | ❌ | ❌ | **✅** | ❌ |
| 改动范围 | 小 | 中 | **中（1 文件）** | 小 |
| 覆盖所有后端 | ✅ | ❌ | **✅** | ✅ |
| 额外 DMA | 0 次 | 0 次 | **+1 次 staging** | 0 次 |
| 维护成本 | 低 | 中 | **低** | 高 |

---

## 4. 选定方案详细设计

### 4.1 数据流改造

#### Store 路径改造后

```
from_gpu() / from_gpu_310p():

  NPU paged KV cache
    │
    │  multi_layer_kv_transfer*()
    ▼
  NPU staging buffer（明文, 连续布局）
    │
    │  _aes_ctr_transform() ← 使用 torch_npu.aes_ctr_encrypt()
    ▼
  NPU staging buffer（密文）
    │
    │  .copy_(non_blocking=True)
    ▼
  CPU memory_obj.tensor（密文）
    │
    │  store_stream.synchronize()
    ▼
  storage_manager.batched_put()
```

#### Load 路径改造后

```
to_gpu() / to_gpu_310p():

  CPU memory_obj.tensor（密文）
    │
    │  .copy_(non_blocking=True)
    ▼
  NPU staging buffer（密文）
    │
    │  _aes_ctr_transform() ← 解密
    ▼
  NPU staging buffer（明文）
    │
    │  multi_layer_kv_transfer*()
    ▼
  NPU paged KV cache（明文）
```

### 4.2 代码改动

**唯一修改文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/npu_connector/npu_connectors.py`

#### 4.2.1 VLLMPagedMemNPUConnectorV2 新增成员和方法

```python
# 在 __init__ 末尾（现有所有属性初始化之后）添加:
self._encryption_key: Optional[torch.Tensor] = None
self._npu_staging: Optional[torch.Tensor] = None
self._encryption_enabled = True  # 可通过配置关闭
```

```python
def _ensure_staging(self, shape: torch.Size, dtype: torch.dtype) -> torch.Tensor:
    """获取或创建 NPU staging buffer。"""
    if self._npu_staging is None or self._npu_staging.shape != shape:
        self._npu_staging = torch.empty(shape, dtype=dtype, device=self.kvcaches_device)
    return self._npu_staging
```

```python
def _init_encryption_key(self) -> None:
    """在 NPU 上生成 256 位密钥，永不离开 NPU。"""
    if self._encryption_key is not None:
        return
    self._encryption_key = torch.npu.randint(
        0, 256, (32,), dtype=torch.uint8, device=self.kvcaches_device
    )
```

```python
def _aes_ctr_transform(self, tensor: torch.Tensor) -> None:
    """对 NPU tensor 执行 AES-CTR 加解密（就地）。

    AES-CTR 模式下加解密为同一 XOR 操作，调用一次函数即可。
    tensor: NPU device tensor，就地修改。
    """
    if not self._encryption_enabled:
        return
    torch_npu.aes_ctr_encrypt(tensor, self._encryption_key)
```

#### 4.2.2 `from_gpu()` 改造（Store，通用路径）

```python
def from_gpu(self, memory_obj, start, end, **kwargs):
    assert memory_obj.tensor is not None

    with torch.npu.stream(self.store_stream):
        self.initialize_kvcaches_ptr(**kwargs)

    assert self.kvcaches is not None, ...

    # slot_mapping 处理（与原有逻辑完全一致）
    if "slot_mapping_npu" in kwargs:
        slot_mapping = kwargs["slot_mapping_npu"]
    elif "slot_mapping" in kwargs:
        slot_mapping = kwargs["slot_mapping"]
        if slot_mapping.device.type != "npu":
            with torch.npu.stream(self.store_stream):
                slot_mapping = slot_mapping.to(self.kvcaches_device, non_blocking=True)
    else:
        raise ValueError(...)

    with torch.npu.stream(self.store_stream):
        kv_cache_pointers = self._initialize_pointers(self.kvcaches)

    with torch.npu.stream(self.store_stream):
        staging = self._ensure_staging(memory_obj.tensor.size(), memory_obj.tensor.dtype)
        self._init_encryption_key()

        if self.gpu_buffer is None or end - start != self.gpu_buffer.shape[2]:
            lmc_ops.multi_layer_kv_transfer(
                staging,                    # ← 原为 memory_obj.tensor
                kv_cache_pointers,
                slot_mapping[start:end],
                self.kvcaches_device,
                self.page_buffer_size,
                True,
                self.use_mla,
                self.kv_format.value,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                self.dsa_head_dim,
            )
        else:
            assert self.gpu_buffer.device == self.kvcaches_device
            tmp_gpu_buffer = self.gpu_buffer[:, :, : end - start, :]
            lmc_ops.fused_multi_layer_kv_transfer(
                staging,                    # ← 原为 memory_obj.tensor
                tmp_gpu_buffer,
                kv_cache_pointers,
                slot_mapping[start:end],
                self.kvcaches_device,
                self.page_buffer_size,
                True,
                self.use_mla,
                self.kv_format.value,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                self.dsa_head_dim,
            )

        # ── 在 staging buffer 上就地加密（NPU 上执行）──
        self._aes_ctr_transform(staging)

    # D2H 拷贝（密文到 CPU）
    memory_obj.tensor.copy_(staging)

    # 同步（与原有逻辑一致）
    no_sync = kwargs.get("no_sync", False)
    if not no_sync and not memory_obj.tensor.is_cuda:
        self.store_stream.synchronize()

    if self.use_mla:
        memory_obj.metadata.fmt = MemoryFormat.KV_MLA_FMT
```

#### 4.2.3 `to_gpu()` 改造（Load，通用路径）

```python
def to_gpu(self, memory_obj, start, end, **kwargs):
    assert memory_obj.tensor is not None
    self.initialize_kvcaches_ptr(**kwargs)
    assert self.kvcaches is not None, ...
    # ...（format 检查不变）...

    slot_mapping = kwargs["slot_mapping"]
    kv_cache_pointers = self._initialize_pointers(self.kvcaches)

    staging = self._ensure_staging(memory_obj.tensor.size(), memory_obj.tensor.dtype)
    self._init_encryption_key()

    # H2D 拷贝（密文到 NPU）
    staging.copy_(memory_obj.tensor)

    # NPU 上就地解密
    self._aes_ctr_transform(staging)

    lmc_ops.multi_layer_kv_transfer(
        staging,                    # ← 原为 memory_obj.tensor
        kv_cache_pointers,
        slot_mapping[start:end],
        self.kvcaches_device,
        self.page_buffer_size,
        False,
        self.use_mla,
        self.kv_format.value,
        self.kv_lora_rank,
        self.qk_rope_head_dim,
        self.dsa_head_dim,
    )
```

#### 4.2.4 `from_gpu_310p()` 改造（Store，310P）

```python
def from_gpu_310p(self, memory_obj, start, end, **kwargs):
    assert memory_obj.tensor is not None
    self.initialize_kvcaches_ptr(**kwargs)
    assert self.kvcaches is not None, ...

    slot_mapping = kwargs["slot_mapping"]
    kv_cache_pointers = self._initialize_pointers(self.kvcaches)
    assert self.gpu_buffer.device == self.kvcaches_device

    staging = self._ensure_staging(memory_obj.tensor.size(), memory_obj.tensor.dtype)
    self._init_encryption_key()

    lmc_ops.multi_layer_kv_transfer_310p(
        staging,                    # ← 原为 tmp_gpu_buffer 或
        kv_cache_pointers,
        slot_mapping[start:end],
        self.kvcaches_device,
        self.page_buffer_size,
        True,
        self.use_mla,
        self.num_kv_head,
        self.head_size,
        self.block_size,
        self.kv_format.value,
    )

    self._aes_ctr_transform(staging)     # NPU 上加密
    memory_obj.tensor.copy_(staging)       # D2H（密文）
```

#### 4.2.5 `to_gpu_310p()` 改造（Load，310P）

```python
def to_gpu_310p(self, memory_obj, start, end, **kwargs):
    assert memory_obj.tensor is not None
    self.initialize_kvcaches_ptr(**kwargs)
    # ...

    slot_mapping = kwargs["slot_mapping"]
    kv_cache_pointers = self._initialize_pointers(self.kvcaches)

    staging = self._ensure_staging(memory_obj.tensor.size(), memory_obj.tensor.dtype)
    self._init_encryption_key()

    staging.copy_(memory_obj.tensor)      # H2D（密文）
    self._aes_ctr_transform(staging)       # NPU 上解密

    lmc_ops.multi_layer_kv_transfer_310p(
        staging,                    # ← 原为 tmp_gpu_buffer
        kv_cache_pointers,
        slot_mapping[start:end],
        self.kvcaches_device,
        self.page_buffer_size,
        False,
        self.use_mla,
        self.num_kv_head,
        self.head_size,
        self.block_size,
        self.kv_format.value,
    )
```

### 4.3 密钥管理

```python
class VLLMPagedMemNPUConnectorV2:
    def __init__(self, ...):
        self._encryption_key: Optional[torch.Tensor] = None
        # _encryption_key: NPU tensor, shape [32], dtype uint8
        # 256 位 AES 密钥
        #
        # 唯一允许 key 离开 NPU 的场景:
        #   - 序列化 checkpoint（需额外保护）
        #   - 多卡同步密钥（通过 HCCL 直接在 NPU 间传输）
        #
        # 禁止的操作:
        #   - self._encryption_key.cpu()
        #   - self._encryption_key.numpy()
        #   - repr(self._encryption_key) 输出到日志
```

**密钥更新策略**（可选）：
- 每个 request 派生独立密钥：`key_per_req = HKDF(key_master, request_id)`
- 每个 chunk 绑定 nonce：`nonce = hash(key + chunk_hash)`（防止 chunk 替换攻击）

### 4.4 性能分析

#### 额外开销

| 操作 | 耗时估计 | 说明 |
|------|----------|------|
| H2D copy（staging） | ~2-5 µs | 256KB 数据量，NPU 带宽 ~100GB/s |
| D2H copy（staging） | ~2-5 µs | 同上 |
| AES-CTR encrypt（NPU） | ~1-3 µs | NPU 计算单元，element-wise XOR |
| 总计额外延迟 | **~5-13 µs** per chunk | 相对原有 ~100µs 级别的 c_ops 传输 |

#### 对吞吐的影响

- 增加一次 H2D + D2H staging 拷贝（原路径直接 c_ops → CPU，现在多一次 NPU↔NPU staging）
- `non_blocking=True` 下 staging 操作与 NPU 计算流水线可重叠
- `aes_ctr_encrypt()` 插入 NPU stream，不阻塞

### 4.5 流水线优化

原型阶段可以使用同步方式。后续可优化为双 buffer 流水线：

```python
def from_gpu(self, ...):
    # pool of 2 staging buffers
    staging_a, staging_b = self._staging_pool
    current_staging = staging_a

    for chunk in chunks:
        next_staging = staging_b if current_staging is staging_a else staging_a

        # 当前 chunk: c_ops → staging  → encrypt → D2H
        lmc_ops.multi_layer_kv_transfer(current_staging, ...)
        self._aes_ctr_transform(current_staging)
        memory_obj.tensor.copy_(current_staging)

        # 下一 chunk 可同时进行 c_ops（不依赖当前 D2H 完成）
        current_staging = next_staging

    self.store_stream.synchronize()
```

原型阶段不需要实现此优化。

---

## 5. 验证方案

### 5.1 功能验证

```bash
# 正常运行测试
python deepseek-r1-distill-qwen1-5b-lmcache.py
```

验证要点：
1. 推理结果正确（两轮输出与未加密时一致）
2. CPU memory_obj.tensor 存储为密文（肉眼不可读）

### 5.2 加密正确性验证

在 `from_gpu()` 中 `copy_()` 之后添加临时检查：

```python
# 验证 CPU tensor 不为原始 KV 值
cpu_slice = memory_obj.tensor[0, 0, :8].clone()
# 与 staging 中的明文对比（应是随机乱码）
assert not torch.allclose(cpu_slice, expected_plaintext_slice)
```

### 5.3 性能基线

| 场景 | 延迟（Round 1） | 延迟（Round 2） | 加密后差异 |
|------|----------------|----------------|-----------|
| 无加密（baseline） | ~4.95s | ~5.16s | - |
| 有加密（本方案） | TBD | TBD | 预期 +5~10% |

---

## 6. 待确认问题

1. **`multi_layer_kv_transfer` 对 NPU destination tensor 的支持**：当 `from_gpu()` 中 c_ops 的目标（dst）改为 NPU tensor 而非 CPU tensor 时，c_ops 内核是否正常工作？内核内部是否根据 `dst.device` 判断发起 DMA 还是 NPU 内部拷贝？
2. **`fused_multi_layer_kv_transfer` 的 staging buffer 兼容性**：该变体使用 `gpu_buffer` 作为 staging，需要确认与新增 `_npu_staging` 是否存在冲突。
3. **`torch_npu.aes_ctr_encrypt()` 的确切 API**：输入输出 tensor 的 dtype、shape 要求？是否就地修改？CTR 模式的 counter/nonce 如何管理？
4. **密钥序列化与持久化**：分布式推理中多卡密钥同步方式（HCCL 直传 NPU tensor）。
5. **Layerwise connector 是否需要加密**：`VLLMPagedMemLayerwiseNPUConnector` 和 `VLLMBufferLayerwiseNPUConnector` 各自有独立的 `batched_to_gpu()` / `batched_from_gpu()` 实现，如需加密则需要同样的 staging + encrypt/decrypt 模式。当前非 layerwise 路径已覆盖测试脚本场景。
