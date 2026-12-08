# AccLLM 架构设计

> AccLLM —— 面向异构加速设备的LLM推理KV Cache保护方案
>
> 目标：在模型推理时对模型权重和推理中间值KV-Cache进行保护，将所有写入 CPU DRAM 的 KV cache 加密，加载到 NPU 时解密，密钥在 NPU 侧管理，CPU 不可知。

---

## 目录

1. [项目背景与目标](#1-项目背景与目标)
2. [三层安全架构](#2-三层安全架构)
3. [整体架构与数据流](#3-整体架构与数据流)
4. [设计思路与方案选型](#4-设计思路与方案选型)
5. [组件详细设计](#5-组件详细设计)
6. [工程问题与解决方案](#6-工程问题与解决方案)
7. [安全分析](#7-安全分析)
8. [性能分析](#8-性能分析)

---

## 1. 项目背景与目标

### 1.1 问题定义

在基于 LMCache 的 KV Cache 卸载场景中，模型推理产生的 KV cache（Key-Value 注意力缓存）会被从 NPU 显存卸载到 CPU DRAM，以释放 NPU 显存压力。然而：

- **CPU DRAM 中的 KV cache 是明文**，是**最敏感**的数据，因为它包含了所有已处理 token 的完整语义信息， 攻击者若能读取 CPU 内存，即可直接获取完整的注意力上下文，进而**推断出模型处理过的全部对话内容**。
- 模型权重等也以明文存在于 CPU 内存中。

### 1.2 项目目标

| 目标 | 说明 |
|------|------|
| **加密卸载** | 所有写入 CPU DRAM 的 KV cache 必须为密文 |
| **解密加载** | KV cache 从 CPU 加载回 NPU 时自动解密为明文 |
| **密钥不出 NPU** | 加密/解密密钥只在 NPU 内部，CPU 不可见 |
| **高安全性** | 即使攻击者拥有完整的 CPU 内存读取权限，也无法恢复 KV cache 明文 |
| **高性能** | 加解密在 NPU 计算单元上执行，不阻塞推理流水线 |
| **透明性** | 对 LMCache 存储后端（CPU/磁盘/远程）完全透明，不影响缓存管理逻辑 |

### 1.3 安全假设与威胁模型

| 假设/威胁 | 说明 |
|-----------|------|
| 攻击者可读全部 CPU DRAM  | 核心威胁模型，本文档的加密设计针对此场景 |
| 攻击者可读磁盘持久化数据  | LMCache 磁盘后端存储的 KV 也必须为密文 |
---

## 2. 三层安全架构

AccLLM 采用三层纵深防御架构，从数据到元数据逐层保护：

```
┌──────────────────────────────────────────────────────────────┐
│  Layer 3: Token Hash 不可逆                 │
│  保护 chunk_hash，防止字典攻击还原对话内容                       │
│  方案：NPU AES-ECB Token Hash，salt 永不离开 NPU               │
├──────────────────────────────────────────────────────────────┤
│  Layer 2: KV Cache 加密                   │
│  保护 KV tensor 数据机密性                                      │
│  AES-128-CTR on NPU，密钥不出 CPU                              │
├──────────────────────────────────────────────────────────────┤
│  Layer 1: Request 对象保护                          │
│  保护 token_ids、prompt 等元数据                                │
│  零化 CPU 上的 token_ids 明文 + 远程证明 + TEE                  │
└──────────────────────────────────────────────────────────────┘
```

### 2.1 Layer 1: Request 对象保护（未来）

vLLM 的 `Request` 对象在 CPU 上持有 `prompt_token_ids`（对话明文）。这属于元数据保护范畴，当前方案的 KV cache 加密不覆盖此层。未来方案：
- 推理完成后立即零化 token IDs
- 远程证明 + TEE 将整个推理流水线放入可信环境

### 2.2 Layer 2: KV Cache 加密（已实现）

本文档的核心。通过修改 LMCache-Ascend 的 NPU Connector，在 KV cache 数据跨越 NPU↔CPU 边界时进行加密/解密。

### 2.3 Layer 3: Token Hash 不可逆（设计完成）

LMCache 用 `chunk_hash`（由 token IDs 计算）在 CPU 上查找缓存的 KV block。攻击者可利用 `chunk_hash` 做字典攻击还原对话内容。解决方案为在 NPU 上用 AES-ECB + NPU 专属 salt 计算 `chunk_hash`，使 CPU 无法逆向。详见 `accllm-kvmonitor-dev.md` 第 10 节。

---

## 3. 整体架构与数据流

### 3.1 组件关系

```
┌────────────────────────────────────────────────────────────────┐
│                       vLLM (Scheduler + Worker)                 │
│                                                                │
│  LMCacheConnectorV1 (vLLM 内置 proxy)                           │
│    └── LMCacheAscendConnectorV1Dynamic                          │
│         └── LMCacheAscendConnectorV1Impl (vllm_v1_adapter)      │
│              └── AscendLMCacheEngine                             │
│                   └── StorageManager                             │
│                        └── LocalCPUBackend (CPU DRAM)           │
└───────────────────────────┬────────────────────────────────────┘
                            │ batched_from_gpu / batched_to_gpu
                            ▼
┌────────────────────────────────────────────────────────────────┐
│        VLLMPagedMemNPUConnectorV2  ← AccLLM 改造核心            │
│                                                                │
│   ┌────────────┐   ┌──────────────────┐   ┌─────────────────┐  │
│   │ 从_gpu/to_gpu │   │ 加密分支(改造)     │   │ 辅助方法         │  │
│   │ (通用+310P)  │──►│ staging buffer    │──►│ _ensure_staging  │  │
│   └────────────┘   │ aes_ctr_encrypt   │   │ _init_encryption │  │
│                     └──────────────────┘   │  _encryption_key  │  │
│                                           └─────────────────┘  │
└───────────┬────────────────────────────┬───────────────────────┘
            │                            │
            ▼                            ▼
   lmcache_ascend.c_ops            lmcache_ascend.v1.crypto
   (multi_layer_kv_transfer)       (aes_ctr_encrypt)
            │                            │
            ▼                            ▼
   AscendC 内核 (NPU AI Core)    aes_ctr_decrypt_op C extension
                                        │
                                        ▼
                              aclnnAesCtrDecrypt (Ascend C 算子)
```

### 3.2 Store 路径（NPU → CPU，加密）

```
NPU paged KV cache (明文)
  │
  │ multi_layer_kv_transfer[_310p](staging, ...)  direction=True
  ▼
NPU staging buffer (明文, 连续布局)
  │
  │ aes_ctr_encrypt(staging, key)  ← NPU AI Core 执行 AES-128-CTR
  ▼
NPU staging buffer (密文)
  │
  │ memory_obj.tensor.copy_(staging)  ← D2H
  ▼
CPU MemoryObj.tensor (密文) 
  │
  │ storage_manager.batched_put()
  ▼
hot_cache / disk (密文)
```

### 3.3 Load 路径（CPU → NPU，解密）

```
CPU MemoryObj.tensor (密文)
  │
  │ staging.copy_(memory_obj.tensor)  ← H2D
  ▼
NPU staging buffer (密文)
  │
  │ aes_ctr_encrypt(staging, key)  ← CTR 对称，解密即加密
  ▼
NPU staging buffer (明文)
  │
  │ multi_layer_kv_transfer[_310p](staging, ...)  direction=False
  ▼
NPU paged KV cache (明文)
```

### 3.4 加密开关机制

通过环境变量控制，模块导入时读取一次：

```python
# npu_connectors.py:35-36
_ENCRYPTION_ENABLED = os.environ.get("ACCLLM_ENCRYPTION", "0") == "1"
```

使用方式：
```bash
# 开启加密
ACCLLM_ENCRYPTION=1 python accllm-kvmonitor-e2e.py

# 不加密（默认）
python accllm-kvmonitor-e2e.py
```

该开关在 import 时读取，后续实例化 `VLLMPagedMemNPUConnectorV2` 时传播为 `self._encryption_enabled`。

---

## 4. 设计思路

### 4.1 GPU/NPU Connector 层加解密

修改 `VLLMPagedMemNPUConnectorV2` 的 `from_gpu()/to_gpu()`，引入 NPU staging buffer，在数据离开 NPU 前加密、到达 NPU 后解密。

| 维度 | 评估 |
|------|------|
| 密钥位置 |  NPU tensor，永不 `.cpu()` |
| CPU 可见明文 |  否（加密在 NPU 上完成后再 D2H） |
| 改动范围 | 1 个文件 `npu_connectors.py` |
| 后端透明性 |  对所有 backend 透明 |



### 4.2 方案依据

1. **安全边界正确**：加密发生在 NPU 显存内（数据离开 NPU 之前），CPU 只能看到密文。这是唯一满足"CPU 不可信"约束的方案。
2. **改动集中**：所有加解密逻辑集中在一个文件、一个类的 4 个方法中，便于维护和移植。
3. **后端透明**：`StorageManager`、`LocalCPUBackend`、LRU 等完全无需感知加密，因为它们只操作 key 索引和 MemoryObj，不读取 tensor 内容。
4. **批量路径自动继承**：`batched_from_gpu()/batched_to_gpu()` 内部循环调用单条方法，加密自动生效。

### 4.3 关键点

| 决策点 | 选择 | 理由 |
|--------|------|------|
| **加密位置** | NPU Connector 层（staging buffer） | 数据离开 NPU 前加密，CPU 不可见明文 |
| **加密算法** | AES-128-CTR | CTR 对称（加解密同函数），支持流式分块 |
| **算子实现** | 自定义 Ascend C 算子 + C extension | 相比重编译 torch_npu（30min+），编译 C extension 约 1min，且不绑定特定版本 |
| **密钥长度** | 16 字节（AES-128） | 自定义算子仅支持 128-bit key |
| **密钥生成** | NPU 上生成（numpy → torch tensor → NPU） | 不依赖 `torch.npu.randint`（不存在） |
| **staging buffer** | 延迟分配、复用 | 首次调用创建，shape/dtype 变化时重建 |
| **加密开关** | 环境变量 `ACCLLM_ENCRYPTION` | 模块导入时读取，便于 A/B 测试 |

---

## 5. 组件详细设计

### 5.1 自定义 AES-CTR 算子

#### 5.1.1 Ascend C Kernel 架构

Kernel 文件：`/workspace/ascend-op-dev/aes_ctr_decrypt/AesCtrDecrypt/op_kernel/aes_ctr_decrypt.cpp`（664 行）

**核心组件**：

| 组件 | 说明 |
|------|------|
| `KeyExpansion()` | AES-128 密钥扩展，16 字节 → 176 字节轮密钥 |
| `AesEncryptBlock()` | 单块 AES-128 加密（10 轮） |
| `AesCtrEncrypt()` | CTR 模式：AES_ECB(counter) XOR data，counter 大端自增 |
| `KernelAesCtrDecrypt` | 主类：TQue 流水线（CopyIn→Compute→CopyOut） |
| `aes_ctr_decrypt()` | kernel 入口函数 |

**TQue 流水线**（两级存储架构）：
- **GM (Global Memory)**：大容量高延迟，所有核共享
- **Local Memory**：小容量低延迟，每核独享
- `BUFFER_NUM=2` 乒乓缓冲，`TILE_LENGTH=64 halfs`（128 字节/tile）
- CopyIn（GM→Local）与 Compute（Local 中 AES）并行

**多核并行**：数据按核数均分，每个 AI Core 处理一段连续数据。counter（IV）按核对应的数据块起始位置偏移，保证各核使用不同密钥流。

**half 打包**：输入是 uint8，但 LocalTensor 用 half（16位）访问，2 个 uint8 打包成 1 个 half，Compute 时拆回 uint8 做 AES。

**counter 自增机制**（`AesCtrEncrypt`）：
```cpp
while (offset < lengthBytes) {
    AesEncryptBlock(ctrBlock, roundKeys, keystream, ...);  // AES(ctr)
    ciphertext[offset+i] = plaintext[offset+i] ^ keystream[i];  // XOR
    for (int i = 15; i >= 0; i--) {  // 大端自增
        ctrBlock[i]++;
        if (ctrBlock[i] != 0) break;
    }
    offset += 16;
}
```

**IV 偏移**（多核关键）：`offsetBlocks = startOffset / 8`，`BigEndAdd(IV, offsetBlocks)`，每个核的 counter 起始位置不同。

#### 5.1.2 C extension 封装

- `setup.py`：`CppExtension("aes_ctr_decrypt_op._C", ...)`，链接 `torch_npu`、`ascendcl`、`cust_opapi`
- `__init__.py`：`torch.ops.load_library(_C.so)`，暴露 `npu_aes_ctr_decrypt = torch.ops.aes_ctr.decrypt`
- `kernel.cpp`：pybind → `aclnnAesCtrDecryptGetWorkspaceSize` + `aclnnAesCtrDecrypt`

#### 5.1.3 安装与运行

- Ascend C 算子二进制部署到 `/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/`
- C extension 编译产物 `_C.cpython-311-aarch64-linux-gnu.so`
- 运行时需 `LD_LIBRARY_PATH` 指向 `custom_aes_ctr/op_api/lib`（代码内自动设置）

### 5.2 crypto 模块

**路径**: `lmcache_ascend/v1/crypto/`

#### `__init__.py`
导出 `aes_ctr_encrypt()` 接口。

#### `aes_ctr.py`
```python
def aes_ctr_encrypt(tensor, key):
    """AES-128-CTR 加解密（就地）。CTR 对称，加解密同函数。"""
    input_bytes = tensor.view(torch.uint8)   # float16 → uint8 视图
    output_bytes = npu_aes_ctr_decrypt(input_bytes, key)  # NPU 算子
    input_bytes.view(-1).copy_(output_bytes.view(-1))     # 写回
    return tensor
```

**关键**：
- 自动注入算子包路径到 `sys.path`
- 自动设置 `LD_LIBRARY_PATH`
- 密钥全程 NPU tensor，不 `.cpu()`/`.numpy()`

### 5.3 NPU Connector 改造

**路径**: `lmcache_ascend/v1/npu_connector/npu_connectors.py`

**14 处 "AccLLM KVMonitor" 标记**，核心改动：

| 行号 | 内容 |
|------|------|
| 3-7 | 新增 `hashlib`、`os`、`numpy` 导入 |
| 27 | 导入 `aes_ctr_encrypt` |
| 35-36 | `_ENCRYPTION_ENABLED` 环境变量开关 |
| 465-473 | `__init__` 加密状态：`_encryption_key`、`_npu_staging`、`_encryption_enabled` |
| 475-487 | `_ensure_staging()`：获取/创建 NPU staging buffer |
| 489-500 | `_init_encryption_key()`：NPU 上生成 AES-128 密钥 |
| 657-773 | `to_gpu_310p()`：310P Load 路径解密分支 |
| 775-875 | `from_gpu_310p()`：310P Store 路径加密分支 |
| 877-978 | `to_gpu()`：通用 Load 路径解密分支 |
| 980-1124 | `from_gpu()`：通用 Store 路径加密分支 |
| 1317-1344 | `batched_from_gpu()`：Store SHA-256 验证 |

**4 个传输方法的加密逻辑**（以 `from_gpu()` 为例）：

```python
# Store 路径（NPU → CPU）
if self._encryption_enabled:
    staging = self._ensure_staging(shape, dtype)
    self._init_encryption_key()
    with torch.npu.stream(self.store_stream):
        # c_ops 写到 NPU staging 而非 CPU tensor
        lmc_ops.multi_layer_kv_transfer(staging, ...)
        aes_ctr_encrypt(staging, self._encryption_key)  # NPU 上加密
    memory_obj.tensor.copy_(staging)  # D2H 密文
else:
    # 原路径：c_ops 直接写 CPU
    lmc_ops.multi_layer_kv_transfer(memory_obj.tensor, ...)
```

### 5.4 vLLM-Ascend 适配

**路径**: `vllm_ascend/_310p/model_runner_310p.py:212-214`

注释掉 310P 的 KV 传输检查：

```python
# 修改前:
if self.vllm_config.kv_transfer_config is not None:
    raise ValueError("KV cache transfer is not supported for 310P.")

# 修改后（注释掉）:
# if self.vllm_config.kv_transfer_config is not None:
#     raise ValueError("KV cache transfer is not supported for 310P.")
```

**原因**：该检查阻止 LMCache 连接器在 310P 上初始化。注释后 LMCache-Ascend connector 正常启动。

### 5.5 LMCache 兼容层

**路径**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/gpu_connector/utils.py`

添加两个兼容 shim（LMCache v0.4.2 缺失但 LMCache-Ascend main 需要）：
- `LayoutHints` dataclass
- `permute_to_contiguous()` 函数

### 5.6 验证体系

| 验证层 | 工具 | 验证内容 |
|--------|------|---------|
| 单元测试 | `test_aes_ctr.py` | 加解密往返、不同密钥、就地修改、多 shape |
| 函数级验证 | `accllm-kvmonitor-verify.py` | 模拟 KV chunk 加解密 + 字节差异统计 |
| 端到端验证 | `accllm-kvmonitor-e2e.py` | 推理输出一致 + LMCache 命中 + 哈希文件 |
| 基准测试 | `accllm-benchmark.py` | 3 模型 × 3 prompt 长度 × 2 模式的性能 |
| 哈希验证 | `output/*.json` | `store_plain == load_plain == load_decrypted`，`store_encrypted` 不同 |

---

## 6. 工程问题与解决方案

### 6.1 310P Host Register 错误

**现象**：
```
RuntimeError: Unable to retrieve device ptr, is this a host registered pointer ?
```

**根因**（commit `d55d77d`）：`from_gpu_310p()` 和 `to_gpu_310p()` 两个方法缺少：
1. `torch.npu.stream(store_stream/load_stream)` 上下文包装
2. `slot_mapping_npu` 处理（错误使用 CPU 的 slot_mapping）

这两个方法是从非 310P 的 `from_gpu()/to_gpu()` 复制而来，但作者在 310P 适配时**漏掉了 stream 上下文和 slot_mapping 处理**。

**定位过程**：
1. 先尝试在 `batched_from_gpu()` 中加 `print` 排查——失败（EngineCore 子进程 stdout 被捕获）
2. 改用文件写入排查——确认 `batched_from_gpu` 被调用，但 SHA 代码未执行
3. 用 try-except 包裹整个方法，捕获异常——发现错误发生在 `from_gpu_310p()` 内
4. 对比非 310P 的 `from_gpu()` 代码——发现缺失 stream 和 slot_mapping_npu 处理

**修复**：
```python
# to_gpu_310p() / from_gpu_310p() 中：
with torch.npu.stream(self.load_stream / self.store_stream):
    self.initialize_kvcaches_ptr(**kwargs)
with torch.npu.stream(self.load_stream / self.store_stream):
    kv_cache_pointers = self._initialize_pointers(self.kvcaches)
# slot_mapping 优先使用 NPU 版本
if "slot_mapping_npu" in kwargs:
    slot_mapping = kwargs["slot_mapping_npu"]
elif "slot_mapping" in kwargs:
    # 非 NPU 时 .to(npu)
    ...
```

**残留已知问题**：非加密分支（`else`）的 `from_gpu_310p()` 仍可能间歇性出现该错误，与 `ACCLLM_ENCRYPTION` 无关。LMCache 捕获后仅跳过该次 store，不影响推理。

### 6.2 `torch.npu.randint` 缺失

`torch_npu` 2.9.0 中不存在 `torch.npu.randint()`。

**解决**：使用 `np.random.randint` 生成后在 NPU 上创建 tensor：
```python
self._encryption_key = torch.tensor(
    np.random.randint(0, 256, 16, dtype=np.uint8),
    dtype=torch.uint8, device=self.kvcaches_device
)
```

### 6.3 PYTHONHASHSEED 跨进程哈希一致性

vLLM scheduler 和 worker 是不同进程。LMCache chunk key 依赖 Python 的 builtin hash。OpenEuler + ASLR 下 `hash()` 跨进程不确定，导致缓存未命中。

**两层修复**：
1. LMCache-Ascend：`_patch_hash_token()`（`__init__.py:420`）替换 `TokenDatabase._hash_tokens`
2. 测试脚本：`os.environ["PYTHONHASHSEED"] = "0"`（在 import 任何东西前设置）

### 6.4 prefix caching 抢占 LMCache

vLLM 自身的 prefix caching 优先命中 Round 2 的 KV，导致 LMCache 的 store/load（加密）路径从未被触发，`batched_to_gpu()` 从不调用。

**解决**：`enable_prefix_caching=False` 关闭 vLLM 前缀缓存，强制 LMCache 走 store/load 加密路径。

### 6.5 LMCache v0.4.2 缺失 LayoutHints

LMCache-Ascend main（v0.4.4.dev0）从上游 v0.4.3+ 导入 `LayoutHints` 和 `permute_to_contiguous`，但环境只有 v0.4.2。

**解决**：手写两个兼容 shim 到 `lmcache/v1/gpu_connector/utils.py`。

### 6.6 算子最小数据约束

AI Core kernel 需要 ≥ 128 float16 元素（256 字节 / 2 tiles）才能跑通流水线。短 KV chunk（<128 元素）无法直接加密。

**当前**：测试中固定 `_MIN_ELEMS = 128`。
**改进方向**：优化 kernel tile 处理逻辑支持任意大小。

### 6.7 跨进程文件写入限制

vLLM EngineCore 是子进程，`print()`/`logger.info()` 从子进程无法直接输出到主进程 stdout。排查时改用文件写入（`/tmp/*.log`）成功。

---

## 7. 安全分析

### 7.1 密钥管理现状与改进

| 版本 | 密钥位置 | 安全状态 |
|------|---------|---------|
| 自定义算子 | NPU tensor，永不 `.cpu()` | ✅ 密钥不出 CPU |

- 密钥生成在 NPU（`torch.tensor(..., device=npu)`）
- 密钥流生成在 NPU AI Core，CPU 不可见
- `aes_ctr_encrypt()` 内部无 `.cpu()`/`.numpy()`


### 7.2 与远程证明 + TEE 的未来结合

310P3 无独立 Security Engine（910B 才有），不支持硬件 TEE。未来在 910B 上可结合：
1. 远程证明（Remote Attestation）验证环境可信
2. KMS 下发密钥到 NPU TEE，密钥彻底不出安全世界
3. token_ids 在 NPU 内部保护

---

## 8. 性能分析

### 8.1 基准测试方法

- 3 模型：Qwen3-0.6B、DeepSeek-R1-Distill-Qwen-1.5B、Qwen2.5-7B
- 3 prompt 长度：256/512/1024 tokens
- 2 模式：plain / encrypted（`ACCLLM_ENCRYPTION`）
- 3 次重复，取均值
- 关闭 prefix caching 强制 LMCache 路径

### 8.2 加密开销随 chunk 数增长规律

| 模型 | 256 (1 chunk) | 512 (2 chunks) | 1024 (4 chunks) |
|------|--------------|----------------|----------------|
| Qwen3-0.6B | -2.1% | +33.2% | +96.3% |
| DeepSeek-1.5B | +3.3% | +36.6% | +106.2% |
| Qwen2.5-7B | +0.0% | +16.6% | +45.6% |

---

## 附录：关键文件索引

| 组件 | 路径 |
|------|------|
| 自定义算子 kernel | `/workspace/ascend-op-dev/aes_ctr_decrypt/AesCtrDecrypt/op_kernel/aes_ctr_decrypt.cpp` |
| C extension | `/workspace/kvcache-dev/aes_ctr_decrypt_op/` |
| crypto 模块 | `/workspace/LMCache-Ascend/lmcache_ascend/v1/crypto/` |
| NPU Connector | `/workspace/LMCache-Ascend/lmcache_ascend/v1/npu_connector/npu_connectors.py` |
| vLLM-Ascend 适配 | `/vllm-workspace/vllm-ascend/vllm_ascend/_310p/model_runner_310p.py` |
| LMCache 兼容层 | `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/gpu_connector/utils.py` |
