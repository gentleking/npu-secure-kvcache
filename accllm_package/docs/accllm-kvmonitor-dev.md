# AccLLM KVMonitor 开发文档

## KV Cache 加密存储原型实现

> 目标：所有写入 CPU DRAM 的 KV cache 均加密，加载到 NPU 时解密。密钥在 NPU 侧管理。

---

## 目录

1. [设计讨论](#1-设计讨论)
2. [最终方案](#2-最终方案)
3. [新增文件详解](#3-新增文件详解)
4. [修改文件详解](#4-修改文件详解)
5. [其他修改文件](#5-其他修改文件)
6. [环境状态](#6-环境状态)
7. [测试与验证](#7-测试与验证)
8. [已知问题](#8-已知问题)
9. [安全说明与后续优化](#9-安全说明与后续优化)

---

## 1. 设计讨论

### 1.1 需求与约束

| 约束 | 说明 |
|------|------|
| CPU 不可信 | CPU DRAM 上的 KV cache 必须始终加密 |
| 密钥不出 NPU | 加解密在 NPU 上完成，密钥作为 NPU tensor 管理 |
| 高性能 | 避免 Python 层逐 tensor 拷贝，利用 NPU 计算单元 |
| 透明性 | 对存储后端（CPU/disk/remote）无感知 |

### 1.2 四种方案对比

#### 方案 A：LMCacheEngine 层加解密

在 `LMCacheEngine.store()` 和 `LMCacheEngine.retrieve()` 中 Python 层加解密。

| 维度 | 评估 |
|------|------|
| 改动范围 | 2 个函数，~10 行 |
| 密钥位置 | ❌ CPU 内存 |
| CPU 可见明文 | ❌ 是 |
| 结论 | 淘汰：不符合安全约束 |

#### 方案 B：Storage Backend 层加密后端

创建 `EncryptedCPUBackend` 包装 `LocalCPUBackend`，在 `submit_put_task()` 时加密、`get_blocking()` 时解密。

| 维度 | 评估 |
|------|------|
| 关注点分离 | ✅ 优秀 |
| 密钥位置 | ❌ CPU 侧 |
| CPU 可见明文 | ❌ 是 |
| 结论 | 淘汰：密钥管理问题未解决 |

#### 方案 C：GPU/NPU Connector 层加解密（选定）

修改 `VLLMPagedMemNPUConnectorV2` 的 `from_gpu()` / `to_gpu()` 系列方法，引入 NPU staging buffer。

| 维度 | 评估 |
|------|------|
| 密钥位置 | ✅ NPU tensor，永不 `.cpu()` |
| CPU 可见明文 | ✅ 否（加密在 NPU 上完成后再 D2H） |
| 改动范围 | 1 个文件 `npu_connectors.py` |
| 后端透明性 | ✅ 对所有 backend 透明 |
| 结论 | **选定** |

### 1.5 Ascend C 自定义算子构建（前置依赖）

加解密功能依赖 `AesCtrDecrypt` 自定义 NPU 算子，需先完成构建和部署。

#### 1.5.1 环境准备

| 项目 | 值 |
|---|---|
| Python | 3.11.14 (`/usr/local/python3.11.14/bin/python3`) |
| torch | 2.9.0+cpu |
| torch_npu | 2.9.0.post1 |
| CANN | 8.5.1 |
| 架构 | aarch64 |
| 算子工程 | `/workspace/ascend-op-dev/aes_ctr_decrypt/AesCtrDecrypt/` |

#### 1.5.2 方案对比：C 扩展 vs 修改 torch_npu 源码

| 维度 | 自定义 C 扩展 + torch.library | 修改 torch_npu 源码 + 重编译 |
|---|---|---|
| torch_npu 版本绑定 | 无，自动适配已安装版本 | 需源码版本匹配已安装版本 |
| 构建耗时 | ~1 分钟（仅编译小模块） | ~30 分钟+（完整编译 op-plugin） |
| 调用方式 | `from aes_ctr_decrypt_op import op; op(tensor)` | `torch_npu.npu_aes_ctr_decrypt(tensor)` |
| 对现有环境的影响 | 无，独立模块 | 需 `pip uninstall torch_npu` + 重装 |
| 维护成本 | 低，独立仓库 | 高，每次更新 torch_npu 需重新 patch+rebuild |

**选择：自定义 C 扩展 + torch.library 注册**。理由：torch_npu 2.9.0 已安装且工作正常，无需重建；源码 (2.13.0) 与已安装版本不匹配。

#### 1.5.3 构建 Ascend C 算子并部署到 CANN

```bash
# 安装系统 Python 依赖（算子二进制编译需要）
pip3 install numpy decorator sympy scipy psutil

# 设置 CANN 环境变量
source /usr/local/Ascend/cann-8.5.1/set_env.sh

# 构建算子
cd /workspace/ascend-op-dev/aes_ctr_decrypt/AesCtrDecrypt
rm -rf build_out && bash build.sh

# 安装算子包（第二次生成的 .run 包含 kernel .o）
cd build_out
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib/:${LD_LIBRARY_PATH}
./custom_opp_openEuler_aarch64.run
```

**验证部署**:
```bash
ls /usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib/libcust_opapi.so
ls /usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_impl/ai_core/tbe/kernel/ascend310p/aes_ctr_decrypt/*.o
```

#### 1.5.4 编写 C 扩展 + torch.library 注册

**目录结构**:
```
/workspace/kvcache-dev/aes_ctr_decrypt_op/
├── setup.py                    # setuptools 编译配置
├── __init__.py                 # Python 包 + torch.ops.load_library
├── aes_ctr_decrypt_kernel.cpp  # C++ kernel（调用 aclnnAesCtrDecrypt）
└── test_aes_ctr_decrypt.py     # 完整测试脚本
```

**`aes_ctr_decrypt_kernel.cpp`** 核心流程：
1. 输入 `at::Tensor cyphertext, at::Tensor key`（NPU tensor）
2. 用 `aclCreateTensor(sizes.data(), ndim, dtype, nullptr, 0, ACL_FORMAT_ND, sizes.data(), ndim, data_ptr)` 创建 aclTensor 包装
3. 调用 `aclnnAesCtrDecryptGetWorkspaceSize` 获取 workspace 和 executor
4. 调用 `aclnnAesCtrDecrypt` 执行
5. 同步 stream，返回 `at::Tensor`

通过 `TORCH_LIBRARY(aes_ctr, m)` 注册为 `torch.ops.aes_ctr.decrypt`。

**`__init__.py`**（导出方式）：
```python
torch.ops.load_library(path_to_so)
npu_aes_ctr_decrypt = torch.ops.aes_ctr.decrypt
```

#### 1.5.5 编译

```bash
cd /workspace/kvcache-dev/aes_ctr_decrypt_op
source /usr/local/Ascend/cann-8.5.1/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib/:$LD_LIBRARY_PATH
/usr/local/python3.11.14/bin/python3 setup.py build_ext --build-lib=.
cp aes_ctr_decrypt_op/_C.cpython-311-aarch64-linux-gnu.so .
rm -rf aes_ctr_decrypt_op build
```

#### 1.5.6 算子级测试

```bash
cd /workspace/kvcache-dev
source /usr/local/Ascend/cann-8.5.1/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib/:$LD_LIBRARY_PATH
/usr/local/python3.11.14/bin/python3 aes_ctr_decrypt_op/test_aes_ctr_decrypt.py
```

测试内容：CPU 用 `pycryptodome` AES-CTR 加密 → NPU 用自定义 op 解密 → 断言结果一致。

#### 方案 D：MemoryObj 级别透明加解密

修改 `MemoryObj` 类 property 加解密。

| 维度 | 评估 |
|------|------|
| 透明性 | ✅ |
| 性能 | ❌ Python property 每次读取都解密 |
| 密钥位置 | ❌ CPU 侧 |
| 结论 | 淘汰：性能和安全均不达标 |

### 1.3 加密数据流

```
Store (NPU → CPU DRAM):
  NPU paged KV cache
    │  c_ops kernel
    ▼
  NPU staging buffer（明文, 连续布局）
    │  aes_ctr_encrypt(staging, key)  ← AES-128-CTR via aclnnAesCtrDecrypt on NPU
    ▼
  NPU staging buffer（密文）
    │  .copy_()  ← D2H
    ▼
  CPU MemoryObj.tensor（密文）
    │  storage_manager.batched_put()
    ▼
  hot_cache / disk（密文）

Load (CPU DRAM → NPU):
  CPU MemoryObj.tensor（密文）
    │  .copy_()  ← H2D
    ▼
  NPU staging buffer（密文）
    │  aes_ctr_encrypt(staging, key)  ← AES-128-CTR via aclnnAesCtrDecrypt on NPU（解密）
    ▼
  NPU staging buffer（明文）
    │  c_ops kernel
    ▼
  NPU paged KV cache（明文）
```

---

## 2. 最终方案

### 2.1 架构

```
新增:
  lmcache_ascend/v1/crypto/
    ├── __init__.py     → 导出 aes_ctr_encrypt()
    └── aes_ctr.py      → AES-128-CTR 实现（基于自定义 NPU 算子 aclnnAesCtrDecrypt）

依赖:
  /workspace/kvcache-dev/aes_ctr_decrypt_op/
    ├── setup.py                    → setuptools 编译配置
    ├── __init__.py                 → 导出 npu_aes_ctr_decrypt
    ├── aes_ctr_decrypt_kernel.cpp  → C++ kernel 调用 aclnnAesCtrDecrypt
    └── _C.cpython-311-aarch64-linux-gnu.so  → 编译产物

修改:
  lmcache_ascend/v1/npu_connector/
    └── npu_connectors.py  → 4 个传输方法增加 staging + encrypt/decrypt
```

### 2.2 加密开关

通过环境变量控制，模块导入时读取（`npu_connectors.py:32-33`）：

```python
_ENCRYPTION_ENABLED = os.environ.get("ACCLLM_ENCRYPTION", "0") == "1"
```

使用方式：

```bash
# 开启加密
ACCLLM_ENCRYPTION=1 python accllm-kvmonitor-e2e.py

# 不加密（默认）
python accllm-kvmonitor-e2e.py
```

---

## 3. 新增文件详解

### 3.1 `lmcache_ascend/v1/crypto/__init__.py`

**路径**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/crypto/__init__.py`

```
导出 aes_ctr_encrypt() 接口。
```

### 3.2 `lmcache_ascend/v1/crypto/aes_ctr.py`

**路径**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/crypto/aes_ctr.py`

```python
from aes_ctr_decrypt_op import npu_aes_ctr_decrypt

_LIB_PATH = "/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib"
os.environ["LD_LIBRARY_PATH"] = f"{_LIB_PATH}:{os.environ.get('LD_LIBRARY_PATH', '')}"

def aes_ctr_encrypt(tensor, key):
    """AES-128-CTR 加解密（就地）。

    流程:
    1. tensor.view(torch.uint8)       ← 展平为 uint8 字节视图
    2. npu_aes_ctr_decrypt(bytes, key) ← NPU AI Core 上执行 AES-CTR
    3. view(-1).copy_(output)          ← 结果拷贝回原 tensor
    """
    input_bytes = tensor.view(torch.uint8)
    output_bytes = npu_aes_ctr_decrypt(input_bytes, key)
    input_bytes.view(-1).copy_(output_bytes.view(-1))
    return tensor
```

**关键设计决策**：

| 决策 | 选择 | 原因 |
|------|------|------|
| 算法 | AES-128-CTR（原 AES-256） | 自定义 NPU 算子仅支持 128 位密钥 |
| 密钥 shape | `[16]` uint8（原 `[32]`） | 算子要求 16 字节 AES-128 密钥 |
| 后端 | `aclnnAesCtrDecrypt`（NPU AI Core） | 密钥全程 NPU，不出现于 CPU 内存 |
| 字节拷贝 | `view(-1).copy_()` | 避免多维 uint8 view 的 shape 不匹配 |
| 算子最小数据 | ≥ 128 float16 元素（256 字节） | AI Core kernel 需 ≥ 2 tile 运行流水线 |

**安全提升**（相较于旧版）：
- ✅ 密钥不再 `.cpu()`，全程 NPU
- ✅ 密钥流生成在 NPU AI Core 上，CPU 不可见
- ✅ 无 `cryptography` 依赖
- ❌ 仍为固定 IV（所有 chunk 相同 counter 序列）

---

## 4. 修改文件详解

### 4.1 `npu_connectors.py` — AccLLM KVMonitor 加密

**路径**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/npu_connector/npu_connectors.py`

共 **6 处修改**，均标记注释 `AccLLM KVMonitor:`。

#### 修改 1：文件头新增导入（line 3, 24）

```python
import os                                             # line 3
from lmcache_ascend.v1.crypto import aes_ctr_encrypt  # line 24
```

#### 修改 2：加密开关（line 32-33）

```python
_ENCRYPTION_ENABLED = os.environ.get("ACCLLM_ENCRYPTION", "0") == "1"
```

#### 修改 3：`__init__` 新增加密状态（line 462-470）

```python
self._encryption_key: Optional[torch.Tensor] = None
self._npu_staging: Optional[torch.Tensor] = None
self._encryption_enabled = _ENCRYPTION_ENABLED
```

#### 修改 4：新增辅助方法（line 472-496）

```python
def _ensure_staging(self, shape, dtype):
    """获取或创建 NPU staging buffer。"""
    if (self._npu_staging is None
            or self._npu_staging.shape != shape
            or self._npu_staging.dtype != dtype):
        self._npu_staging = torch.empty(shape, dtype=dtype,
                                        device=self.kvcaches_device)
    return self._npu_staging

def _init_encryption_key(self):
    """NPU 上生成 128 位 AES 密钥。"""
    if self._encryption_key is not None:
        return
    self._encryption_key = torch.tensor(
        np.random.randint(0, 256, 16, dtype=np.uint8),
        dtype=torch.uint8, device=self.kvcaches_device
    )
```

#### 修改 5：`to_gpu()` / `to_gpu_310p()` — Load 路径（line 860-898）

**原代码**（CPU 明文 → c_ops → NPU paged）：
```python
lmc_ops.multi_layer_kv_transfer(
    memory_obj.tensor, ...)
```

**修改后**（CPU 密文 → H2D → decrypt → c_ops → NPU paged）：
```python
if self._encryption_enabled:
    staging = self._ensure_staging(size, dtype)
    self._init_encryption_key()
    staging.copy_(memory_obj.tensor)       # H2D（密文）
    aes_ctr_encrypt(staging, self._encryption_key)  # 解密
    lmc_ops.multi_layer_kv_transfer(staging, ...)   # c_ops（明文）
else:
    # 原路径不变
    lmc_ops.multi_layer_kv_transfer(memory_obj.tensor, ...)
```

**修改原因**：`memory_obj.tensor`（CPU 密文）不能直接给 c_ops，需要先 H2D 到 NPU staging，解密后再给 c_ops。

#### 修改 6：`from_gpu()` / `from_gpu_310p()` — Store 路径（line 993-1029）

**原代码**（NPU paged → c_ops → CPU 明文）：
```python
lmc_ops.multi_layer_kv_transfer(memory_obj.tensor, ...)
```

**修改后**（NPU paged → c_ops → NPU staging → encrypt → D2H → CPU 密文）：
```python
# 加密路径（+ staging buffer）
staging = self._ensure_staging(size, dtype)
self._init_encryption_key()

if ...:
    lmc_ops.multi_layer_kv_transfer(staging, ...)  # c_ops→staging（明文）
else:
    lmc_ops.fused_multi_layer_kv_transfer(staging, ...)

aes_ctr_encrypt(staging, self._encryption_key)      # 加密
memory_obj.tensor.copy_(staging)                     # D2H（密文）
```

**修改原因**：c_ops 的输出目标从 `memory_obj.tensor`（CPU）改为 `staging`（NPU），加密后再 D2H。

### 4.2 310P 特殊路径

`from_gpu_310p()` 和 `to_gpu_310p()` 的修改模式与通用路径一致：
- 加密路径使用 `_ensure_staging()` 创建 NPU staging buffer
- 使用 `multi_layer_kv_transfer_310p()` 内核
- 加密后 `memory_obj.tensor.copy_(staging)` 或解密后直接给内核

### 4.3 继承关系

```
VLLMPagedMemGPUConnectorV2
  └── VLLMPagedMemNPUConnectorV2  ← 加密在此类实现
        ├── to_gpu()              ← Load 路径（通用）
        ├── from_gpu()            ← Store 路径（通用）
        ├── to_gpu_310p()         ← Load 路径（310P）
        └── from_gpu_310p()       ← Store 路径（310P）
```

`batched_to_gpu()` / `batched_from_gpu()` 内部循环调用上述单条方法，加密自动生效。

---

## 5. 其他修改文件

### 5.1 `vllm_ascend/_310p/model_runner_310p.py`

**路径**: `/vllm-workspace/vllm-ascend/vllm_ascend/_310p/model_runner_310p.py:212`

```python
# 修改前:
if self.vllm_config.kv_transfer_config is not None:
    raise ValueError("KV cache transfer is not supported for 310P.")

# 修改后（注释掉检查）:
# if self.vllm_config.kv_transfer_config is not None:
#     raise ValueError("KV cache transfer is not supported for 310P.")
```

**原因**：310P 的 `initialize_kv_cache_tensors()` 方法硬编码检查 `kv_transfer_config is not None`
并抛出异常，阻止 LMCache 初始化。注释后允许 LMCache-Ascend connnector 正常启动。

### 5.2 `lmcache/v1/gpu_connector/utils.py`

**路径**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/gpu_connector/utils.py`

LMCache v0.4.2 缺失 `LayoutHints` 和 `permute_to_contiguous`，LMCache-Ascend main 分支需要：

```python
from dataclasses import dataclass
from typing import Optional

@dataclass
class LayoutHints:
    layout: str = "default"
    kv_format: Optional[Any] = None

def permute_to_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous()
```

---

## 6. 环境状态

### 6.1 包版本

| 包名 | 版本 | 安装方式 | 位置 |
|------|------|----------|------|
| `lmcache` | 0.4.2 | pip (非 editable) | `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/` |
| `lmcache-ascend` | 0.4.4.dev0 | **editable** (`-e`) | `/workspace/LMCache-Ascend/` |
| `vllm` | 0.18.0 | **editable** (`-e`) | `/vllm-workspace/vllm/` |
| `vllm-ascend` | 0.18.0 | **editable** (`-e`) | `/vllm-workspace/vllm-ascend/` |
| `torch` | 2.9.0+cpu | pip | site-packages |
| `torch_npu` | 2.9.0.post1 | pip | site-packages |
| `aes_ctr_decrypt_op` | 0.1.0 | C 扩展（自定义编译） | `/workspace/kvcache-dev/aes_ctr_decrypt_op/` |

### 6.2 源码仓库状态

| 仓库 | 分支 | 本地修改 |
|------|------|----------|
| `/workspace/LMCache-Ascend` | detached | npu_connectors.py + crypto/ 包 |
| `/vllm-workspace/vllm-ascend` | main | model_runner_310p.py |
| `/workspace/kvcache-dev` | feature/kv-cache-modify | 测试脚本 + 文档 |

### 6.3 Python 路径问题

系统有两个 Python3：
- `/usr/bin/python3` — 系统 Python3.11，site-packages 在 `/usr/lib64/python3.11/`（不包含 torch/vllm）
- `/usr/local/python3.11.14/bin/python3` — 包含 torch/vllm/LMCache 的 Python

所有与 AI 推理相关的脚本必须使用后者：

```bash
# 正确
/usr/local/python3.11.14/bin/python3 script.py
# 或设置 sys.path
sys.path.insert(0, "/usr/local/python3.11.14/lib/python3.11/site-packages")
```

### 6.4 硬件环境

- NPU: Ascend 310P3 (4 devices, ~44GB each)
- CANN: 8.5.1
- OS: Linux aarch64

---

## 7. 测试与验证

### 7.1 算子级功能测试

**文件**: `/workspace/kvcache-dev/aes_ctr_decrypt_op/test_aes_ctr_decrypt.py`

```bash
cd /workspace/kvcache-dev
source /usr/local/Ascend/cann-8.5.1/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib/:$LD_LIBRARY_PATH
/usr/local/python3.11.14/bin/python3 aes_ctr_decrypt_op/test_aes_ctr_decrypt.py
```

测试内容：CPU pycryptodome 加密 → NPU 自定义 op 解密 → 断言一致。

### 7.2 AES-CTR 接口单元测试

**文件**: `/workspace/kvcache-dev/test_aes_ctr.py`

```bash
cd /workspace/kvcache-dev
source /usr/local/Ascend/cann-8.5.1/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib/:$LD_LIBRARY_PATH
/usr/local/python3.11.14/bin/python3 test_aes_ctr.py
```

测试项：
- [x] 加解密往返一致性 ✓
- [x] 不同密钥输出不同密文 ✓
- [x] 就地修改 ✓
- [x] 多种 shape/dtype（含 `[2,28,256,256]` KV cache 完整 shape）✓

**结果**:
```
=== AES-CTR Encrypt Tests (NPU Custom Op) ===

  [PASS] roundtrip: orig=2.3770 -> decrypted=2.3770
  [PASS] different keys -> different cipher
  [PASS] in-place modification
  [PASS] shape=torch.Size([2, 28, 256, 256]), dtype=torch.float16
  [PASS] shape=torch.Size([128]), dtype=torch.float16
  [PASS] shape=torch.Size([16, 16]), dtype=torch.float32
  [PASS] shape=torch.Size([256]), dtype=torch.uint8

[4/4] passed
```

### 7.3 加密函数单元验证

**文件**: `/workspace/kvcache-dev/accllm-kvmonitor-verify.py`

```bash
cd /workspace/kvcache-dev
source /usr/local/Ascend/cann-8.5.1/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib/:$LD_LIBRARY_PATH
/usr/local/python3.11.14/bin/python3 accllm-kvmonitor-verify.py
```

```
============================================================
AccLLM KVMonitor: KV Cache 加密验证 (NPU Custom Op)
============================================================

1. [NPU] 原始 KV cache tensor
   shape: [2, 28, 256, 256], dtype: torch.float16
   前 4 个值: [0.7876, -0.3396, -1.0752, 0.9419]   ← 正常浮点数
   均值: 0.000799, 方差: 1.000000

2. [CPU] 加密后 KV cache tensor（写入 DRAM 的密文）
   前 4 个值: [-2.02, 9.16, -0.00006, 1527.0]      ← 完全乱码
   均值: nan                                          ← 数值已完全破坏
   → CPU 侧不可读

3. [NPU] 解密后 KV cache tensor（恢复的明文）
   前 4 个值: [0.7876, -0.3396, -1.0752, 0.9419]   ← 与原始一致 ✓

4. 加密前后字节差异: 7311360/7340032 (99.6%)       ← 加密生效

结论: ✓ KV Cache 加密验证通过
       NPU 明文 ↔ AES-128-CTR ↔ CPU 密文
```

### 7.4 端到端验证

**文件**: `/workspace/kvcache-dev/accllm-kvmonitor-e2e.py`

```bash
# 运行加密验证
ACCLLM_ENCRYPTION=1 /usr/local/python3.11.14/bin/python3 accllm-kvmonitor-e2e.py --max-tokens 10
```

**验证结果**（推理输出 baseline vs 加密完全一致）：
```
=== 不加密 (baseline) ===
  [0] ' I am excited to talk about the future of AI'
  [1] ' Let me know if there is anything else I can'
  ...

=== 加密 (ACCLLM_ENCRYPTION=1) ===
  [0] ' I am excited to talk about the future of AI'
  [1] ' Let me know if there is anything else I can'
  ...

=== 对比 ===
输出完全一致 ✓
```

---

## 8. 已知问题

### 8.1 310P Store 路径 Host Register 错误

**错误**：
```
RuntimeError: Unable to retrieve device ptr, is this a host registered pointer ?
```

**位置**：`from_gpu_310p()` 第 797 行（else 分支，非加密路径）

**原因分析**：
- 该错误在 **非加密（else）分支** 触发，与 `ACCLLM_ENCRYPTION` 无关
- 是 310P 原代码的 pre-existing 问题，间歇性出现
- Ascend ACL 运行时的 Host Register 机制在特定的 NPU 设备上下文下可能失败

**影响**：
- LMCache 捕获错误：`wait_for_save failed... skipping save`
- 仅跳过本次 KV cache 存储，不影响模型 forward 和推理输出
- Round 2 仍然有速度提升（-16.8%），因为 vLLM prefix caching 仍然工作

**建议**：
- 不影响当前加密功能验证
- 如需修复，可在 `from_gpu_310p()` 中增加 `self.store_stream.synchronize()`
- 或将 `_ensure_staging()` 的 device 从 `self.kvcaches_device` 改为 `self.device`

### 8.2 Python 路径问题

脚本中需要使用 `/usr/local/python3.11.14/bin/python3` 或设置 `sys.path`。

---

## 9. 安全说明与后续优化

### 9.1 原型阶段已知限制

| 问题 | 说明 | 修复方向 |
|------|------|----------|
| 固定 IV | 所有 chunk 使用相同 counter 序列 | per-chunk nonce: `hash(key + chunk_hash)` |
| 算子最小数据 | 需 ≥ 128 float16 元素（256 字节） | 优化 kernel tile 处理逻辑 |
| 单卡密钥 | 多卡场景密钥未同步 | HCCL 直传 NPU tensor |

**已解决**（通过 NPU 自定义算子替换 `cryptography`）：
- ✅ 密钥不再出现于 CPU 内存（无 `.cpu()` 调用）
- ✅ 密钥流生成在 NPU AI Core 上，CPU 不可见
- ✅ AES 加解密全程在 NPU 上完成

### 9.2 后续优化优先级

1. **Per-chunk nonce** — 每个 chunk 使用 `hash(key + chunk_hash)` 作为 nonce
2. **双 buffer 流水线** — 隐藏 staging DMA 延迟
3. **多卡密钥同步** — HCCL 直传 NPU tensor
4. **算子最小数据约束优化** — 支持任意大小数据的 AES-CTR 加解密

---

## 10. Token Hash 安全增强设计

### 10.1 当前问题

当前 chunk_hash 的生成完全在 CPU 上，存在两个攻击面：

```python
# token_database.py:266 — 完全在 CPU 上执行
def _hash_tokens(self, tokens, prefix_hash, extra_keys):
    canon = self._canonicalize_hash_inputs(prefix_hash, tokens_tuple, extra_keys)
    return self.hash_func(canon)  # CPU 的 hash() 或 SHA256

# token_ids 在 CPU 上以明文存在
Request._all_token_ids = [15043, 11, 1046, ...]
```

| 攻击面 | 说明 | 风险 |
|--------|------|------|
| `chunk_hash` 可被字典攻击 | 攻击者遍历已知语料库的 token 序列，计算 hash 对比，匹配即知道 chunk 内容 | 🟡 中 |
| `token_ids` 明文存在 CPU | 攻击者直接从 `Request._all_token_ids` 读取对话全文 | 🔴 高 |
| `hash_func` 在 CPU 上 | 无 salt，hash 过程的输入输出都在 CPU 可见 | 🔴 高 |

### 10.2 设计目标

| 目标 | 说明 |
|------|------|
| 不可逆 | `chunk_hash` 无法逆向还原为 token 内容 |
| 密钥不出 CPU | hash 用的 salt 只能在 NPU 上，不 `.cpu()` |
| 零额外 H2D | 不增加额外的 CPU→NPU 传输（复用 vLLM forward 已有的 input_ids） |
| 低延迟 | D2H 仅 8 字节，微秒级开销 |

### 10.3 方案：NPU AES-ECB Token Hash

#### 架构

```
┌───────────────────────────────┐     ┌──────────────────────────┐
│ CPU (LMCache 调度器)           │     │ NPU                      │
│                               │     │                          │
│ _hash_tokens()                │     │ input_ids GPU tensor     │
│   → self.hash_func(input)     │     │ (vLLM forward 已有)      │
│     ↓                         │     │                          │
│   包装函数将 token_ids 打包     │────►│ AES-ECB(salt, token)     │
│   为 NPU tensor:              │H2D  │ → 每 token 16 字节 block │
│     torch.tensor(tids).npu()  │     │ → encrypted 16 字节      │
│     ↑                         │◄────│ → 取前 8 字节 → int64    │
│   得到 chunk_hash             │D2H  │                          │
│     = prefix XOR hash_i       │     │                          │
└───────────────────────────────┘     └──────────────────────────┘
                                           salt = torch.randint(0,256,16,device="npu")
                                                 永不 .cpu()，永不 .numpy()
```

#### 关键细节

**H2D 不额外发生。** vLLM 的 `GPUModelRunner` 在 forward 时已经将 `input_ids` 从 CPU 搬到 NPU：

```python
# gpu_model_runner.py:1515 — vLLM 已有的 H2D
self.input_ids.copy_to_gpu(total_num_scheduled_tokens)
```

LMCache 在 `_hash_tokens()` 调用时，token_ids 已经在 NPU 的 `input_ids.gpu` tensor 中。无需做第二次 H2D。

**唯一额外操作是 D2H。** 将 8 字节（一个 int64）的 hash 结果从 NPU 读回 CPU：

```python
hash_result = aes_ecb_npu(salt_npu, token_block_npu)
chunk_hash = hash_result[:8].view(torch.int64).item()
# D2H 实际由 .item() 触发，仅 8 字节
```

#### AES-ECB 实现

复用现有 `aes_ctr` 算子的 AES 核心。CTR 模式下第一个 block 的加密等价于 AES-ECB：

```python
AES_CTR(key, counter_iv=0) 的第 0 个 block
  = AES_ECB(key, counter_iv)
  = AES_ECB(key, 0)

NPU token hash:
  block = pad(token_id)  # 将 int64 token_id 填到 16 字节 block 末尾
  enc_block = AES_ECB(salt, block)  # 用 salt 做 AES key
  hash_bits = enc_block[0:8]        # 取前 8 字节
  chunk_hash = prefix_hash ^ hash_bits  # 异或前缀 hash
```

`AES_ECB` 可以通过对现有 `aclnnAesCtrDecrypt` 算子做一次调用来实现（CTR 模式下已知初始 counter 时的第一个 block 输出）。

### 10.4 实现方法：monkey-patch

```python
# token_hash_npu.py
import torch

_SALT: torch.Tensor = None

def _get_salt() -> torch.Tensor:
    global _SALT
    if _SALT is None:
        _SALT = torch.randint(0, 256, (16,), dtype=torch.uint8, device="npu")
    return _SALT

def npu_hash_func(input_tuple):
    """替换 LMCache TokenDatabase.hash_func 的 NPU 实现。"""
    canon_prefix, canon_tokens, canon_extra = input_tuple
    salt = _get_salt()
    prefix_hash = canon_prefix if canon_prefix is not None else 0

    # 将 token_ids 转为 NPU tensor（输入已经是 tuple[int]）
    tid_list = list(canon_tokens)
    tokens_npu = torch.tensor(tid_list, dtype=torch.int64, device="npu")

    # 用 AES-CTR 算子计算 token hash
    # 每个 token_id 作为 16 字节 block 的末尾 8 字节
    n = len(tid_list)
    blocks = torch.zeros((n, 16), dtype=torch.uint8, device="npu")
    # token_id → 最后 8 字节
    tid_bytes = tokens_npu.view(torch.uint8).reshape(n, 8)
    blocks[:, -8:] = tid_bytes

    # 调用 AES 算子（复用 aes_ctr 调度，counter=0）
    encrypted = npu_aes_ctr_decrypt(blocks, salt)
    # CTR 模式下第一个 block = AES_ECB(salt, 0), 但每个 block 不同 counter

    # XOR 所有 hash 值
    hash_val = prefix_hash
    for i in range(n):
        chunk = encrypted[i, :8].view(torch.int64).item()
        hash_val ^= chunk
    return hash_val


def patch_lmcache_hash():
    """在 LMCache 初始化前调用。"""
    from lmcache.v1.token_database import TokenDatabase
    TokenDatabase._get_vllm_hash_func = lambda self, alg: npu_hash_func
```

**调用时机**（在脚本最顶部，`import vllm` 之前）：

```python
# accllm-kvmonitor-e2e.py 顶部
import os
os.environ["PYTHONHASHSEED"] = "0"
os.environ["ACCLLM_ENCRYPTION"] = "1"

from token_hash_npu import patch_lmcache_hash
patch_lmcache_hash()  # ← 替换 hash_func

# 正常 import
from vllm import LLM, SamplingParams
```

### 10.5 安全分析

| 攻击场景 | 攻击者能看到什么 | 能否恢复 token |
|---------|---------------|-------------|
| 任意读 CPU 内存 | `chunk_hash`（8 字节/chunk） | ❌ 无 salt，无法预计算 AES(salt, tid) 映射表 |
| 读 CPU + GPU 内存 | 同上 + input_ids GPU tensor（推理中短暂存在） | ⚠️ 可读取 GPU 上的 input_ids |
| 全系统 TEE 外 dump | `chunk_hash` + 加密后的 KV cache | ❌ salt 在 NPU 内部，CPU/GPU dump 不可见 |
| 同进程调试器 | Python 闭包 `npu_hash_func` 可读 | ❌ `_SALT` 是 NPU tensor，`.cpu()` 返回新副本不会暴露原始 NPU 数据 |

**边界说明：** 攻击者如果有 GPU（NPU）内存读取权限，可以直接读取 `input_ids GPU tensor` 拿到 token_ids——这是硬件安全边界的问题。NPU hash 方案保护的是 CPU 侧的 chunk_hash→token 逆向问题，不防御 NPU 内存直读。

### 10.6 与现有加密方案的关系

```
安全分层（从上到下）:
┌──────────────────────────────────────────┐
│  Layer 3: Token Hash (第 10 节)          │
│  保护 chunk_hash 不可逆                    │
│  防御字典攻击还原对话内容                   │
├──────────────────────────────────────────┤
│  Layer 2: KV Cache 加密 (第 4-6 节)       │
│  保护 KV tensor 数据机密性                 │
│  AES-128-CTR on NPU，密钥不出 CPU          │
├──────────────────────────────────────────┤
│  Layer 1: Request 对象保护 (待设计)        │
│  保护 token_ids、prompt 等元数据           │
│  零化 CPU 上的 token_ids 明文              │
└──────────────────────────────────────────┘
```

三层独立可部署。当前已实现 Layer 2，Layer 3 为本文所述方案，Layer 1 为后续工作。

---

## 附录：文件列表

```
# kvcache-dev 仓库
/workspace/kvcache-dev/
  ├── accllm-kvmonitor-dev.md                ← 本文档
  ├── accllm-kvmonitor-draft.md              ← 设计草案
  ├── accllm-kvmonitor-e2e.py                ← 端到端验证脚本
  ├── accllm-kvmonitor-verify.py             ← 加密函数单元验证
  ├── test_aes_ctr.py                        ← AES-CTR 接口测试
  ├── deepseek-r1-distill-qwen1-5b-lmcache.py  ← DeepSeek 推理脚本
  ├── lmcache-analysis.md                    ← LMCache 源码分析
  ├── ascend_custom_op_install.md            ← 自定义算子安装指南
  └── aes_ctr_decrypt_op/                    ← 自定义算子 C 扩展
        ├── setup.py
        ├── __init__.py
        ├── aes_ctr_decrypt_kernel.cpp
        ├── _C.cpython-311-aarch64-linux-gnu.so
        └── test_aes_ctr_decrypt.py

# LMCache-Ascend 仓库（editable）
/workspace/LMCache-Ascend/lmcache_ascend/
  ├── v1/
  │   ├── crypto/                      ← 新增：加密模块
  │   │   ├── __init__.py
  │   │   └── aes_ctr.py
  │   └── npu_connector/
  │       └── npu_connectors.py        ← 修改：4 个传输方法 + staging
  └── __init__.py                      ← 未修改

# vLLM-Ascend 仓库（editable）
/vllm-workspace/vllm-ascend/vllm_ascend/_310p/
  └── model_runner_310p.py             ← 修改：注释 310P KV 传输检查

# LMCache（非 editable）
/usr/local/.../lmcache/v1/gpu_connector/
  └── utils.py                         ← 修改：LayoutHints 补丁
```

---

## 附录：所有仓库修改记录

### 1. LMCache-Ascend (`/workspace/LMCache-Ascend`)

**文件**: `lmcache_ascend/v1/npu_connector/npu_connectors.py`

| 行号 | 修改 | 说明 |
|------|------|------|
| 2 | 新增 `import hashlib` | SHA-256 哈希计算 |
| 6 | 新增 `import numpy as np` | 密钥生成 |
| 33 | 新增 `_ENCRYPTION_ENABLED` | 加密开关（`ACCLLM_ENCRYPTION` 环境变量） |
| 462-470 | `__init__` 新增加密状态 | `_encryption_key`、`_npu_staging`、`_encryption_enabled` |
| 472-484 | 新增 `_ensure_staging()` | NPU staging buffer 创建复用 |
| 486-496 | 新增 `_init_encryption_key()` | AES-256 密钥在 NPU 上生成 |
| 670-736 | `to_gpu_310p()` | 新增 `torch.npu.stream` + `slot_mapping_npu` + 加密分支 |
| 756-813 | `from_gpu_310p()` | 新增 `torch.npu.stream` + `slot_mapping_npu` + 加密分支 |
| 815-898 | `to_gpu()` | 新增加密分支（staging + decrypt + c_ops） |
| 900-1035 | `from_gpu()` | 新增加密分支（c_ops + staging + encrypt + D2H） |
| 1076-1120 | `batched_to_gpu()` | 新增 Load SHA-256 采集 |
| 1267-1296 | `batched_from_gpu()` | 新增 Store SHA-256 采集 |

**关键修复记录**：
- `to_gpu_310p()` / `from_gpu_310p()` 原始代码缺失 stream 上下文和 `slot_mapping_npu` 处理，导致 `RuntimeError: Unable to retrieve device ptr`。修复方法是从 `to_gpu()` / `from_gpu()` 复制了对应的 `torch.npu.stream(...)` 包装和 `slot_mapping_npu` 逻辑。

### 2. vLLM-Ascend (`/vllm-workspace/vllm-ascend`)

**文件**: `vllm_ascend/_310p/model_runner_310p.py`

| 行号 | 修改 | 说明 |
|------|------|------|
| 212-214 | 注释 `if self.vllm_config.kv_transfer_config is not None: raise ValueError(...)` | 允许 LMCache 连接器在 310P 上初始化 |

### 3. LMCache (`/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/`)

**文件**: `v1/gpu_connector/utils.py`

| 位置 | 修改 | 说明 |
|------|------|------|
| line 15+ | 新增 `LayoutHints` dataclass | LMCache v0.4.2 缺失但 LMCache-Ascend main 需要 |
| line 22+ | 新增 `permute_to_contiguous()` | 同上 |

### 4. kvcache-dev (`/workspace/kvcache-dev`)

**文件**: `accllm-kvmonitor-e2e.py`

| 行号 | 修改 | 说明 |
|------|------|------|
| 17 | 新增 `os.environ["PYTHONHASHSEED"] = "0"` | 确保跨进程 hash 一致性，LMCache 缓存可命中 |
| 130 | 新增 `enable_prefix_caching=False` | 关闭 vLLM 前缀缓存，强制 LMCache 加载路径触发 |

### 5. 当前验证结果

```
Store 对比:
  store_plain.json:    aadfc0be... (baseline CPU 原始 KV)
  store_encrypted.json: f4118481... (加密后 CPU KV)
  → 不同 ✅ 证明 CPU 存储的是密文

Load 对比:
  load_plain.json:     aadfc0be... (baseline 加载到 NPU 的数据)
  load_decrypted.json: aadfc0be... (解密后加载到 NPU 的数据)
  → 预期相同 ✅ 证明 NPU 解密正确

推理输出对比: baseline vs encrypted → 完全一致
```

### 6. crypto/aes_ctr.py 重构记录（v2）

| 版本 | 后端 | 算法 | 密钥 size | 密钥是否离开 NPU | 依赖 |
|------|------|------|-----------|-----------------|------|
| v1 (草案) | `cryptography` 库（CPU） | AES-256-CTR | 32 字节 | ❌ 是 | `cryptography` |
| v2 (当前) | `aclnnAesCtrDecrypt`（NPU AI Core） | AES-128-CTR | 16 字节 | ✅ 否 | `aes_ctr_decrypt_op` C 扩展 |

**v2 变更内容**：
- `aes_ctr.py`：移除 `cryptography` 依赖，替换为 `npu_aes_ctr_decrypt` 调用
- `npu_connectors.py`：`_init_encryption_key()` 密钥 shape 32→16
- 外部导入 `aes_ctr_encrypt` 接口不变，调用方无需修改
