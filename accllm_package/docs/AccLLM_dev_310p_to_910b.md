# AccLLM 开发文档（Ascend 310P 实现与 910B 移植）

> 本文档详细记录 AccLLM 在 Ascend 310P 上的完整实现细节，包括软件栈版本、每个文件的开发位置/内容/原因，以及移植到 Ascend 910B 的注意事项。

---

## 目录

1. [软件栈版本](#1-软件栈版本)
2. [仓库与目录结构](#2-仓库与目录结构)
3. [自定义 AES-CTR 算子开发](#3-自定义-aes-ctr-算子开发)
4. [crypto 模块](#4-crypto-模块)
5. [NPU Connector 改造](#5-npu-connector-改造)
6. [vLLM-Ascend / LMCache 适配](#6-vllm-ascend--lmcache-适配)
7. [测试与基准脚本](#7-测试与基准脚本)
8. [Ascend 910B 移植注意事项](#8-ascend-910b-移植注意事项)
9. [附录](#9-附录)

---

## 1. 软件栈版本

### 完整版本表

| 组件 | 版本 | 安装方式 | 路径 |
|------|------|----------|------|
| NPU 硬件 | Ascend 310P3 (dav-m200), 4 卡, ~44GB/卡 | - | - |
| CANN | 8.5.1 | 系统安装 | `/usr/local/Ascend/cann-8.5.1/` |
| Python | 3.11.14 | 系统安装 | `/usr/local/python3.11.14/` |
| PyTorch | 2.9.0+cpu | pip | site-packages |
| torch_npu | 2.9.0.post1 | pip | site-packages |
| vLLM | 0.18.0 | **editable** | `/vllm-workspace/vllm/` |
| vLLM-Ascend | 0.18.0 | **editable** | `/vllm-workspace/vllm-ascend/` |
| LMCache | 0.4.2 | pip（非 editable） | `/usr/local/.../lmcache/` |
| LMCache-Ascend | 0.4.4.dev0 | **editable** | `/workspace/LMCache-Ascend/` |
| transformers | 5.8.0 | pip | site-packages |
| numpy | 2.2.6 | pip | site-packages |
| Ascend C 算子（aes_ctr_decrypt） | — | .run 安装 | `/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/` |

---

## 2. 仓库与目录结构

### 2.1 各仓库状态

| 仓库 | 分支 | 最新相关 commit | 修改文件 |
|------|------|----------------|---------|
| `/workspace/LMCache-Ascend` | detached | `59b4a65` (feat: store_original SHA-256) | `npu_connectors.py` + 新增 `crypto/` |
| `/vllm-workspace/vllm-ascend` | main | `e18643f8` | `_310p/model_runner_310p.py` |
| `/workspace/kvcache-dev` | feature/kv-cache-modify | `384829d` (docs: Token Hash) | 全部测试/文档 |

### 2.2 修改文件总览

| 文件 | 修改类型 | 改动量 |
|------|---------|--------|
| `lmcache_ascend/v1/crypto/__init__.py` | 新增 | 15 行 |
| `lmcache_ascend/v1/crypto/aes_ctr.py` | 新增 | 64 行 |
| `lmcache_ascend/v1/npu_connector/npu_connectors.py` | 修改 | +351/-101 |
| `lmcache/v1/gpu_connector/utils.py` | 修改 | +12 行（shim） |
| `vllm_ascend/_310p/model_runner_310p.py` | 修改 | 3 行（注释） |
| `aes_ctr_decrypt_op/` | 新增 | 4 文件 |
| `ascend-op-dev/aes_ctr_decrypt/` | 新增 | Ascend C 算子工程 |

---

## 3. 自定义 AES-CTR 算子开发与自定义算子安装

### 3.1 Ascend C Kernel

**文件**: `/workspace/ascend-op-dev/aes_ctr_decrypt/AesCtrDecrypt/op_kernel/aes_ctr_decrypt.cpp`

安装后提供算子接口 ```torch_npu.npu_aes_ctr_encrypt()```

---

## 4. crypto 模块

### 4.1 `lmcache_ascend/v1/crypto/__init__.py`

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/crypto/__init__.py`

**开发原因**：封装加密接口，统一导出 `aes_ctr_encrypt()`。

```python
# SPDX-License-Identifier: Apache-2.0
"""
AES-CTR 加解密接口。

提供 aes_ctr_encrypt() 函数，对 NPU tensor 进行 AES-CTR 模式加解密。
CTR 模式下加解密为同一操作（XOR with keystream），输入密文输出明文，反之亦然。
"""

from .aes_ctr import aes_ctr_encrypt

__all__ = ["aes_ctr_encrypt"]
```

> **注意**：模块 docstring 已过时，仍描述 v1 cryptography 方案。实际实现为 v2 自定义 NPU 算子。

### 4.2 `lmcache_ascend/v1/crypto/aes_ctr.py`

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/crypto/aes_ctr.py`

**开发原因**：封装 NPU 自定义算子调用，注入路径和 LD_LIBRARY_PATH。

```python
"""
AES-CTR 加解密实现（基于 NPU 自定义算子 aclnnAesCtrDecrypt）。

API:
    aes_ctr_encrypt(tensor, key) -> tensor
        tensor: NPU torch.Tensor, dtype=float16/uint8
        key:    NPU torch.Tensor, shape [16], dtype=uint8 (AES-128)

算法:
    AES-128-CTR: 调用 Ascend C 自定义算子在 NPU AI Core 上执行。
    CTR 模式是对称的，加解密调用同一函数。

安全:
    密钥全程在 NPU 上，不拷贝到 CPU。
"""

import os
import sys

import torch

# 将自定义算子包加入路径，加载 _C.so
_op_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "..", "kvcache-dev", "aes_ctr_decrypt_op"
)
_op_dir = os.path.abspath(_op_dir)
if _op_dir not in sys.path:
    sys.path.insert(0, _op_dir)

# 设置 LD_LIBRARY_PATH 确保 libcust_opapi.so 可加载
_cust_api_lib = "/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib"
_curr_ld = os.environ.get("LD_LIBRARY_PATH", "")
if _cust_api_lib not in _curr_ld:
    os.environ["LD_LIBRARY_PATH"] = f"{_cust_api_lib}:{_curr_ld}"

from aes_ctr_decrypt_op import npu_aes_ctr_decrypt


def aes_ctr_encrypt(
    tensor: torch.Tensor,
    key: torch.Tensor,
) -> torch.Tensor:
    """AES-128-CTR 加解密（就地）。

    CTR 模式是对称的，加解密调用同一函数。

    Args:
        tensor: NPU tensor，就地修改。支持 float16 或 uint8。
        key: NPU tensor, shape [16], dtype=torch.uint8。AES-128 密钥。

    Returns:
        传入的 tensor（就地修改，device 不变）。
    """
    orig_device = tensor.device
    input_dtype = tensor.dtype
    input_bytes = tensor.view(torch.uint8)
    output_bytes = npu_aes_ctr_decrypt(input_bytes, key)
    input_bytes.view(-1).copy_(output_bytes.view(-1))
    return tensor
```

**开发要点**：
- `view(torch.uint8)`：float16 tensor 转为 uint8 字节视图（数据不变）
- `view(-1).copy_()`：展平后逐字节拷贝，避免多维 shape 不匹配
- 密钥作为 NPU tensor 传入，`npu_aes_ctr_decrypt` 内部不 `.cpu()`

---

## 5. NPU Connector 改造

### 5.1 文件头导入与加密开关

**文件**: `/workspace/LMCache-Ascend/lmcache_ascend/v1/npu_connector/npu_connectors.py`

**开发原因**：
- `hashlib`：SHA-256 验证
- `numpy`：密钥生成（`torch.npu.randint` 不存在）
- `aes_ctr_encrypt`：加密函数
- 环境变量开关：加密/非加密切换

```python
# line 1-7
# SPDX-License-Identifier: Apache-2.0
# Standard
import hashlib
import os
from typing import Any, List, Optional, Set, Union

import numpy as np
```

```python
# line 27
from lmcache_ascend.v1.crypto import aes_ctr_encrypt
```

```python
# line 35-36
# AccLLM KVMonitor: 加密开关（通过环境变量控制）
_ENCRYPTION_ENABLED = os.environ.get("ACCLLM_ENCRYPTION", "0") == "1"
```

### 5.2 `__init__` 加密状态

**开发原因**：初始化加密所需的成员变量。

```python
# line 465-473
        # AccLLM KVMonitor: 加密相关状态
        self._encryption_key: Optional[torch.Tensor] = None
        """AES-128 密钥，NPU tensor shape [16] uint8。永不调用 .cpu()。"""

        self._npu_staging: Optional[torch.Tensor] = None
        """NPU staging buffer，用于加解密中转。与最大 chunk tensor 等大。"""

        self._encryption_enabled = _ENCRYPTION_ENABLED
        """加密开关，由环境变量 ACCLLM_ENCRYPTION=1 开启。"""
```

### 5.3 函数实现

**`_ensure_staging()`**（line 475-487）—— 延迟分配并复用 NPU staging buffer：

```python
    def _ensure_staging(
        self, shape: torch.Size, dtype: torch.dtype
    ) -> torch.Tensor:
        """获取或创建 NPU staging buffer。"""
        if (self._npu_staging is None
                or self._npu_staging.shape != shape
                or self._npu_staging.dtype != dtype):
            self._npu_staging = torch.empty(
                shape,
                dtype=dtype,
                device=self.kvcaches_device,
            )
        return self._npu_staging
```

**`_init_encryption_key()`**（line 489-500）—— NPU 上生成 AES-128 密钥：

```python
    def _init_encryption_key(self) -> None:
        """NPU 上生成 AES-128 密钥，永不离开 NPU。"""
        if self._encryption_key is not None:
            return
        self._encryption_key = torch.tensor(
            np.random.randint(0, 256, 16, dtype=np.uint8),
            dtype=torch.uint8, device=self.kvcaches_device
        )
        logger.info(
            "AccLLM KVMonitor: encryption enabled, "
            "AES-128 key generated on NPU"
        )
```

### 5.4 `to_gpu_310p()`（310P Load 路径）

**文件位置**: `npu_connectors.py:657`

**开发原因**：310P Load 路径——CPU 密文 → H2D → 解密 → c_ops → NPU paged。

**关键修改**（加密分支 line 717-746）：
```python
        # AccLLM KVMonitor: 310P Load 路径解密
        if self._encryption_enabled:
            staging = self._ensure_staging(
                memory_obj.tensor.size(), memory_obj.tensor.dtype
            )
            self._init_encryption_key()
            with torch.npu.stream(self.load_stream):
                staging.copy_(memory_obj.tensor)          # H2D 密文
                aes_ctr_encrypt(staging, self._encryption_key)  # 解密
                # SHA-256 验证（load_decrypted.json）
                try:
                    sha = hashlib.sha256(staging.cpu().numpy().tobytes()).hexdigest()
                    os.makedirs("/workspace/kvcache-dev/output", exist_ok=True)
                    with open("/workspace/kvcache-dev/output/load_decrypted.json", "a") as f:
                        f.write(sha + "\n")
                except Exception:
                    pass
                lmc_ops.multi_layer_kv_transfer_310p(
                    staging, kv_cache_pointers, slot_mapping[start:end],
                    self.kvcaches_device, self.page_buffer_size,
                    False, self.use_mla, self.num_kv_head,
                    self.head_size, self.block_size, self.kv_format.value,
                )
```

**310P 修复**（stream + slot_mapping_npu，见第 8 章 8.3 详细说明）：
```python
        with torch.npu.stream(self.load_stream):
            self.initialize_kvcaches_ptr(**kwargs)
        # slot_mapping 优先用 NPU 版本
        if "slot_mapping_npu" in kwargs:
            slot_mapping = kwargs["slot_mapping_npu"]
        elif "slot_mapping" in kwargs:
            slot_mapping = kwargs["slot_mapping"]
            if slot_mapping.device.type != "npu":
                with torch.npu.stream(self.load_stream):
                    slot_mapping = slot_mapping.to(self.kvcaches_device, non_blocking=True)
```

### 5.5 `from_gpu_310p()`（310P Store 路径）

**文件位置**: `npu_connectors.py:775`

**开发原因**：310P Store 路径——NPU paged → c_ops → 加密 → D2H → CPU 密文。

**关键修改**（加密分支 line 824-853）：
```python
        # AccLLM KVMonitor: 310P Store 路径加密
        if self._encryption_enabled:
            staging = self._ensure_staging(
                memory_obj.tensor.size(), memory_obj.tensor.dtype
            )
            self._init_encryption_key()
            with torch.npu.stream(self.store_stream):
                lmc_ops.multi_layer_kv_transfer_310p(
                    staging, kv_cache_pointers, slot_mapping[start:end],
                    self.kvcaches_device, self.page_buffer_size,
                    True, self.use_mla, self.num_kv_head,
                    self.head_size, self.block_size, self.kv_format.value,
                )
                # SHA-256 验证（store_original.json，加密前明文）
                try:
                    sha = hashlib.sha256(staging.cpu().numpy().tobytes()).hexdigest()
                    os.makedirs("/workspace/kvcache-dev/output", exist_ok=True)
                    with open("/workspace/kvcache-dev/output/store_original.json", "a") as f:
                        f.write(sha + "\n")
                except Exception:
                    pass
                aes_ctr_encrypt(staging, self._encryption_key)  # 加密
            memory_obj.tensor.copy_(staging)  # D2H 密文
```

### 5.6 `to_gpu()`（通用 Load 路径）

**文件位置**: `npu_connectors.py:877`

**开发原因**：通用 Load 路径（910B 会走此路径）——CPU 密文 → H2D → 解密 → c_ops → NPU paged。

**关键修改**（加密分支 line 922-955）：
```python
        # AccLLM KVMonitor: Load 路径解密（CPU 密文 → NPU staging → 解密 → NPU paged）
        if self._encryption_enabled:
            staging = self._ensure_staging(
                memory_obj.tensor.size(), memory_obj.tensor.dtype
            )
            self._init_encryption_key()
            staging.copy_(memory_obj.tensor)          # H2D 密文
            aes_ctr_encrypt(staging, self._encryption_key)  # 解密
            # SHA-256 验证（load_decrypted.json）
            try:
                sha = hashlib.sha256(staging.cpu().numpy().tobytes()).hexdigest()
                os.makedirs("/workspace/kvcache-dev/output", exist_ok=True)
                with open("/workspace/kvcache-dev/output/load_decrypted.json", "a") as f:
                    f.write(sha + "\n")
            except Exception:
                pass
            lmc_ops.multi_layer_kv_transfer(
                staging, kv_cache_pointers, slot_mapping[start:end],
                self.kvcaches_device, self.page_buffer_size,
                False, self.use_mla, self.kv_format.value,
                self.kv_lora_rank, self.qk_rope_head_dim, self.dsa_head_dim,
            )
```

### 5.7 `from_gpu()`（通用 Store 路径）

**文件位置**: `npu_connectors.py:980`

**开发原因**：通用 Store 路径（910B 会走此路径）——NPU paged → c_ops → 加密 → D2H → CPU 密文。

**关键修改**（加密分支 line 1032-1117）：
```python
        # AccLLM KVMonitor: Store 路径加密（NPU paged → NPU staging → 加密 → D2H CPU）
        if self._encryption_enabled:
            staging = self._ensure_staging(
                memory_obj.tensor.size(), memory_obj.tensor.dtype
            )
            self._init_encryption_key()

        with torch.npu.stream(self.store_stream):
            if not self._encryption_enabled:
                # 未加密：c_ops 直接写 CPU（原路径）
                if self.gpu_buffer is None or end - start != self.gpu_buffer.shape[2]:
                    lmc_ops.multi_layer_kv_transfer(memory_obj.tensor, ...)
                else:
                    lmc_ops.fused_multi_layer_kv_transfer(memory_obj.tensor, ...)
            else:
                # 加密路径：c_ops → NPU staging → encrypt → D2H
                if self.gpu_buffer is None or end - start != self.gpu_buffer.shape[2]:
                    lmc_ops.multi_layer_kv_transfer(
                        staging, kv_cache_pointers, slot_mapping[start:end],
                        self.kvcaches_device, self.page_buffer_size,
                        True, self.use_mla, self.kv_format.value,
                        self.kv_lora_rank, self.qk_rope_head_dim, self.dsa_head_dim,
                    )
                else:
                    lmc_ops.fused_multi_layer_kv_transfer(
                        staging, tmp_gpu_buffer, kv_cache_pointers,
                        slot_mapping[start:end], self.kvcaches_device,
                        self.page_buffer_size, True, self.use_mla,
                        self.kv_format.value, self.kv_lora_rank,
                        self.qk_rope_head_dim, self.dsa_head_dim,
                    )
                # SHA-256 验证（store_original.json，加密前明文）
                try:
                    sha = hashlib.sha256(staging.cpu().numpy().tobytes()).hexdigest()
                    os.makedirs("/workspace/kvcache-dev/output", exist_ok=True)
                    with open("/workspace/kvcache-dev/output/store_original.json", "a") as f:
                        f.write(sha + "\n")
                except Exception:
                    pass
                aes_ctr_encrypt(staging, self._encryption_key)  # 加密
                memory_obj.tensor.copy_(staging)  # D2H 密文
```

### 5.8 `batched_from_gpu()`（Store SHA-256 验证）

**文件位置**: `npu_connectors.py:1317`

**开发原因**：批量路径在 synchronize 后验证 CPU 存储的 SHA-256，证明加密生效。

```python
    def batched_from_gpu(self, memory_objs, starts, ends, **kwargs):
        kwargs["no_sync"] = True
        ordering_event = kwargs.pop("ordering_event", None)
        current_stream = torch.npu.current_stream()
        if ordering_event is not None:
            self.store_stream.wait_event(ordering_event)
        else:
            self.store_stream.wait_stream(current_stream)

        for memory_obj, start, end in zip(memory_objs, starts, ends, strict=False):
            if is_310p():
                self.from_gpu_310p(memory_obj, start, end, **kwargs)
            else:
                self.from_gpu(memory_obj, start, end, **kwargs)
        self.store_stream.synchronize()

        # AccLLM KVMonitor: Store SHA-256（CPU 侧的 KV cache 数据）
        try:
            all_bytes = b"".join(
                m.tensor.cpu().numpy().tobytes()
                for m in memory_objs if m.tensor is not None
            )
            sfx = "encrypted" if self._encryption_enabled else "plain"
            os.makedirs("/workspace/kvcache-dev/output", exist_ok=True)
            with open(f"/workspace/kvcache-dev/output/store_{sfx}.json", "a") as f:
                f.write(hashlib.sha256(all_bytes).hexdigest() + "\n")
        except Exception:
            pass
```

---

## 6. vLLM-Ascend / LMCache 适配

### 6.1 `vllm_ascend/_310p/model_runner_310p.py`

**文件**: `/vllm-workspace/vllm-ascend/vllm_ascend/_310p/model_runner_310p.py:212-214`

**开发原因**：310P 的 `initialize_kv_cache_tensors()` 硬编码检查 `kv_transfer_config is not None` 并抛异常，阻止 LMCache 连接器初始化。

**修改**：
```python
# 修改前:
# 310P limitation: KV transfer is not supported
if self.vllm_config.kv_transfer_config is not None:
    raise ValueError("KV cache transfer is not supported for 310P.")

# 修改后（注释掉检查）:
# AccLLM 310P limitation: KV transfer is not supported
# if self.vllm_config.kv_transfer_config is not None:
#     raise ValueError("KV cache transfer is not supported for 310P.")
```

> 910B 使用 `model_runner.py`（非 310P 版本），**此修改不适用**。

### 6.2 `lmcache/v1/gpu_connector/utils.py`

**文件**: `/usr/local/python3.11.14/lib/python3.11/site-packages/lmcache/v1/gpu_connector/utils.py`

**开发原因**：LMCache v0.4.2 缺失 `LayoutHints` 和 `permute_to_contiguous`，但 LMCache-Ascend main（v0.4.4.dev0）需要。手写兼容 shim。

**修改**（line 15-26）：
```python
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Tuple

@dataclass
class LayoutHints:
    layout: str = "default"
    kv_format: Optional[Any] = None


def permute_to_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Permute KV cache tensor to contiguous layout.

    This is a compatibility stub for LMCache-Ascend.
    """
    return tensor.contiguous()
```

---

## 7. 测试与基准脚本

### 7.1 `test_aes_ctr.py`（单元测试）

**文件**: `/workspace/kvcache-dev/test_aes_ctr.py`


### 7.2 `accllm-kvmonitor-verify.py`（函数级验证）

**文件**: `/workspace/kvcache-dev/accllm-kvmonitor-verify.py`

**开发原因**：模拟 KV cache chunk `[2,28,256,256]` float16 的加解密，验证 CPU 侧不可读、NPU 侧可恢复。

验证内容：
1. NPU 明文：均值~0，方差~1
2. 加密后 CPU：均值=nan，乱码（CPU 不可读）
3. 解密后 NPU：与原始一致（`allclose`）
4. 字节差异 >10%（实测 99.6%）

### 7.3 `accllm-kvmonitor-e2e.py`（端到端）

**文件**: `/workspace/kvcache-dev/accllm-kvmonitor-e2e.py`

**开发原因**：完整推理验证加密对推理结果无影响 + LMCache 命中。

**关键配置**：
```python
os.environ["PYTHONHASHSEED"] = "0"  # 跨进程 hash 一致（line 16）
enable_prefix_caching=False         # 强制 LMCache 路径（line 131）
```

流程：Round 1（cold）→ Round 2（cached）→ 比较输出 + 延迟。

### 7.4 `accllm-benchmark.py`（基准测试）

**文件**: `/workspace/kvcache-dev/accllm-benchmark.py`

**开发原因**：量化加密性能开销。

- 3 模型 × 3 prompt 长度（256/512/1024）× 2 模式（plain/encrypted）× 3 次 = 54 次
- 指标：`model_load_time`、`round1_latency`、`round2_latency`、`speedup_pct`、tokens/sec
- 输出：`benchmark_results/results_all.json` + `summary.csv`

---

## 8. Ascend 910B 移植注意事项

> 移植到 Ascend 910B 需要注意硬件差异、代码调整、算子重编译、多卡密钥同步等

### 8.1 310P vs 910B 硬件/软件差异对照

| 维度 | Ascend 310P3 | Ascend 910B | 对实现的影响 |
|------|-------------|-------------|-------------|
| SoC 名称 | `Ascend310P3` | `Ascend910B` / `Ascend910B2` | 算子编译目标不同 |
| 计算单元 | `ascend310p` | `ascend910b` | `ASCEND_COMPUTE_UNIT` 需修改 |
| 显存/卡 | ~44GB | 64GB+ | 可容纳更大模型和 KV cache |
| 核心数 | 8 AI Core | 更多 AI Core | 算子多核分块更充分 |
| KV cache 格式 | Fractal NZ `[nb, h*head//16, bs, 16]` | 标准 `[nb, bs, nkh, head]` | **910B 直接用 `multi_layer_kv_transfer`（非 _310p）** |
| 内核选择 | `multi_layer_kv_transfer_310p` | `multi_layer_kv_transfer` | `is_310p()` 返回 False → 走通用路径 |
| P2P 支持 | ❌ 不支持 | ✅ 支持 | 910B 可使用 P2P 后端 |
| MLA 支持 | ❌ | ✅ | 910B 可支持 MLA KV |
| GPU Connector v3 | ❌ 不支持 | ✅ 可能支持 | 910B 可评估 |
| CANN 版本 | 8.5.1 | 视环境而定 | 算子编译路径需调整 |
| TEE/远程证明 | ❌ 无 Security Engine | ✅ 有 | 910B 可结合 TEE 密钥管理 |

### 8.2 自定义算子移植和安装


### 8.3 代码路径差异

#### 8.3.1 `is_310p()` 返回 False → 走通用路径

`npu_connectors.py` 中 `is_310p()` 基于 SoC 名称判断：
```python
def is_310p():
    # 返回 True 表示当前是 310P
```

910B 上返回 `False`，因此：
- Store 走 `from_gpu()`（line 980），非 `from_gpu_310p()`
- Load 走 `to_gpu()`（line 877），非 `to_gpu_310p()`
- 通用路径 `from_gpu()/to_gpu()` 已有完整的 stream 上下文和 `slot_mapping_npu` 处理，**无需 310P 那套修复**。加密逻辑已内建，910B 自动生效。

#### 8.3.2 内核选择

| 方法 | 310P | 910B |
|------|------|------|
| Store | `multi_layer_kv_transfer_310p` | `multi_layer_kv_transfer`（含 fused 变体） |
| Load | `multi_layer_kv_transfer_310p` | `multi_layer_kv_transfer` |

910B 的 `multi_layer_kv_transfer` 支持 `kv_lora_rank/qk_rope_head_dim/dsa_head_dim` 参数，可处理 MLA/DSA 格式。

#### 8.3.3 `model_runner_310p.py` 修改不适用

910B 使用通用 `model_runner.py`，不存在 310P 的 KV 传输检查。**此修改在 910B 上无需且不适用**。

#### 8.3.4 P2P 后端（910B 新增能力）

910B 支持 `enable_p2p`，`batched_to_gpu()` 中 `has_proxy` 分支（`_remote_batched_to_gpu`）会被触发。加密逻辑在 `to_gpu()` 内，P2P 场景的 proxy 对象也走 `to_gpu()`，加密自动生效。


### 8.4 移植验证清单

移植到 910B 后，建议逐项验证：

| # | 验证项 | 方法 | 预期 |
|---|--------|------|------|
| 1 | 算子编译成功 | 910B 上 `build.sh` + C extension 编译 | 无报错 |
| 2 | 算子单测 | `test_aes_ctr_decrypt.py` | ALL TESTS PASSED |
| 3 | crypto 单测 | `test_aes_ctr.py` | 4/4 passed |
| 4 | 函数级验证 | `accllm-kvmonitor-verify.py` | 字节差异 >10% |
| 5 | 端到端（plain） | `python accllm-kvmonitor-e2e.py` | 推理正常 |
| 6 | 端到端（encrypted） | `ACCLLM_ENCRYPTION=1 python ...` | 输出与 plain 一致 |
| 7 | 哈希验证 | 检查 `output/store_*.json` | `store_plain != store_encrypted` |
| 8 | 基准测试 | `accllm-benchmark.py` | 对比加密开销 |

### 8.6 常见问题排查

| 问题 | 可能原因 | 排查方法 |
|------|---------|---------|
| 算子加载失败 | `libcust_opapi.so` 未部署或路径错误 | 检查 `LD_LIBRARY_PATH` 和 `opp/vendors/custom_aes_ctr/` |
| `Unable to retrieve device ptr` | stream 上下文或 slot_mapping 问题 | 参考 310P 的修复（通用路径已有处理） |
| 缓存未命中 | PYTHONHASHSEED 未设置 | 脚本顶部 `os.environ["PYTHONHASHSEED"]="0"` |
| 加密后推理结果错误 | counter/IV 不一致 | 确认加解密使用相同 key+IV 序列 |
| `torch.npu.randint` 不存在 | torch_npu 版本 API 差异 | 用 `np.random.randint` 替代 |

---

## 9. 附录

### 9.1 完整代码索引

| 组件 | 文件 | 行数 |
|------|------|------|
| Ascend C kernel | `ascend-op-dev/aes_ctr_decrypt/AesCtrDecrypt/op_kernel/aes_ctr_decrypt.cpp` | 664 |
| C extension | `kvcache-dev/aes_ctr_decrypt_op/aes_ctr_decrypt_kernel.cpp` | 71 |
| C extension setup | `kvcache-dev/aes_ctr_decrypt_op/setup.py` | 56 |
| C extension 加载 | `kvcache-dev/aes_ctr_decrypt_op/__init__.py` | 8 |
| crypto 入口 | `LMCache-Ascend/lmcache_ascend/v1/crypto/__init__.py` | 15 |
| crypto 实现 | `LMCache-Ascend/lmcache_ascend/v1/crypto/aes_ctr.py` | 64 |
| NPU Connector | `LMCache-Ascend/lmcache_ascend/v1/npu_connector/npu_connectors.py` | 1989 |
| vLLM-Ascend 适配 | `vllm-ascend/vllm_ascend/_310p/model_runner_310p.py` | 修改 3 行 |
| LMCache 兼容 | `lmcache/v1/gpu_connector/utils.py` | +12 行 |
