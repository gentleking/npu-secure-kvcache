# AccLLM 代码包（310P 实现 → 910B 移植）

> 本压缩包包含 AccLLM（LLM KV Cache 加密卸载）在 Ascend 310P 上的全部代码实现、文档和 diff 补丁，供在 Ascend 910B 上复现移植使用。

---

## 1. 内容清单

```
accllm_package/
├── README.md                          ← 本文件
├── docs/                              ← 全部文档
│   ├── AccLLM_archi.md                ← 架构设计思路（必读）
│   ├── AccLLM_dev_310p_to_910b.md     ← 310P 实现 + 910B 移植指南（核心，必读）
│   ├── accllm-kvmonitor-dev.md        ← 开发记录
│   ├── accllm-kvmonitor-draft.md      ← 设计草案
│   ├── ascend_custom_op_install.md    ← 自定义算子安装指南
│   ├── lmcache-analysis.md            ← LMCache 源码分析
│   ├── model-inference-benchmark-cn.md← 基准测试结果（中文）
│   ├── model_inference_benchmark.md   ← 基准测试结果
│   └── optimization_notes.txt         ← 优化方案
├── code/
│   ├── lmcache_ascend/                ← LMCache-Ascend 修改（镜像仓库路径）
│   │   └── lmcache_ascend/v1/
│   │       ├── crypto/__init__.py     ← 新增：加密模块入口
│   │       ├── crypto/aes_ctr.py      ← 新增：AES-CTR 封装
│   │       └── npu_connector/npu_connectors.py ← 修改：4 方法加密集成
│   ├── vllm_ascend/                   ← vLLM-Ascend 修改
│   │   └── vllm_ascend/_310p/model_runner_310p.py ← 修改：注释 KV 传输检查
│   ├── lmcache/                       ← LMCache pip 包修改
│   │   └── v1/gpu_connector/utils.py  ← 修改：LayoutHints shim
│   ├── aes_ctr_decrypt_op/            ← 新增：C extension 封装（编译自定义算子用）
│   │   ├── __init__.py
│   │   ├── aes_ctr_decrypt_kernel.cpp
│   │   ├── setup.py
│   │   └── test_aes_ctr_decrypt.py
│   ├── tests/                         ← 测试/验证脚本
│   │   ├── test_aes_ctr.py
│   │   ├── accllm-kvmonitor-verify.py
│   │   ├── accllm-kvmonitor-e2e.py
│   │   └── accllm-benchmark.py
│   └── patches/                       ← diff 补丁（审查"改了哪些"）
│       ├── lmcache_ascend_crypto_full.diff     ← crypto 模块完整 diff
│       ├── lmcache_ascend_connector_full.diff  ← npu_connectors 完整 diff
│       ├── lmcache_ascend_worktree.diff        ← 未提交的增量 diff
│       ├── vllm_ascend.diff
│       └── lmcache_pip.diff
└── (无算子工程 / 无 benchmark 结果 / 无编译产物)
```

---

## 2. 移植到 Ascend 910B 的关键步骤

1. **阅读文档**：先读 `docs/AccLLM_dev_310p_to_910b.md` 第 8 章（910B 移植注意事项）。
2. **部署代码**：将 `code/` 下各文件覆盖到对应仓库的对应路径：
   - `lmcache_ascend/` → LMCache-Ascend 仓库
   - `vllm_ascend/` → vLLM-Ascend 仓库
   - `lmcache/` → LMCache pip 包
   - `aes_ctr_decrypt_op/` → 独立 C extension 工程
3. **编译自定义算子**：详见 `docs/ascend_custom_op_install.md`。
4. **运行验证**：见 `AccLLM_dev_310p_to_910b.md` 第 8.5 节"移植验证清单"。

---

## 3. ⚠️ 重要提醒：Ascend C 算子工程未包含在本包内

本压缩包 **不包含** Ascend C 算子的完整工程源码（`/workspace/ascend-op-dev/aes_ctr_decrypt/`）。

### 影响

C extension 封装（`aes_ctr_decrypt_op`）依赖 `aclnn_aes_ctr_decrypt.h` 头文件和 `libcust_opapi.so`，这些由 Ascend C 算子工程编译生成。910B 上需要：

1. **方案 A（推荐）**：从原工程获取 Ascend C 算子工程源码，在 910B 上重新编译：
   - 修改 `CMakePresets.json` 中 `ASCEND_COMPUTE_UNIT` 为 `ascend910b`
   - 执行 `build.sh` 生成 910B 的 kernel `.o`
   - 安装 `.run` 包到 910B 的 CANN vendors 目录

2. **方案 B**：确认 910B 的 CANN 是否已内置 `aclnnAesCtrDecrypt` API。若内置，则无需重新编译，直接部署 C extension 即可。

### 需要另行获取的资源

| 资源 | 说明 |
|------|------|
| Ascend C 算子工程 | `/workspace/ascend-op-dev/aes_ctr_decrypt/`（含 `AesCtrDecrypt/` 完整工程） |
| 算子部署路径 | `/usr/local/Ascend/<cann版本>/opp/vendors/custom_aes_ctr/` |

---

## 4. 环境差异速查

| 维度 | 310P（本包来源） | 910B（移植目标） |
|------|-----------------|-----------------|
| SoC / 计算单元 | `ascend310p` | `ascend910b` |
| CANN | 8.5.1 | 视环境而定 |
| KV cache 格式 | Fractal NZ（需 `_310p` 内核） | 标准格式（通用 `multi_layer_kv_transfer`） |
| 代码路径 | `is_310p()=True` → `*_310p` 方法 | `is_310p()=False` → 通用 `from_gpu/to_gpu` |
| P2P | 不支持 | 支持 |
| TEE | 无 | 有（可结合远程证明） |

---

## 5. 验证清单（移植后）

| # | 验证项 | 方法 |
|---|--------|------|
| 1 | 算子编译成功 | 910B 上编译 C extension |
| 2 | 算子单测 | `test_aes_ctr_decrypt.py` |
| 3 | crypto 单测 | `test_aes_ctr.py`（4/4 passed） |
| 4 | 函数级验证 | `accllm-kvmonitor-verify.py` |
| 5 | 端到端（plain） | `python accllm-kvmonitor-e2e.py` |
| 6 | 端到端（encrypted） | `ACCLLM_ENCRYPTION=1 python ...` |
| 7 | 多卡推理 | 多卡 TP 下密钥一致性 |

详细验证步骤见 `docs/AccLLM_dev_310p_to_910b.md` 第 8.5 节。
