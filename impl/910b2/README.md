# impl/910b2 — AccLLM 910B2 实现目录

本目录是 Ascend 910B2 上的当前完整实现（KV 加密 + Store 流水线 + 内容索引）。
方案/架构见 [`../../docs/architecture.md`](../../docs/architecture.md)，
部署/排障见 [`../../docs/implementation.md`](../../docs/implementation.md)，
测试/性能见 [`../../docs/testing.md`](../../docs/testing.md)。

## 目录

| 路径 | 说明 |
|---|---|
| `lmcache_ascend_overlay/` | 覆盖到 `/workspace/LMCache-Ascend/`：`__init__.py`、`v1/crypto/*`、`v1/npu_connector/npu_connectors.py` |
| `code/aes_ctr_decrypt_op/` | C 扩展源码（AES-CTR 同步/异步/D2H 接口、setup.py） |
| `patches/` | `lmcache_ascend_connector_910b.patch`、`lmcache_ascend_content_index.patch` |
| `scripts/` | 环境/安装/构建/下载/验证/基准脚本 |
| `tests/` | 单测、端到端与基准脚本 |

## 快速命令

```bash
source impl/910b2/scripts/env.sh

# 部署（C 扩展 + Python overlay）
bash impl/910b2/scripts/build_c_extension.sh
cp -r impl/910b2/lmcache_ascend_overlay/lmcache_ascend /workspace/LMCache-Ascend/

# 验证
bash impl/910b2/scripts/run_verify.sh
bash impl/910b2/scripts/run_pipeline_tests.sh
bash impl/910b2/scripts/run_content_index_tests.sh
# e2e / 基准
DEVICE=0 MAX_TOKENS=24 bash impl/910b2/scripts/run_content_index_e2e.sh
bash impl/910b2/scripts/run_pipeline_bench.sh
bash impl/910b2/scripts/run_content_index_bench.sh
```

关键开关：`ACCLLM_ENCRYPTION=1` 开启 KV 加密 + 流水线 + 内容索引；
`ACCLLM_PIPELINE=0` 回退旧串行；内容索引密钥 `ACCLLM_TOKEN_KEY(_FILE)`、`ACCLLM_INDEX_KEY(_FILE)`。
