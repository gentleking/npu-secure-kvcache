# impl/910b2 — AccLLM on 2×Ascend 910B2 (AES-CTR AI-Core)

本目录是在当前机器（2×Ascend 910B2，CANN 8.5.1，vLLM 0.19.1）上跑通 AccLLM 的完整实现，
加解密使用已部署的 Ascend C **AI-Core** 算子 `custom_aes_ctr`。

- 实现与复现细节：见 [`docs/910b2-implementation.md`](docs/910b2-implementation.md)
  - 第 4 节「错误与可能原因（排障记录）」列出实现中所有报错、症状、根因与修复
  - 第 6 节「验证结果」含真实数值与注意事项（自带 `test_aes_ctr_decrypt.py` 小输入会失败，不代表真实路径）
- **Store 加密流水线（`feat/910b2-pipelined`）**：见 [`docs/910b2-pipeline.md`](docs/910b2-pipeline.md)
  - 双缓冲 + `store_stream`/`copy_stream` 重叠「上一 chunk D2H」与「下一 chunk 提取+加密」
  - 默认开启：`ACCLLM_PIPELINE=1`（`=0` 回退旧串行路径），`ACCLLM_PIPELINE_DEPTH=2`
  - 实测：8 chunks store 164.48ms → 153.99ms（+6.8%），单测 2/2 + 5/5，多 chunk e2e 三模式输出一致
- **内容索引加密（`feat/910b2-encrypted-content-index`）**：见 [`docs/910b2-content-index.md`](docs/910b2-content-index.md)
  - 随 `ACCLLM_ENCRYPTION=1` 开启：NPU 用独立 `K_token` 加密 token_ids，CPU 用独立 `K_idx` 算 HMAC-SHA256
  - 64-bit `chunk_hash` 兼容现有 `CacheEngineKey`；`ACCLLM_ENCRYPTION=0` 回退原 builtin hash
  - 密钥：`ACCLLM_TOKEN_KEY`/`ACCLLM_TOKEN_KEY_FILE`、`ACCLLM_INDEX_KEY`/`ACCLLM_INDEX_KEY_FILE`
  - 实测：内容索引单测 6/6；多 chunk e2e plain/encrypted 输出 6/6 一致；256-token 单 chunk 0.411ms
- 覆盖源码：`lmcache_ascend_overlay/`（覆盖到 `/workspace/LMCache-Ascend/`）
- 增量补丁：`patches/lmcache_ascend_connector_910b.patch`、`patches/lmcache_ascend_content_index.patch`
- 脚本：`scripts/{install_stack,build_c_extension,download_model,run_verify,run_e2e,run_pipeline_tests,run_pipeline_bench,run_pipeline_e2e,run_content_index_tests,run_content_index_bench,run_content_index_e2e}.sh`
- 单测/基准：`tests/{test_aes_ctr_async,test_pipeline_store,bench_pipeline_store,test_content_index,bench_content_index}.py`

快速开始：
```bash
cd scripts
bash install_stack.sh && bash build_c_extension.sh && bash download_model.sh
bash run_verify.sh && bash run_e2e.sh
# 流水线
bash run_pipeline_tests.sh && bash run_pipeline_bench.sh
DEVICE=0 MAX_TOKENS=24 bash run_pipeline_e2e.sh
# 内容索引
bash run_content_index_tests.sh && bash run_content_index_bench.sh
DEVICE=0 MAX_TOKENS=24 bash run_content_index_e2e.sh
```

实测：crypto 4/4、verify 字节差异 99.6%、e2e plain/encrypted 均通过且输出一致；
流水线单测 2/2 + 5/5 通过，多 chunk e2e 三模式输出一致；内容索引单测 6/6、多 chunk e2e 输出一致。
