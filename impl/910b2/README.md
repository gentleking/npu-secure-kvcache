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
- 覆盖源码：`lmcache_ascend_overlay/`（覆盖到 `/workspace/LMCache-Ascend/`）
- 增量补丁：`patches/lmcache_ascend_connector_910b.patch`
- 脚本：`scripts/{install_stack,build_c_extension,download_model,run_verify,run_e2e,run_pipeline_tests,run_pipeline_bench,run_pipeline_e2e}.sh`
- 单测/基准：`tests/{test_aes_ctr_async,test_pipeline_store,bench_pipeline_store}.py`

快速开始：
```bash
cd scripts
bash install_stack.sh && bash build_c_extension.sh && bash download_model.sh
bash run_verify.sh && bash run_e2e.sh
# 流水线
bash run_pipeline_tests.sh && bash run_pipeline_bench.sh
DEVICE=0 MAX_TOKENS=24 bash run_pipeline_e2e.sh
```

实测：crypto 4/4、verify 字节差异 99.6%、e2e plain/encrypted 均通过且输出一致；
流水线单测 2/2 + 5/5 通过，多 chunk e2e 三模式输出一致。
