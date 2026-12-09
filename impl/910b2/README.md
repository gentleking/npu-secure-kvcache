# impl/910b2 — AccLLM on 2×Ascend 910B2 (AES-CTR AI-Core)

本目录是在当前机器（2×Ascend 910B2，CANN 8.5.1，vLLM 0.19.1）上跑通 AccLLM 的完整实现，
加解密使用已部署的 Ascend C **AI-Core** 算子 `custom_aes_ctr`。

- 实现与复现细节：见 [`docs/910b2-implementation.md`](docs/910b2-implementation.md)
  - 第 4 节「错误与可能原因（排障记录）」列出实现中所有报错、症状、根因与修复
  - 第 6 节「验证结果」含真实数值与注意事项（自带 `test_aes_ctr_decrypt.py` 小输入会失败，不代表真实路径）
- 覆盖源码：`lmcache_ascend_overlay/`（覆盖到 `/workspace/LMCache-Ascend/`）
- 增量补丁：`patches/lmcache_ascend_connector_910b.patch`
- 脚本：`scripts/{install_stack,build_c_extension,download_model,run_verify,run_e2e}.sh`

快速开始：
```bash
cd scripts
bash install_stack.sh && bash build_c_extension.sh && bash download_model.sh
bash run_verify.sh && bash run_e2e.sh
```

实测：crypto 4/4、verify 字节差异 99.6%、e2e plain/encrypted 均通过且输出一致。
