# accllm_package — 310P 历史归档（不再维护）

本目录保留早期针对 **Ascend 310P** 的代码与补丁，仅作历史归档：

- **不再进行 310P 开发**；
- **910B 实现不引用本目录任何文件**：910B 所需的 C 扩展源码、测试、脚本均已在
  `impl/910b2/` 内独立维护；
- 当前 910B2 方案、部署与验证以仓库根 `README.md` 与 `docs/` 为准：
  - [`../docs/architecture.md`](../docs/architecture.md)
  - [`../docs/implementation.md`](../docs/implementation.md)
  - [`../docs/testing.md`](../docs/testing.md)
- 原 `accllm_package/docs/` 中：
  - `lmcache-analysis.md` 已迁移到 [`../docs/reference/lmcache-analysis.md`](../docs/reference/lmcache-analysis.md) 保留；
  - 其余 310P 架构/开发/草案/benchmark/算子安装文档已删除（有效内容已合并到 `docs/`）。

本目录 `code/` 下的 `lmcache_ascend/`、`vllm_ascend/`、`lmcache/`、`patches/`、`tests/`
等均为 310P 时期代码，910B 不再引用。
