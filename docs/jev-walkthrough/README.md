# BU × Jev 执行链路与信息裁剪全景图册

本目录包含面向接手与协作开发者的交互式架构图册，覆盖 Planner (System 2) × JevExecutor 适配层 × Jev (System 1) × Chrome CDP 的完整执行闭环、5 级信息裁剪漏斗、3 条由简到难的真实站点 Trace 回放（含全部 46 次 Jev 实际请求载荷剖析）以及 40 题专题复测的模块故障热区。

## 打开方式

- **本地离线查看**：直接双击 [index.html](index.html) 用现代浏览器（Chrome / Edge / Safari / Firefox）打开即可。页面零外链、无 CDN 依赖，内置深浅双主题一键切换。
- **GitHub Pages 在线访问**：仓库管理员在 `Settings -> Pages` 中将 **Source** 设为 **GitHub Actions**，且本 PR 合入 `dev-0.13.14` 后，`.github/workflows/docs-pages.yml` 会自动发布为静态站点（默认地址 `https://wuyuanpei.github.io/browser-use/`）。

## 直达锚点（URL Hash）

托管后可直接分享以下精准链接：

- `#overview`：双脑架构全景与模块契约
- `#overview/heat`：架构图故障热区叠加视图
- `#filtering`：下行 5 级信息裁剪漏斗与同帧双脑对比
- `#walkthrough/c50/0`、`#walkthrough/c97/0`、`#walkthrough/c65/0`：三案逐步 X-Ray 回放（左侧支持一键展开该步全部 Jev 实际请求结构）
- `#handoff`：交接契约、25 种停止原因矩阵与 L1 截图策略
- `#telemetry`：三案耗时、Token 分布与核心源码接手导航
- `#hotspots`：40 题复测故障热区与 PR #5 修复对照（通俗版）
